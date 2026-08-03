"""
逐帧语义边界检测器

接收流式帧级 caption，判断语义边界，生成 VideoEpisode。
灵感来源：HyperMem ConvEpisodeExtractor._detect_boundary()
"""

import logging
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, List, Optional
from uuid import uuid4

from ..types import FrameCaption, VideoEpisode, parse_frame_time_to_seconds
from ..config import HyperVideoConfig
from ..prompts.episode_prompts import (
    EPISODE_BOUNDARY_STREAM_FIRST_PERSON_PROMPT,
    EPISODE_BOUNDARY_STREAM_HOLOASSIST_PROMPT,
    EPISODE_BOUNDARY_STREAM_OVOBENCH_PROMPT,
    EPISODE_BOUNDARY_STREAM_ESTP_PROMPT,
    EPISODE_BOUNDARY_STREAM_GAME_PROMPT,
    EPISODE_SUMMARY_FIRST_PERSON_PROMPT,
    EPISODE_SUMMARY_OVOBENCH_PROMPT,
    EPISODE_SUMMARY_ESTP_PROMPT,
    EPISODE_SUMMARY_THIRDPERSON_PROMPT,
    EPISODE_SUMMARY_FORWARD_PROMPT,
    EPISODE_BOUNDARY_PROMPT,
    EPISODE_BOUNDARY_WINDOW_PROMPT,
    EPISODE_BOUNDARY_WINDOW_BINARY_PROMPT,
    EPISODE_BOUNDARY_STREAM_PROMPT,
    EPISODE_SUMMARY_PROMPT,
)
from .llm_utils import call_llm_with_retry, parse_json_loose

logger = logging.getLogger(__name__)


@dataclass
class BoundaryResult:
    """语义边界检测结果"""
    should_end: bool = False
    should_wait: bool = True
    confidence: float = 0.5
    reasoning: str = ""
    # 仅 window 模式填充: NEW_WINDOW 内的截停帧索引 (None 表示不在 window 内截停)
    split_at_frame: Optional[int] = None


class VideoEpisodeSegmenter:
    """流式逐帧语义边界检测器。

    每收到一个 FrameCaption，判断是否应该结束当前 episode。
    支持硬边界（天变化、时间间隙）和软边界（LLM 语义判断）。
    """

    def __init__(
        self,
        llm_func: Callable[..., Awaitable[str]],
        max_buffer_seconds: float = 120.0,
        min_buffer_frames: int = 5,
        gap_threshold_seconds: float = 60.0,
        boundary_check_every_n_frames: int = 3,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        episode_summary_min_sentences: int = 3,
        episode_summary_max_sentences: int = 4,
        boundary_recent_window_k: int = 3,
        dataset_mode: str = "qa",   # "qa" / "egolife" / "holoassist"
    ):
        """
        Args:
            llm_func: 异步 LLM 调用函数，签名 async (model_name, prompt, ...) -> str
            max_buffer_seconds: 最大 buffer 时长，超过后强制生成 episode
            min_buffer_frames: 最小 buffer 帧数，积累到此数后才开始语义边界检测
            gap_threshold_seconds: 时间间隙阈值，超过此值强制分割
            boundary_check_every_n_frames: 每 N 帧调用一次 LLM 判断边界（frame 模式用）
            max_retries: LLM 调用失败时的最大重试次数
            backoff_base: 指数退避基数（秒）
            episode_summary_min_sentences: Episode summary 最少句数（注入 prompt）
            episode_summary_max_sentences: Episode summary 最多句数
            boundary_recent_window_k: V2 stream 边界判断喂的历史 frame-level 覆盖的 window 数
        """
        self._llm_func = llm_func
        self._max_buffer_seconds = max_buffer_seconds
        self._min_buffer_frames = min_buffer_frames
        self._gap_threshold = gap_threshold_seconds
        self._check_every_n = boundary_check_every_n_frames
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._summary_min_sents = episode_summary_min_sentences
        self._summary_max_sents = episode_summary_max_sentences
        self._boundary_recent_window_k = boundary_recent_window_k
        self._dataset_mode = dataset_mode
        # forward 模式：caller 通过 setter 注入 [{qid, question}, ...]
        self._forward_questions: List[Dict[str, str]] = []

        self._buffer: List[FrameCaption] = []
        self._frames_since_last_check = 0
        self._completed_episodes: List[VideoEpisode] = []

        # V2 stream 模式专用：buffer 里同时维护 chunk descriptions 供边界判断
        # 每个 entry: (time_span, description)
        self._chunk_descriptions: List[tuple] = []

        # Pending episode: _finalize_episode 构造完 episode 后, 在 builder 完成
        # _process_completed_episode (add 节点 + 抽 fact + 抽 accu) 之前, 帧不真正清空 buffer。
        # builder 成功完成后 builder 调 commit_pending_episode() 才清。
        # 这是 resume 容灾的关键: 中断在 _process_completed_episode 中时, 重启会从
        # builder_state.json 恢复 buffer, 重新走一遍 finalize+commit, 不丢数据。
        self._pending_episode_id: Optional[str] = None
        # finalize 时记录 episode 占了 buffer 前多少帧 / chunk_descriptions,
        # 用于 commit 时仅 pop 掉这部分而非清空整个 buffer
        # (commit 之间可能有新 chunk 已 extend 进 buffer)
        self._pending_episode_frame_count: int = 0
        self._pending_episode_chunk_count: int = 0

    # ------------------------------------------------------
    # 状态 I/O (供 checkpoint / resume 使用)
    # ------------------------------------------------------

    def get_state(self) -> Dict:
        """导出 segmenter 全部 in-memory 状态。

        返回的 dict 必须 JSON-序列化能力。仅记录 buffer + 计数器 + chunk_descriptions,
        completed_episodes 不存(它们已被 builder 落到 hypergraph)。
        """
        return {
            "buffer": [fc.to_dict() for fc in self._buffer],
            "frames_since_last_check": int(self._frames_since_last_check),
            "chunk_descriptions": [
                list(item) if isinstance(item, tuple) else item
                for item in self._chunk_descriptions
            ],
            "pending_episode_id": self._pending_episode_id,
            "pending_episode_frame_count": int(self._pending_episode_frame_count),
            "pending_episode_chunk_count": int(self._pending_episode_chunk_count),
        }

    def set_state(self, state: Dict) -> None:
        """从 dict 恢复 segmenter 状态(checkpoint resume)。"""
        if not state:
            return
        self._buffer = [FrameCaption.from_dict(d) for d in state.get("buffer", [])]
        self._frames_since_last_check = int(state.get("frames_since_last_check", 0))
        self._chunk_descriptions = [
            tuple(item) if isinstance(item, list) else item
            for item in state.get("chunk_descriptions", [])
        ]
        self._pending_episode_id = state.get("pending_episode_id")
        self._pending_episode_frame_count = int(state.get("pending_episode_frame_count", 0))
        self._pending_episode_chunk_count = int(state.get("pending_episode_chunk_count", 0))
        logger.info(
            f"[segmenter.set_state] buffer={len(self._buffer)} frames, "
            f"chunk_descriptions={len(self._chunk_descriptions)}, "
            f"frames_since_last_check={self._frames_since_last_check}, "
            f"pending_episode_id={self._pending_episode_id}"
        )

    def commit_pending_episode(self, episode_id: str) -> None:
        """builder 成功完成 _process_completed_episode 后调用,
        仅 pop 掉这个 episode 占用的前缀帧 + chunk_descriptions,
        保留 finalize 之后又 extend 进来的新 chunk (常见: stream 模式下,
        boundary 命中时先 finalize 旧 buffer, 再把当前 new_chunk extend 进 buffer)。"""
        if self._pending_episode_id == episode_id:
            n_frames = self._pending_episode_frame_count
            n_chunks = self._pending_episode_chunk_count
            # 防御: 万一前缀算错,不要把保留范围算成负数
            if 0 < n_frames <= len(self._buffer):
                del self._buffer[:n_frames]
            else:
                # 极端情况(应该不会发生),回退到 clear 全部以保持原行为
                self._buffer.clear()
            if 0 < n_chunks <= len(self._chunk_descriptions):
                del self._chunk_descriptions[:n_chunks]
            else:
                self._chunk_descriptions.clear()
            self._frames_since_last_check = 0
            self._pending_episode_id = None
            self._pending_episode_frame_count = 0
            self._pending_episode_chunk_count = 0
        else:
            logger.warning(
                f"[segmenter.commit_pending_episode] mismatch: "
                f"got episode_id={episode_id}, current pending={self._pending_episode_id}"
            )

    async def process_frame_caption(self, fc: FrameCaption) -> Optional[VideoEpisode]:
        """处理一个帧级 caption（~5秒）。

        Args:
            fc: 帧级 caption

        Returns:
            如果检测到边界，返回完成的 VideoEpisode；否则返回 None
        """
        # 1. 硬边界检测：天变化 或 时间间隙
        if self._buffer:
            hard_boundary = self._check_hard_boundary(fc)
            if hard_boundary:
                episode = await self._finalize_episode()
                self._buffer.append(fc)
                self._frames_since_last_check = 0
                return episode

        self._buffer.append(fc)
        self._frames_since_last_check += 1

        # 2. buffer 不足最小帧数时等待
        if len(self._buffer) < self._min_buffer_frames:
            return None

        # 3. buffer 超过最大时间时强制刷新
        if self._buffer_duration() >= self._max_buffer_seconds:
            logger.info(f"Buffer 达到最大时长 {self._max_buffer_seconds}s，强制生成 episode")
            return await self._finalize_episode()

        # 4. 每 N 帧调用一次 LLM 判断语义边界
        if self._frames_since_last_check >= self._check_every_n:
            self._frames_since_last_check = 0
            boundary = await self._detect_boundary()
            if boundary.should_end:
                logger.info(f"检测到语义边界 (confidence={boundary.confidence:.2f}): {boundary.reasoning}")
                return await self._finalize_episode()

        return None

    async def process_frame_window(
        self,
        new_frames: List[FrameCaption],
    ) -> List[VideoEpisode]:
        """Window 级流式边界检测。

        一次性把当前 buffer + VLM 产出的 K 帧 caption 送给 LLM, 让它直接
        返回是否应在 window 内的第 k 帧前截停 (split_at_frame)。

        注意: 故意不传 window 级的 holistic description, 避免 LLM 把同一
        window 内的帧当作天然整体而忽略帧间的活动切换。
        相比 process_frame_caption 的 per-frame 流程:
          - 每 window 只调用 1 次边界 LLM (旧模式每 N 帧一次)
          - 边界位置可精确到帧, 而不是落在 `boundary_check_every_n_frames` 的
            固定格子上

        Args:
            new_frames: 本次 VLM window 产出的 K 帧 FrameCaption (chronological)

        Returns:
            本次调用新 finalize 的 VideoEpisode 列表 (0 个或多个)
        """
        completed: List[VideoEpisode] = []

        if not new_frames:
            return completed

        # 逐帧扫硬边界; 命中一次就在当前帧之前 finalize buffer
        idx = 0
        while idx < len(new_frames):
            fc = new_frames[idx]

            # A. 硬边界检测 (天变化 / time gap) — 和 per-frame 模式一致
            if self._buffer and self._check_hard_boundary(fc):
                ep = await self._finalize_episode()
                completed.append(ep)
                self._buffer.append(fc)
                idx += 1
                continue

            # B. 先把剩余帧整体追加到 buffer, 再决定是否需要做软边界检测
            #    但这里我们希望 LLM 看到的是 "buffer (before this window) +
            #    this whole window", 所以改成: 先不 append, 用快照送 LLM
            remaining = new_frames[idx:]

            # 若 buffer 为空且 remaining 帧不足 min_buffer_frames, 直接入 buffer
            if not self._buffer and len(remaining) < self._min_buffer_frames:
                self._buffer.extend(remaining)
                idx = len(new_frames)
                break

            # C. 软边界检测: buffer + remaining 送 LLM
            boundary = await self._detect_boundary_window(
                buffer=self._buffer,
                new_frames=remaining,
            )

            if boundary.should_end and boundary.split_at_frame is not None:
                k = max(0, min(int(boundary.split_at_frame), len(remaining)))
                logger.info(
                    f"Window 边界命中: split_at_frame={k} (confidence={boundary.confidence:.2f}) "
                    f"reasoning={boundary.reasoning[:80]}"
                )
                # [0..k-1] 追加到 buffer, finalize, [k..] 作为新 episode 起点
                if k > 0:
                    self._buffer.extend(remaining[:k])
                if self._buffer:
                    ep = await self._finalize_episode()
                    completed.append(ep)
                # 剩余帧留作下一轮 buffer
                self._buffer.extend(remaining[k:])
                idx = len(new_frames)
                break
            else:
                # 不截停: 整个 remaining 入 buffer
                self._buffer.extend(remaining)
                idx = len(new_frames)
                break

        self._frames_since_last_check = 0

        # D. max buffer 强制刷新 (窗口级检测也需要这一层保护, 防 LLM 反复判 false)
        if self._buffer_duration() >= self._max_buffer_seconds:
            logger.info(
                f"Buffer 达到最大时长 {self._max_buffer_seconds}s (window 模式), 强制生成 episode"
            )
            ep = await self._finalize_episode()
            completed.append(ep)

        return completed

    async def process_frame_window_binary(
        self,
        new_frames: List[FrameCaption],
    ) -> List[VideoEpisode]:
        """Window 级 binary 边界检测 (方案 A)。

        与 process_frame_window 的差异:
          * LLM 只判 2 选 1: NEW_WINDOW 整体延续 or 整体开新 episode
          * 不返回 split_at_frame, 不尝试在窗口内部切分
          * 适合同一 window 内帧高度同质化的场景 (VLM 多帧联合生成)

        行为:
          A. 硬边界检测 (天变化 / time gap) — 逐帧扫, 命中则 finalize
          B. buffer 为空且 new_frames 不足 min_buffer_frames -> 直接入 buffer
          C. 送 LLM 判 binary -> should_end=false 整体入 buffer;
             should_end=true 先 finalize buffer, new_frames 作为新 buffer 起点
          D. max buffer 保护
        """
        completed: List[VideoEpisode] = []
        if not new_frames:
            return completed

        idx = 0
        while idx < len(new_frames):
            fc = new_frames[idx]

            # A. 硬边界
            if self._buffer and self._check_hard_boundary(fc):
                ep = await self._finalize_episode()
                completed.append(ep)
                self._buffer.append(fc)
                idx += 1
                continue

            remaining = new_frames[idx:]

            # B. 冷启动保护
            if not self._buffer and len(remaining) < self._min_buffer_frames:
                self._buffer.extend(remaining)
                idx = len(new_frames)
                break

            # C. Binary LLM 判断
            boundary = await self._detect_boundary_window_binary(
                buffer=self._buffer,
                new_frames=remaining,
            )

            if boundary.should_end:
                logger.info(
                    f"Window binary 边界命中: should_end=true "
                    f"(confidence={boundary.confidence:.2f}) "
                    f"reasoning={boundary.reasoning[:80]}"
                )
                # finalize 当前 buffer
                if self._buffer:
                    ep = await self._finalize_episode()
                    completed.append(ep)
                # new_frames 整体作为新 episode 起点
                self._buffer.extend(remaining)
            else:
                self._buffer.extend(remaining)

            idx = len(new_frames)
            break

        self._frames_since_last_check = 0

        # D. max buffer 保护
        if self._buffer_duration() >= self._max_buffer_seconds:
            logger.info(
                f"Buffer 达到最大时长 {self._max_buffer_seconds}s (window_binary 模式), "
                f"强制生成 episode"
            )
            ep = await self._finalize_episode()
            completed.append(ep)

        return completed

    async def _detect_boundary_window_binary(
        self,
        buffer: List[FrameCaption],
        new_frames: List[FrameCaption],
    ) -> BoundaryResult:
        """Window 级 binary LLM 判断。"""
        if not new_frames:
            return BoundaryResult(should_end=False, should_wait=True)

        if buffer:
            buffer_text = "\n".join(
                f"[{fc.frame_time_span}] {fc.caption}" for fc in buffer
            )
        else:
            buffer_text = "(empty — this is the start of a new episode)"

        new_text = "\n".join(
            f"[{fc.frame_time_span}] {fc.caption}" for fc in new_frames
        )

        prompt = EPISODE_BOUNDARY_WINDOW_BINARY_PROMPT.format(
            current_buffer=buffer_text,
            new_window_frames=new_text,
            num_new_frames=len(new_frames),
        )

        def _parse(response: str) -> BoundaryResult:
            data = parse_json_loose(response)
            if "should_end" not in data:
                raise ValueError("missing 'should_end'")
            should_end = bool(data.get("should_end", False))
            return BoundaryResult(
                should_end=should_end,
                should_wait=not should_end,
                confidence=float(data.get("confidence", 0.5)),
                reasoning=str(data.get("reasoning", "")),
                split_at_frame=None,
            )

        fallback = BoundaryResult(should_end=False, should_wait=True)
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            fallback=fallback,
            call_name="boundary_window_binary",
        )
        return result if result is not None else fallback

    async def _detect_boundary_window(
        self,
        buffer: List[FrameCaption],
        new_frames: List[FrameCaption],
    ) -> BoundaryResult:
        """Window 级 LLM 边界判断 (不提供 window 级整体描述, 避免 LLM 把
        同 window 帧当整体)。"""
        if not new_frames:
            return BoundaryResult(should_end=False, should_wait=True)

        # CURRENT_BUFFER 文本
        if buffer:
            buffer_text = "\n".join(
                f"[{fc.frame_time_span}] {fc.caption}" for fc in buffer
            )
        else:
            buffer_text = "(empty — this is the start of a new episode)"

        # NEW_WINDOW_FRAMES 文本, index 从 0 开始
        new_text = "\n".join(
            f"[{i}][{fc.frame_time_span}] {fc.caption}"
            for i, fc in enumerate(new_frames)
        )

        num_new_frames = len(new_frames)
        prompt = EPISODE_BOUNDARY_WINDOW_PROMPT.format(
            current_buffer=buffer_text,
            new_window_frames=new_text,
            num_new_frames=num_new_frames,
            last_new_index=num_new_frames - 1,
        )

        def _parse(response: str) -> BoundaryResult:
            data = parse_json_loose(response)
            if "should_end" not in data:
                raise ValueError("missing 'should_end'")
            should_end = bool(data.get("should_end", False))
            split = data.get("split_at_frame", None)
            if split is not None:
                try:
                    split = int(split)
                except (ValueError, TypeError):
                    split = None
                if split is not None and (split < 0 or split >= num_new_frames):
                    logger.warning(
                        f"split_at_frame={split} 超出合法范围 [0, {num_new_frames-1}], 视为 None"
                    )
                    split = None
            return BoundaryResult(
                should_end=should_end,
                should_wait=not should_end,
                confidence=float(data.get("confidence", 0.5)),
                reasoning=str(data.get("reasoning", "")),
                split_at_frame=split if should_end else None,
            )

        fallback = BoundaryResult(should_end=False, should_wait=True)
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            fallback=fallback,
            call_name="boundary_window",
        )
        return result if result is not None else fallback

    def _check_hard_boundary(self, new_fc: FrameCaption) -> bool:
        """检测硬边界：天变化或时间间隙"""
        if not self._buffer:
            return False

        last_fc = self._buffer[-1]

        # 天变化
        if new_fc.day != last_fc.day:
            logger.info(f"检测到天变化: DAY{last_fc.day} → DAY{new_fc.day}，强制分割")
            return True

        # 时间间隙
        time_gap = new_fc.start_seconds - last_fc.end_seconds
        if time_gap >= self._gap_threshold:
            logger.info(f"检测到时间间隙: {time_gap:.1f}s >= {self._gap_threshold}s，强制分割")
            return True

        return False

    def _buffer_duration(self) -> float:
        """当前 buffer 的时间跨度（秒）"""
        if len(self._buffer) < 2:
            return 0.0
        return self._buffer[-1].end_seconds - self._buffer[0].start_seconds

    async def _detect_boundary(self) -> BoundaryResult:
        """LLM 语义边界判断"""
        frame_sequence = "\n".join(
            f"[{fc.frame_time_span}] {fc.caption}" for fc in self._buffer
        )
        prompt = EPISODE_BOUNDARY_PROMPT.format(frame_sequence=frame_sequence)

        def _parse(response: str) -> BoundaryResult:
            data = parse_json_loose(response)
            if "should_end" not in data:
                raise ValueError("missing 'should_end'")
            return BoundaryResult(
                should_end=bool(data.get("should_end", False)),
                should_wait=bool(data.get("should_wait", True)),
                confidence=float(data.get("confidence", 0.5)),
                reasoning=str(data.get("reasoning", "")),
            )

        fallback = BoundaryResult(should_end=False, should_wait=True)
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            fallback=fallback,
            call_name="boundary_frame",
        )
        return result if result is not None else fallback

    async def _finalize_episode(self) -> VideoEpisode:
        """将 buffer 中的帧打包为 VideoEpisode + LLM 生成摘要。

        关键: buffer 不在这里清空 —— 而是标记 pending_episode_id,
        等 builder 完成 _process_completed_episode 后调 commit_pending_episode() 才清。
        这样若中断在 _process_completed_episode 中, 重跑 builder.load() 还原 buffer,
        会重新跑一遍 finalize+commit, 不丢数据。
        """
        frames = list(self._buffer)

        if not frames:
            raise ValueError("Cannot finalize empty buffer")

        first_fc = frames[0]
        last_fc = frames[-1]

        # 构造 time_span: "{day}-{start_HH:MM:SS}-{end_HH:MM:SS}"
        start_parts = first_fc.frame_time_span.replace("DAY", "").split("-")
        end_parts = last_fc.frame_time_span.replace("DAY", "").split("-")
        # start_parts: ["1", "11:09:28", "11:09:33"] or ["1", "11:09:28"]
        day_str = start_parts[0]
        start_time = start_parts[1] if len(start_parts) > 1 else "00:00:00"
        end_time = end_parts[-1] if len(end_parts) > 1 else end_parts[0]
        time_span = f"{day_str}-{start_time}-{end_time}"

        # 生成摘要
        summary_result = await self._generate_episode_summary(frames, time_span)

        episode = VideoEpisode(
            episode_id=str(uuid4()),
            time_span=time_span,
            start_seconds=first_fc.start_seconds,
            end_seconds=last_fc.end_seconds,
            day=first_fc.day,
            frame_captions=frames,
            summary=summary_result.get("summary", ""),
            subject=summary_result.get("subject", ""),
            keywords=summary_result.get("keywords", []),
            episode_description=summary_result.get("description", ""),
        )

        self._completed_episodes.append(episode)
        # 标记 pending: buffer 暂不清, 等 builder 完成 _process_completed_episode 后 commit
        # 同时记录这个 episode 占了 buffer 前多少帧 / 多少 chunk_descriptions,
        # 这样 commit 时只 pop 掉这部分,保留之后到的帧 (segmenter 在 finalize 后,
        # 当前 chunk 还会被 extend 到 _buffer, 不能在 commit 时被一并清掉)。
        self._pending_episode_id = episode.episode_id
        self._pending_episode_frame_count = len(frames)
        # chunk_descriptions: 找出当前 buffer 里哪些 window_time_span 已经完成
        finalized_window_spans = {fc.window_time_span for fc in frames if fc.window_time_span}
        self._pending_episode_chunk_count = sum(
            1 for ts, _ in self._chunk_descriptions if ts in finalized_window_spans
        )
        logger.info(f"Episode 完成 (pending commit): {episode.subject} [{episode.time_span}] ({episode.frame_count} 帧)")
        return episode

    async def _generate_episode_summary(self, frames: List[FrameCaption], time_span: str) -> dict:
        """LLM 生成 episode 摘要; 按 dataset_mode 选 prompt。"""
        frame_sequence = "\n".join(
            f"[{fc.frame_time_span}] {fc.caption}" for fc in frames
        )
        # 按 dataset_mode 分派 summary prompt
        if self._dataset_mode == "forward":
            prompt_template = EPISODE_SUMMARY_FORWARD_PROMPT
        elif self._dataset_mode == "thirdperson":
            prompt_template = EPISODE_SUMMARY_THIRDPERSON_PROMPT
        elif self._dataset_mode == "ovobench":
            prompt_template = EPISODE_SUMMARY_OVOBENCH_PROMPT
        elif self._dataset_mode == "estpbench":
            prompt_template = EPISODE_SUMMARY_ESTP_PROMPT
        elif self._dataset_mode in ("egolife", "egoschema", "holoassist"):
            prompt_template = EPISODE_SUMMARY_FIRST_PERSON_PROMPT
        else:
            prompt_template = EPISODE_SUMMARY_PROMPT
        format_kwargs = dict(
            frame_sequence=frame_sequence,
            time_span=time_span,
            summary_min_sentences=self._summary_min_sents,
            summary_max_sentences=self._summary_max_sents,
        )
        # forward 模式: 注入 questions_block
        if self._dataset_mode == "forward":
            qb_lines = [f"  [{q['qid']}] {q['question']}" for q in self._forward_questions]
            format_kwargs["questions_block"] = (
                "\n".join(qb_lines) if qb_lines else "(no active user questions)"
            )
        prompt = prompt_template.format(**format_kwargs)

        def _parse(response: str) -> dict:
            data = parse_json_loose(response)
            subject = str(data.get("subject", "")).strip()
            summary = str(data.get("summary", "")).strip()
            if not subject or not summary:
                raise ValueError("missing subject/summary")
            return {
                "subject": subject,
                "summary": summary,
                "keywords": list(data.get("keywords", [])),
                "description": str(data.get("description", "")),
            }

        def _feedback(exc: Exception, prev: str) -> str:
            return (
                f"Your previous response could not be parsed: {exc}. "
                "Return ONLY a JSON object with non-empty 'subject' and 'summary', "
                "plus 'keywords' and 'description'."
            )

        fallback = {
            "subject": frames[0].caption[:50] if frames else "Unknown activity",
            "summary": f"Activity from {time_span} with {len(frames)} observations.",
            "keywords": [],
            "description": frame_sequence,
        }
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            feedback_on_retry=_feedback,
            fallback=fallback,
            call_name="episode_summary",
        )
        return result if result is not None else fallback

    # ==================== V2: Stream 模式 ====================

    async def process_caption_chunk(
        self,
        new_frames: List[FrameCaption],
        chunk_time_span: str,
        chunk_description: str,
    ) -> Optional[VideoEpisode]:
        """V2 流式边界入口（每 10s window 调用一次）。

        设计：
          - buffer 里同时维护 frame_captions（2s 粒度，供 finalize 时 summary/fact 用）
            和 chunk_descriptions（10s 粒度，仅供 LLM 判边界）。
          - LLM 判边界时只喂 descriptions 序列（token 紧凑、聚焦）。
          - finalize 时 summary 仍基于 frame captions（细粒度不丢）。

        Args:
            new_frames: 新来的 10s 窗口的所有 2s frame captions
            chunk_time_span: 新窗口的整体时间范围，如 "1-00:00:00-00:00:10"
            chunk_description: 新窗口的整体 10s description（覆盖帧内所有要点）

        Returns:
            若出 episode 则返回，否则 None。
        """
        if not new_frames:
            # 即使没有帧，也记录 description（边界判断时使用）
            if chunk_description:
                self._chunk_descriptions.append((chunk_time_span, chunk_description))
            return None

        # 1. 硬边界：天变化 / time gap（基于 chunk 首帧）
        first_new = new_frames[0]
        completed_episode: Optional[VideoEpisode] = None

        if self._buffer and self._check_hard_boundary(first_new):
            completed_episode = await self._finalize_episode()
            # finalize 已清空 buffer + chunk_descriptions，下面把新 chunk 当新 episode 起点

        # 2. 软边界（LLM 判断）
        #    需要：buffer 非空（cold-start 不判） + min_buffer_frames 满足
        if completed_episode is None and self._chunk_descriptions:
            buffer_len_frames = len(self._buffer) + len(new_frames)
            if buffer_len_frames > self._min_buffer_frames:
                boundary = await self._detect_boundary_stream(
                    new_chunk_time_span=chunk_time_span,
                    new_chunk_description=chunk_description,
                    new_frames=new_frames,
                )
                if boundary.should_end:
                    # 先 finalize 当前 buffer（不含新 chunk）→ 作为一个 episode
                    logger.info(
                        f"[stream] 边界命中 (confidence={boundary.confidence:.2f}): "
                        f"{boundary.reasoning[:80]}"
                    )
                    if self._buffer:
                        completed_episode = await self._finalize_episode()

        # 3. 把新 chunk 的 frames + description 加入 buffer
        self._buffer.extend(new_frames)
        if chunk_description:
            self._chunk_descriptions.append((chunk_time_span, chunk_description))

        # 4. max_buffer 硬保护
        if self._buffer_duration() >= self._max_buffer_seconds:
            logger.info(
                f"[stream] Buffer 达到最大时长 {self._max_buffer_seconds}s，强制生成 episode"
            )
            # 注意：若 completed_episode 已存在，这次 finalize 是下一个
            # 但单次 process_caption_chunk 只返回一个 episode —— 以 completed_episode 为主，
            # max_buffer 触发的 episode 下次调用或 flush 时再出（实际不可能两次都命中，buffer 会被清空）
            if completed_episode is None:
                completed_episode = await self._finalize_episode()
            else:
                # 极端情况：先硬边界/软边界切一刀，然后新 chunk 自身又撑爆 buffer
                # —— 在 V2 粒度下不太可能，但为完整性保留日志
                logger.warning(
                    "[stream] 单次 chunk 触发两次 finalize，第二次 episode 在下次 flush 产出"
                )

        return completed_episode

    async def _detect_boundary_stream(
        self,
        new_chunk_time_span: str,
        new_chunk_description: str,
        new_frames: List[FrameCaption],
    ) -> BoundaryResult:
        """V2 stream 边界检测（frames-only）。

        输入：
          - buffer 里最近 ``boundary_recent_window_k`` 个 window 的 2s frame captions
          - 新 chunk 的所有 frame captions

        不喂 chunk descriptions —— VLM 的整体描述在镜头切换时会差异过大，
        容易误导边界 LLM。直接用帧级 caption 判断稳定锚点是否持续。

        Note: ``new_chunk_description`` 仍接收但不用（保持签名稳定，
        下游 process_caption_chunk 不必改）。
        """
        _ = new_chunk_description  # 显式标注未使用，避免 lint 报警
        if not self._chunk_descriptions:
            # 即使不用 description 内容，chunk_descriptions 的数量仍代表 buffer 的 window 数
            return BoundaryResult(should_end=False, should_wait=True)

        # (1) 最近 K 个 window 的 frame captions（buffer 里的稳定锚点来源）
        k = max(0, self._boundary_recent_window_k)
        recent_frames_text = "(none)"
        if k > 0:
            recent_spans = {ts for ts, _ in self._chunk_descriptions[-k:]}
            recent_frames = [
                fc for fc in self._buffer
                if fc.window_time_span in recent_spans
            ]
            if recent_frames:
                recent_frames_text = "\n".join(
                    f"[{fc.frame_time_span}] {fc.caption}" for fc in recent_frames
                )

        # (2) 新 chunk 的 frame captions
        new_frames_text = "\n".join(
            f"[{fc.frame_time_span}] {fc.caption}" for fc in new_frames
        ) or "(no frames)"

        if self._dataset_mode == "holoassist":
            boundary_template = EPISODE_BOUNDARY_STREAM_HOLOASSIST_PROMPT
        elif self._dataset_mode in ("ovobench", "forward"):
            boundary_template = EPISODE_BOUNDARY_STREAM_OVOBENCH_PROMPT
        elif self._dataset_mode == "estpbench":
            boundary_template = EPISODE_BOUNDARY_STREAM_ESTP_PROMPT
        elif self._dataset_mode == "thirdperson":
            # 2026-07-10: day/month 游戏视频用游戏语义单元边界(整场BOSS战/剧情/探索/菜单),
            # 替换原通用兜底版(体育综艺锚点, 游戏上失效导致120s硬切)
            boundary_template = EPISODE_BOUNDARY_STREAM_GAME_PROMPT
        elif self._dataset_mode in ("egolife", "egoschema"):
            boundary_template = EPISODE_BOUNDARY_STREAM_FIRST_PERSON_PROMPT
        else:
            boundary_template = EPISODE_BOUNDARY_STREAM_PROMPT
        prompt = boundary_template.format(
            recent_buffer_frames=recent_frames_text,
            recent_k=k,
            new_chunk_time_span=new_chunk_time_span,
            new_chunk_frames=new_frames_text,
        )

        def _parse(response: str) -> BoundaryResult:
            data = parse_json_loose(response)
            if "should_end" not in data:
                raise ValueError("missing 'should_end'")
            should_end = bool(data.get("should_end", False))
            return BoundaryResult(
                should_end=should_end,
                should_wait=not should_end,
                confidence=float(data.get("confidence", 0.5)),
                reasoning=str(data.get("reasoning", "")),
                split_at_frame=None,
            )

        fallback = BoundaryResult(should_end=False, should_wait=True)
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            fallback=fallback,
            call_name="boundary_stream",
        )
        return result if result is not None else fallback

    # ==================== Flush ====================

    async def flush(self) -> Optional[VideoEpisode]:
        """强制刷新剩余 buffer 为一个 episode"""
        if not self._buffer:
            return None
        logger.info(f"强制刷新 buffer ({len(self._buffer)} 帧)")
        return await self._finalize_episode()

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    @property
    def completed_episodes(self) -> List[VideoEpisode]:
        return self._completed_episodes
