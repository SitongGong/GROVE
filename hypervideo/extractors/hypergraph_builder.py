"""
超图构建编排器

接收30秒窗口 caption → 拆解为帧级 → 流式构建三层超图。
"""

import asyncio
import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional
from uuid import uuid4

from ..config import HyperVideoConfig
from ..structure import VideoHypergraph
from ..types import (
    FrameCaption,
    VideoEpisode,
    VideoFact,
    VideoTopic,
    parse_frame_time_to_seconds,
)
from .episode_segmenter import VideoEpisodeSegmenter
from .fact_deduplicator import FactDeduplicator
from .fact_extractor import FactExtractionResult, VideoFactExtractor
from .llm_utils import get_accumulated_stats, reset_stats
from .timing_utils import (
    atimed,
    format_timing_table,
    get_timing_stats,
    log_timing_summary,
    reset_timing,
)
from .topic_aggregator import TopicResult, VideoTopicAggregator

logger = logging.getLogger(__name__)


def _seconds_to_day_time(sec: float, day: int) -> str:
    """绝对秒数 → "DAY{day}-HH:MM:SS" 格式（fact.temporal 兜底用）。"""
    s = max(0, int(sec))
    # 注意 sec 在视频级是相对 day 首的秒数；我们这里假设 sec 是 absolute，
    # 但实际 VideoEpisode.start_seconds 是从 video_start_time 起的绝对秒
    # 这里取 sec % 86400 做 HH:MM:SS 拆分，保留 day 字段
    secs_in_day = s % 86400
    h = secs_in_day // 3600
    m = (secs_in_day % 3600) // 60
    ss = secs_in_day % 60
    return f"DAY{max(1, int(day))}-{h:02d}:{m:02d}:{ss:02d}"


class VideoHypergraphBuilder:
    """超图构建编排器。

    核心流程：
    1. 接收30秒窗口 caption → 拆解为帧级 FrameCaption
    2. 逐帧送入 EpisodeSegmenter 检测语义边界
    3. Episode 完成后：主题聚合 + 事实提取（默认并行）
    4. 更新超图结构（节点 + 超边 + 双向链接）
    5. 触发后台 fact 去重（可选）
    6. 标记索引为 dirty，下次检索时重建
    """

    def __init__(
        self,
        llm_func: Callable[..., Awaitable[str]],
        embedding_func: Optional[Callable] = None,
        config: Optional[HyperVideoConfig] = None,
        working_dir: Optional[str] = None,
    ):
        self._config = config or HyperVideoConfig()
        self._llm_func = llm_func
        self._embedding_func = embedding_func
        self._working_dir = working_dir  # 只有 visual_index 需要；save/load 时 caller 还会再传一次

        # 超图
        self._hypergraph = VideoHypergraph()

        # 子模块
        # 别名: ovobench_rt_qaware 仅影响 fact_extractor (新增 q-aware fact prompt),
        # 其它子模块 (segmenter/topic_aggregator) 沿用 ovobench 行为.
        _seg_topic_mode = self._config.dataset_mode
        if _seg_topic_mode == "ovobench_rt_qaware":
            _seg_topic_mode = "ovobench"
        # estpbench_qaware 仅影响 fact_extractor (新增 q-aware fact prompt),
        # segmenter/topic_aggregator 沿用原 estpbench 行为(它们有 estpbench 专属分支)。
        elif _seg_topic_mode == "estpbench_qaware":
            _seg_topic_mode = "estpbench"
        self._segmenter = VideoEpisodeSegmenter(
            llm_func=llm_func,
            max_buffer_seconds=self._config.max_buffer_seconds,
            min_buffer_frames=self._config.min_buffer_frames,
            gap_threshold_seconds=self._config.gap_threshold_seconds,
            boundary_check_every_n_frames=self._config.boundary_check_every_n_frames,
            max_retries=self._config.llm_max_retries,
            backoff_base=self._config.llm_retry_backoff_base,
            episode_summary_min_sentences=self._config.episode_summary_min_sentences,
            episode_summary_max_sentences=self._config.episode_summary_max_sentences,
            boundary_recent_window_k=self._config.boundary_recent_window_k,
            dataset_mode=_seg_topic_mode,
        )
        # forward 模式: 把 questions 注入 segmenter，episode summary 时使用
        if self._config.dataset_mode == "forward":
            self._segmenter._forward_questions = (
                getattr(self._config, "forward_questions", None) or []
            )
        self._topic_aggregator = VideoTopicAggregator(
            llm_func=llm_func,
            embedding_func=embedding_func,
            similarity_threshold=self._config.topic_similarity_threshold,
            max_episodes_per_topic=self._config.max_episodes_per_topic,
            max_retries=self._config.llm_max_retries,
            backoff_base=self._config.llm_retry_backoff_base,
            topic_match_batch_size=self._config.topic_match_batch_size,
            topic_resynthesis_recent_full_count=self._config.topic_resynthesis_recent_full_count,
            summary_min_sentences=self._config.topic_summary_min_sentences,
            summary_max_sentences=self._config.topic_summary_max_sentences,
            dataset_mode=_seg_topic_mode,
        )
        # 注入 episode resolver，使 topic 更新可基于完整 episode 历史重合成
        self._topic_aggregator.set_episode_resolver(self._resolve_episode)

        self._fact_extractor = VideoFactExtractor(
            llm_func=llm_func,
            max_facts_per_episode=self._config.max_facts_per_episode,
            max_retries=self._config.llm_max_retries,
            backoff_base=self._config.llm_retry_backoff_base,
            merge_extraction_and_roles=self._config.merge_fact_extraction_and_roles,
            dataset_mode=self._config.dataset_mode,
            task_type=getattr(self._config, "holoassist_task_type", None),
            task_error_hints=getattr(self._config, "holoassist_task_error_hints", None),
            forward_questions=getattr(self._config, "forward_questions", None) or [],
            forward_viewpoint=getattr(self._config, "forward_viewpoint", "third_person"),
        )

        # V2 路径（boundary_strategy="stream"）默认关闭 fact 跨 episode 去重
        # —— 每个 fact 紧圈在单一 episode，避免"加分事件"被合并
        v2_active = self._config.boundary_strategy == "stream"
        dedup_enabled = self._config.fact_dedup_enabled and not v2_active

        # Fact 后台去重器
        self._fact_deduplicator: Optional[FactDeduplicator] = None
        if dedup_enabled:
            self._fact_deduplicator = FactDeduplicator(
                llm_func=llm_func,
                hypergraph=self._hypergraph,
                max_concurrent=self._config.fact_dedup_max_concurrent,
                max_retries=self._config.llm_max_retries,
                backoff_base=self._config.llm_retry_backoff_base,
            )
        elif v2_active and self._config.fact_dedup_enabled:
            logger.info(
                "[HypergraphBuilder] V2 stream 模式下自动关闭 fact 跨 episode 去重"
            )

        # Visual embedding 索引（可选）
        self._visual_index = None
        if self._config.visual_embedding_enabled and self._working_dir is not None:
            try:
                from ..index.visual_embedding_index import WindowVisualIndex
                self._visual_index = WindowVisualIndex(
                    working_dir=self._working_dir,
                    embedding_dim=self._config.visual_embedding_dim,
                    namespace=self._config.visual_retrieval_namespace,
                    device=self._config.visual_embedding_device,
                    use_fp16=self._config.visual_embedding_use_fp16,
                )
            except Exception as e:
                logger.warning(
                    f"[HypergraphBuilder] 初始化 WindowVisualIndex 失败，visual 检索将不可用: {e}"
                )
        elif self._config.visual_embedding_enabled and self._working_dir is None:
            logger.warning(
                "[HypergraphBuilder] visual_embedding_enabled=True 但未传入 working_dir，visual 索引跳过"
            )

        # 索引状态
        self._index_dirty = False

        # 计数器（用于 role_reassignment_every_n）
        self._topic_update_counter: Dict[str, int] = {}

    @property
    def hypergraph(self) -> VideoHypergraph:
        return self._hypergraph

    @property
    def index_dirty(self) -> bool:
        return self._index_dirty

    def mark_index_clean(self):
        self._index_dirty = False

    def get_llm_stats(self) -> Dict[str, Any]:
        """返回累计 LLM 调用统计（自上次 reset 以来）。"""
        return get_accumulated_stats()

    def reset_llm_stats(self) -> None:
        reset_stats()

    # ---- Timing ----

    def get_timing_stats(self) -> Dict[str, Dict[str, float]]:
        """返回每个步骤的耗时统计。"""
        return get_timing_stats()

    def reset_timing(self) -> None:
        reset_timing()

    def log_timing_summary(self, prefix: str = "") -> None:
        """打印一条人类可读的耗时汇总日志。"""
        log_timing_summary(prefix)

    def format_timing_table(self) -> str:
        return format_timing_table()

    @property
    def visual_index(self):
        """访问 WindowVisualIndex（未启用时返回 None）。"""
        return self._visual_index

    def index_window_visual(
        self,
        window_time_span: str,
        base64_frames: List[str],
    ) -> None:
        """给一个 VLM window 存一条 visual embedding。

        流程脚本（如 streamingbench_hyper_processing.py）在 VLM 产出 caption 之后
        立即调用本方法，直接复用 base64_frames（避免二次解码）。

        关闭 visual_embedding_enabled 或 visual_index 初始化失败时为 no-op。
        """
        if self._visual_index is None:
            return
        try:
            self._visual_index.upsert_window(window_time_span, base64_frames)
        except Exception as e:
            logger.warning(
                f"[HypergraphBuilder] index_window_visual 失败 ts={window_time_span}: {e}"
            )

    def _resolve_episode(self, episode_id: str) -> Optional[VideoEpisode]:
        """topic aggregator 注入的 resolver：从 hypergraph 取回 VideoEpisode。"""
        node = self._hypergraph.get_episode(episode_id)
        if node is None:
            return None
        return node.to_video_episode()

    # ---- 核心流式处理 ----

    async def process_window_caption(
        self,
        caption_dict: dict,
        time_span: str,
        day_num: int,
    ) -> List[VideoEpisode]:
        """处理一个30秒窗口的 caption — 拆解为帧级再逐帧处理。

        Args:
            caption_dict: {"dense_caption": {"DAY1-11:09:28-11:09:33": "...", ...},
                          "description": "整体描述"}
            time_span: "1-11:09:26-11:10:00" 窗口时间范围
            day_num: 天数

        Returns:
            本次调用中完成的 episode 列表（可能为空，也可能有多个）
        """
        # 1. 拆解为帧级 FrameCaption
        frame_captions = self._decompose_window(caption_dict, time_span, day_num)

        if not frame_captions:
            logger.warning(f"窗口 {time_span} 拆解后无帧级 caption")
            return []

        # 2. 送入 segmenter — 根据 config 选择 frame / window 模式
        completed_episodes: List[VideoEpisode] = []
        mode = getattr(self._config, "boundary_detection_mode", "frame")
        if mode == "window":
            completed_episodes = await self._segmenter.process_frame_window(
                frame_captions,
            )
        elif mode == "window_binary":
            completed_episodes = await self._segmenter.process_frame_window_binary(
                frame_captions,
            )
        else:
            for fc in frame_captions:
                episode = await self._segmenter.process_frame_caption(fc)
                if episode is not None:
                    completed_episodes.append(episode)

        # 3. 处理每个完成的 episode
        for episode in completed_episodes:
            await self._process_completed_episode(episode)

        return completed_episodes

    async def process_window_caption_v2(
        self,
        caption_dict: dict,
        time_span: str,
        day_num: int,
    ) -> List[VideoEpisode]:
        """V2 流式建图入口：每 10s window 调用一次。

        caption_dict 结构与旧版兼容：
          {
            "dense_caption": {"DAY1-00:00:00-00:00:02": "...", ...},  # 2s 粒度
            "description": "<10s 整体描述>",
          }

        内部流程:
          1. _decompose_window 拆出所有 2s frame captions
          2. 调 segmenter.process_caption_chunk(frames, time_span, description)
          3. 若出 episode，走 _process_completed_episode（topic/fact 入图）
        """
        async with atimed("window_total"):
            # 1. 拆帧
            frame_captions = self._decompose_window(caption_dict, time_span, day_num)
            if not frame_captions:
                logger.warning(f"[V2] 窗口 {time_span} 无 frame captions")
                return []

            description = caption_dict.get("description", caption_dict.get("caption", ""))
            if not description:
                description = " ".join(fc.caption for fc in frame_captions)[:500]
                logger.warning(
                    f"[V2] 窗口 {time_span} 缺 description，用 frame captions 拼接兜底"
                )

            # 2. 流式送 segmenter
            completed: List[VideoEpisode] = []
            episode = await self._segmenter.process_caption_chunk(
                new_frames=frame_captions,
                chunk_time_span=time_span,
                chunk_description=description,
            )
            if episode is not None:
                completed.append(episode)

            # 3. 把完成的 episode 送下游
            for ep in completed:
                async with atimed("episode_total"):
                    await self._process_completed_episode(ep)

            return completed

    def _decompose_window(
        self,
        caption_dict: dict,
        time_span: str,
        day_num: int,
    ) -> List[FrameCaption]:
        """将30秒窗口 caption 拆解为帧级 FrameCaption 列表。

        caption_dict 格式:
        {
            "dense_caption": {
                "DAY1-11:09:28-11:09:33": "用户右手拿起蓝色马克杯",
                ...
            },
            "description": "用户从厨房拿杯子去饮水机接水喝"
        }
        """
        frame_captions = []

        dense_caption = caption_dict.get("dense_caption", {})
        window_description = caption_dict.get("description", caption_dict.get("caption", ""))

        if dense_caption:
            for frame_time_key in sorted(dense_caption.keys()):
                caption_text = dense_caption[frame_time_key]
                if not caption_text or not isinstance(caption_text, str):
                    continue

                fc = FrameCaption(
                    frame_time_span=frame_time_key,
                    caption=caption_text,
                    day=day_num,
                    start_seconds=parse_frame_time_to_seconds(frame_time_key, "start"),
                    end_seconds=parse_frame_time_to_seconds(frame_time_key, "end"),
                    window_time_span=time_span,
                    window_description=window_description,
                )
                frame_captions.append(fc)
        else:
            frames = caption_dict.get("frames", {})
            if frames and isinstance(frames, dict):
                all_text = " ".join(str(v) for v in frames.values() if v)
                if all_text.strip():
                    fc = FrameCaption(
                        frame_time_span=f"DAY{time_span}",
                        caption=all_text,
                        day=day_num,
                        start_seconds=parse_frame_time_to_seconds(
                            str(day_num) + "-" + time_span.split("-", 1)[-1] if "-" in time_span else time_span, "start"
                        ),
                        end_seconds=parse_frame_time_to_seconds(
                            str(day_num) + "-" + time_span.split("-", 1)[-1] if "-" in time_span else time_span, "end"
                        ),
                        window_time_span=time_span,
                        window_description=window_description,
                    )
                    frame_captions.append(fc)

        return frame_captions

    def _gather_context_frames(
        self,
        current_episode: VideoEpisode,
        max_context_seconds: float = 30.0,
        max_context_frames: int = 30,
    ) -> List["FrameCaption"]:
        """收集当前 episode 之前若干秒/帧的 frame_captions 作为只读上下文。

        从 hypergraph 已有的 episodes 里取最近的 N 个 episode 的尾部帧,
        合并成一段连续的 prior context,主要服务于 HoloAssist 跨 episode
        wrong-order/retry/undo 检测。

        策略:
          - 取 end_seconds < current.start_seconds 的 episode
          - 按 end_seconds desc 排序,从近到远收集 frame_captions
          - 累计 frame 数到 ``max_context_frames`` 或时间跨度到
            ``max_context_seconds`` 即停
          - 返回的列表按时间正序 (旧→新)
        """
        cur_start = current_episode.start_seconds
        prior_eps = [
            ep for ep in self._hypergraph.episodes.values()
            if ep.end_seconds <= cur_start
        ]
        if not prior_eps:
            return []
        prior_eps.sort(key=lambda e: e.end_seconds, reverse=True)

        collected: List["FrameCaption"] = []
        time_floor = cur_start - max_context_seconds
        for ep_node in prior_eps:
            if ep_node.end_seconds < time_floor:
                break
            try:
                ep_obj = ep_node.to_video_episode()
            except Exception:
                continue
            for fc in reversed(ep_obj.frame_captions):
                if fc.start_seconds < time_floor:
                    break
                collected.append(fc)
                if len(collected) >= max_context_frames:
                    break
            if len(collected) >= max_context_frames:
                break

        # 收集顺序是新→旧, 反转回旧→新
        collected.reverse()
        return collected

    async def _process_completed_episode(self, episode: VideoEpisode):
        """处理一个完成的 episode：添加节点 → 主题聚合 + 事实提取 → 更新超图"""
        # 1. 添加 Episode 节点到超图
        self._hypergraph.add_episode_node(episode)

        # 2. 并行执行：主题聚合 + 事实提取
        #    fact 抽取只需要 episode 自身作为上下文，可以和 topic 匹配/创建并行跑。
        #    传 topic_stub 避免 fact_extractor 签名变更。
        existing_topics = self._hypergraph.get_all_topics()
        # topic_id 用占位符；fact 入图时由 _apply_fact_result 改写为真实 topic_id
        topic_stub = VideoTopic(
            topic_id=f"__stub_{episode.episode_id}",
            title=episode.subject or "Untitled",
            summary=episode.summary or "",
            episode_ids=[episode.episode_id],
            timestamp=episode.end_seconds,
            keywords=list(episode.keywords or []),
        )

        # EgoLife: 额外并行一路"积累事件抽取"(drink/sit/phone_use 时间点事件)
        #  与 fact 抽取同层级并行；结果不进 fact 节点, 单独存到 accumulative_events。
        egolife_accu_on = (
            self._config.dataset_mode == "egolife"
            and getattr(self._config, "egolife_accumulative_event_enabled", True)
        )

        # HoloAssist: 给 fact extractor 注入"近邻 episode 的尾部 N 帧"作为只读上下文,
        # 让 LLM 能看到跨 episode 的 wrong-order/retry/undo 模式。
        # 单 episode 才 5-10 帧, 而 GT 错误模式通常跨 15-30s,所以必须看更宽窗口。
        context_frames = self._gather_context_frames(episode) if self._config.dataset_mode == "holoassist" else None

        if self._config.parallel_topic_fact_extraction:
            topic_task = asyncio.create_task(
                self._topic_aggregator.process_episode(episode, existing_topics)
            )
            fact_task = asyncio.create_task(
                self._fact_extractor.extract_facts(
                    topic_stub, [episode], context_frames=context_frames,
                )
            )
            tasks = [topic_task, fact_task]
            accu_task = None
            if egolife_accu_on:
                accu_task = asyncio.create_task(
                    self._fact_extractor.extract_accumulative_events(
                        episode, day_num=episode.day or 1,
                    )
                )
                tasks.append(accu_task)
            results = await asyncio.gather(*tasks)
            topic_result, fact_result = results[0], results[1]
            accu_events = results[2] if accu_task is not None else []
        else:
            topic_result = await self._topic_aggregator.process_episode(episode, existing_topics)
            fact_result = await self._fact_extractor.extract_facts(
                topic_stub, [episode], context_frames=context_frames,
            )
            if egolife_accu_on:
                accu_events = await self._fact_extractor.extract_accumulative_events(
                    episode, day_num=episode.day or 1,
                )
            else:
                accu_events = []

        # 3. 更新/创建 Topic 节点
        await self._apply_topic_result(topic_result, episode)

        # 4. Fact 节点入图 + 超边
        self._apply_fact_result(fact_result, episode, topic_result.topic.topic_id)

        # 4.5 EgoLife 积累事件写入超图（不进 fact 节点，不进 BM25 索引）
        for ev in accu_events:
            self._hypergraph.append_accumulative_event(ev)

        # 5. 标记索引需要更新
        self._index_dirty = True

        # 6. commit segmenter 的 pending buffer (此前 _finalize_episode 未清, 用作 resume 容灾)
        # 此时 episode 节点 + facts + topic + accu_events 都已入图, 可以安全清掉 segmenter buffer
        try:
            self._segmenter.commit_pending_episode(episode.episode_id)
        except Exception as e:
            logger.warning(f"commit_pending_episode failed for {episode.episode_id}: {e}")

        logger.info(
            f"超图更新完成: episode='{episode.subject}', "
            f"topic='{topic_result.topic.title}' ({'新建' if topic_result.is_new else '更新'}), "
            f"facts={len(fact_result.facts)}, "
            f"stats={self._hypergraph.get_stats()}"
        )

        # 6. 触发后台 fact 去重（不阻塞主路径）
        if self._fact_deduplicator is not None and fact_result.facts:
            recent_facts = self._recent_facts_in_topic(
                topic_result.topic.topic_id,
                exclude_episode=episode.episode_id,
                limit_episodes=self._config.fact_dedup_window_episodes,
            )
            self._fact_deduplicator.schedule(
                topic_id=topic_result.topic.topic_id,
                new_facts=fact_result.facts,
                recent_facts=recent_facts,
            )

    async def _apply_topic_result(
        self, topic_result: TopicResult, episode: VideoEpisode
    ) -> None:
        """把 topic_result 写入超图。"""
        if topic_result.is_new:
            eh_id = f"eh_{uuid4()}"
            self._hypergraph.add_topic_node(topic_result.topic, episode_hyperedge_id=eh_id)
            self._hypergraph.add_episode_hyperedge(
                hyperedge_id=eh_id,
                relation=topic_result.episode_roles,
                weights=topic_result.episode_weights,
                topic_node_id=topic_result.topic.topic_id,
                coherence_score=topic_result.coherence_score,
            )
            self._hypergraph.update_topic_episode_hyperedge_link(
                topic_result.topic.topic_id, eh_id
            )
            return

        # 更新已有 topic
        self._hypergraph.update_topic_node(topic_result.topic)

        topic_node = self._hypergraph.get_topic(topic_result.topic.topic_id)
        if topic_node and topic_node.episode_hyperedge_id:
            old_eh_id = topic_node.episode_hyperedge_id
            if old_eh_id in self._hypergraph.episode_hyperedges:
                eh = self._hypergraph.episode_hyperedges[old_eh_id]

                # 计数并决定是否走 LLM 重算 role/coherence
                topic_id = topic_result.topic.topic_id
                self._topic_update_counter[topic_id] = (
                    self._topic_update_counter.get(topic_id, 0) + 1
                )
                every_n = max(1, self._config.role_reassignment_every_n)
                should_recompute = (self._topic_update_counter[topic_id] % every_n == 0)

                if should_recompute:
                    topic_episodes = []
                    for eid in topic_result.topic.episode_ids:
                        ep = self._resolve_episode(eid)
                        if ep is not None:
                            topic_episodes.append(ep)
                    if topic_episodes:
                        try:
                            roles, weights, coherence = await self._topic_aggregator.assign_episode_roles_with_llm(
                                topic_result.topic, topic_episodes
                            )
                            eh.relation = roles
                            eh.weights = weights
                            eh.coherence_score = coherence
                            for ep_id, role in roles.items():
                                ep_node = self._hypergraph.episodes.get(ep_id)
                                if ep_node is not None:
                                    ep_node.hyperedge[old_eh_id] = role
                            logger.info(
                                f"Topic {topic_id} 第 {self._topic_update_counter[topic_id]} 次更新 → "
                                f"重算 role/coherence={coherence:.2f}"
                            )
                            return
                        except Exception as e:
                            logger.warning(
                                f"Topic role/coherence 重算失败: {e}，退回到 dict merge"
                            )

                # 默认路径：dict merge
                new_relation = dict(eh.relation)
                new_weights = dict(eh.weights) if eh.weights else {}
                new_relation.update(topic_result.episode_roles)
                new_weights.update(topic_result.episode_weights)
                eh.relation = new_relation
                eh.weights = new_weights
                for ep_id, role in topic_result.episode_roles.items():
                    if ep_id in self._hypergraph.episodes:
                        self._hypergraph.episodes[ep_id].hyperedge[old_eh_id] = role
        else:
            # topic 存在但没有超边（异常情况），创建新超边
            eh_id = f"eh_{uuid4()}"
            self._hypergraph.add_episode_hyperedge(
                hyperedge_id=eh_id,
                relation=topic_result.episode_roles,
                weights=topic_result.episode_weights,
                topic_node_id=topic_result.topic.topic_id,
                coherence_score=topic_result.coherence_score,
            )
            self._hypergraph.update_topic_episode_hyperedge_link(
                topic_result.topic.topic_id, eh_id
            )

    def _apply_fact_result(
        self,
        fact_result: FactExtractionResult,
        episode: VideoEpisode,
        topic_id: str,
    ) -> None:
        """把 fact 节点 + 超边写入超图。topic_id 用于修正 stub 引用。

        V2 要求 fact.temporal 必填，缺失时用 episode.start_seconds 兜底。
        V2 要求 episode_ids 紧圈在当前 episode，长度恒 = 1。
        """
        if not fact_result.facts:
            return

        # episode 时间字符串用作 temporal 兜底
        ep_start_str = _seconds_to_day_time(episode.start_seconds, episode.day)

        for fact in fact_result.facts:
            # 修正 stub topic_id（抽取时 topic 尚未出结果）
            if not fact.topic_id or fact.topic_id.startswith("__stub_"):
                fact.topic_id = topic_id
            # V2: temporal 必填 → 缺失时兜底
            if self._config.fact_temporal_required and not (fact.temporal or "").strip():
                fact.temporal = ep_start_str
                logger.debug(
                    f"[fact] fact {fact.fact_id[:8]} temporal 缺失，兜底为 {ep_start_str}"
                )
            # V2: episode 紧圈 → 强制 episode_ids == [episode.episode_id]
            if self._config.boundary_strategy == "stream":
                fact.episode_ids = [episode.episode_id]

        for fact in fact_result.facts:
            self._hypergraph.add_fact_node(fact)

        fh_id = f"fh_{uuid4()}"
        self._hypergraph.add_fact_hyperedge(
            hyperedge_id=fh_id,
            relation=fact_result.roles,
            weights=fact_result.weights,
            episode_node_id=episode.episode_id,
            extraction_confidence=fact_result.extraction_confidence,
        )
        self._hypergraph.update_episode_fact_hyperedge_link(episode.episode_id, fh_id)

    def _recent_facts_in_topic(
        self, topic_id: str, exclude_episode: str, limit_episodes: int
    ) -> List[VideoFact]:
        """取该 topic 下最近 K 个 episode 的 fact（排除当前 episode）。"""
        topic_node = self._hypergraph.get_topic(topic_id)
        if topic_node is None:
            return []
        ep_ids = [eid for eid in topic_node.episode_ids if eid != exclude_episode]
        if not ep_ids:
            return []
        recent_eps = ep_ids[-max(1, limit_episodes):]
        facts: List[VideoFact] = []
        for eid in recent_eps:
            for f_node in self._hypergraph.get_facts_for_episode(eid):
                facts.append(f_node.to_video_fact())
        return facts

    # ---- 刷新和持久化 ----

    async def flush(self) -> List[VideoEpisode]:
        """强制刷新 segmenter 中的剩余 buffer，并等待后台任务完成。"""
        episodes = []
        episode = await self._segmenter.flush()
        if episode:
            episodes.append(episode)
            await self._process_completed_episode(episode)
        # 等后台 dedup 任务跑完
        if self._fact_deduplicator is not None:
            await self._fact_deduplicator.flush()
        return episodes

    # ------------------------------------------------------
    # Segmenter 状态转发(供外层 checkpoint 使用)
    # ------------------------------------------------------

    def get_segmenter_state(self) -> Dict:
        """返回 episode_segmenter 当前 in-memory 状态(buffer+计数器+chunk_descriptions)。"""
        return self._segmenter.get_state()

    def restore_segmenter_state(self, state: Dict) -> None:
        """resume 时把 segmenter 状态还原。"""
        if state:
            self._segmenter.set_state(state)

    # ------------------------------------------------------
    # 持久化
    # ------------------------------------------------------

    BUILDER_STATE_FILENAME = "builder_state.json"

    def save(self, working_dir: str):
        """保存超图 + segmenter buffer 状态。"""
        hg_path = os.path.join(working_dir, self._config.hypergraph_filename)
        self._hypergraph.save(hg_path)
        logger.info(f"超图已保存到 {hg_path}")
        if self._visual_index is not None:
            self._visual_index.save()

        # 同步存 segmenter 状态(buffer + chunk_descriptions)
        try:
            import json as _json
            state_path = os.path.join(working_dir, self.BUILDER_STATE_FILENAME)
            tmp_path = state_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                _json.dump({"segmenter_state": self.get_segmenter_state()},
                           f, ensure_ascii=False, indent=2, default=str)
            os.replace(tmp_path, state_path)
        except Exception as e:
            logger.warning(f"save builder_state failed: {e}")

    def load(self, working_dir: str):
        """加载超图 + segmenter buffer 状态(若存在)。"""
        hg_path = os.path.join(working_dir, self._config.hypergraph_filename)
        if os.path.exists(hg_path):
            self._hypergraph = VideoHypergraph.load(hg_path)
            # 注意：load 后 fact_deduplicator 持有的是旧 hypergraph 引用
            if self._fact_deduplicator is not None:
                self._fact_deduplicator._hypergraph = self._hypergraph
            self._index_dirty = True
            logger.info(f"超图已从 {hg_path} 加载, stats={self._hypergraph.get_stats()}")
        else:
            logger.info(f"超图文件不存在: {hg_path}，使用空超图")

        # 恢复 segmenter 状态
        state_path = os.path.join(working_dir, self.BUILDER_STATE_FILENAME)
        if os.path.exists(state_path):
            try:
                import json as _json
                with open(state_path, "r", encoding="utf-8") as f:
                    data = _json.load(f)
                self.restore_segmenter_state(data.get("segmenter_state", {}))
                logger.info(f"builder_state 已从 {state_path} 加载")
            except Exception as e:
                logger.warning(f"load builder_state failed: {e}")

    async def recover_pending_episode_if_any(self) -> Optional[VideoEpisode]:
        """resume 容灾入口: 若上次中断在 _process_completed_episode 中,
        segmenter._pending_episode_id 仍存在且 buffer 未清; 在主循环开始前
        重做一次 _finalize_episode + _process_completed_episode 把它入图。
        """
        pending_id = getattr(self._segmenter, "_pending_episode_id", None)
        if not pending_id:
            return None
        # 若该 pending_id 已经入图(成功 commit 了但状态没刷新), 跳过
        if pending_id in self._hypergraph.episodes:
            logger.info(f"[recover] pending_episode_id={pending_id} 已在图中, 直接 commit")
            self._segmenter.commit_pending_episode(pending_id)
            return None
        if not self._segmenter._buffer:
            logger.warning(f"[recover] pending_episode_id={pending_id} 但 buffer 为空, 无法重做")
            self._segmenter._pending_episode_id = None
            return None

        logger.info(
            f"[recover] redoing pending episode (prev id={pending_id}, "
            f"{len(self._segmenter._buffer)} frames in buffer)"
        )
        # 清掉旧 pending_id, _finalize_episode 会生成新 id
        self._segmenter._pending_episode_id = None
        episode = await self._segmenter._finalize_episode()
        await self._process_completed_episode(episode)
        return episode
