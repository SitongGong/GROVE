"""Plan E: episode-level pipelining.

与 pipeline.py（plan A）的区别：
- plan A：caption (producer) ∥ [segmenter + episode_build] (consumer)。
  consumer 内部串行，segmenter 和 episode_build 必须等同一窗口完成才能下个。
- plan E：caption (producer) ∥ segmenter (consumer-1) ∥ episode_build (consumer-2)。
  segmenter 一旦关闭一个 episode，立刻把 episode 丢给后台 builder 跑 topic+fact，
  segmenter 自己继续处理下一个 window。

约束（必须遵守，否则 segmenter 状态会错乱）：
1. segmenter._pending_episode_id 必须等 builder 调 commit_pending_episode 才清。
   未 commit 之前，segmenter buffer 头部保留前缀帧；新 window 仍可 append。
   ====> "最多 1 个 episode 在 builder 处理中" 才能保证 segmenter 看到的 buffer
   语义干净。所以 episode_queue 容量 = 1。
2. episode 入图必须按 episode_id 产生顺序串行（topic 列表的快照一致性）。
   实现上由 consumer-2 自身串行保证：它一次只拿一个 episode 走完整 build。

何时收益大：episode 关闭后 build 时间 (~10-20s topic+fact) 远大于 segmenter
推进 1-3 个窗口的时间 (~3-9s)。OVO/StreamingBench 这种 episode ~60s 间隔的
视频，预期 1.5x-2x。短 episode 视频收益较小。

完全不动 hypergraph_builder.py：通过传入两个独立的回调
(segment_only_fn, build_episode_only_fn) 让外层组合，回调内容由
hypergraph_builder_v2_split.SplitBuilder 提供（继承原 builder，只新增方法）。
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AsyncPipelineV2Stats:
    """Plan E 流水线的 per-video 统计."""
    total_seconds: float = 0.0
    n_windows: int = 0
    n_episodes: int = 0
    # caption: producer 总耗时（并发求和）
    caption_seconds: float = 0.0
    # segmenter: consumer-1 调 segment_only_fn 的累计耗时
    segmenter_seconds: float = 0.0
    # builder: consumer-2 调 build_episode_only_fn 的累计耗时
    builder_seconds: float = 0.0
    visual_index_seconds: float = 0.0
    flush_seconds: float = 0.0
    # consumer-1 等 caption 入堆的时间（高 => caption 是瓶颈）
    segmenter_wait_seconds: float = 0.0
    # consumer-2 等 episode 入队列的时间（高 => segmenter 不密 / episode 稀疏）
    builder_wait_seconds: float = 0.0
    # consumer-1 因为 episode_queue 满被 backpressure 的时间
    # （高 => builder 是瓶颈，flow control 在生效）
    segmenter_backpressure_seconds: float = 0.0
    skipped_windows: int = 0
    builder_failures: int = 0
    visual_index_failures: int = 0
    captions_per_window: List[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["captions_per_window"] = f"<{len(self.captions_per_window)} entries>"
        d["overlap_speedup_est"] = self._overlap_speedup_est()
        return d

    def _overlap_speedup_est(self) -> float:
        """sync 等价 = caption + segmenter + builder + visual + flush。
        plan E 理想 wall = max(caption, segmenter+visual, builder) + tail。"""
        sync_est = (
            self.caption_seconds
            + self.segmenter_seconds
            + self.builder_seconds
            + self.visual_index_seconds
            + self.flush_seconds
        )
        if self.total_seconds <= 0 or sync_est <= 0:
            return 1.0
        return sync_est / self.total_seconds


# 哨兵
_DONE = object()


async def build_video_async_v2(
    *,
    n_windows: int,
    caption_window_fn: Callable[[int], Optional[dict]],
    segment_only_fn: Callable[[int, dict], Awaitable[Any]],  # async, 返回 episode | None
    build_episode_only_fn: Callable[[Any], Awaitable[None]],  # async
    visual_index_fn: Callable[[int, dict], None],
    flush_segmenter_fn: Callable[[], Awaitable[Any]],  # async, 返回 episode | None
    flush_builder_fn: Callable[[], Awaitable[None]],  # async, 等 dedup 等收尾任务
    save_fn: Callable[[], None],
    progress_log_every: int = 10,
    caption_concurrency: int = 1,
    episode_queue_size: int = 1,
) -> AsyncPipelineV2Stats:
    """Plan E：caption / segmenter / episode-build 三段流水。

    Parameters
    ----------
    segment_only_fn(w_idx, payload) -> episode|None:
        负责：_decompose_window + segmenter.process_caption_chunk + add_episode_node
        （即"窗口处理"里"不需要 LLM 的部分"+ episode 节点入图）。
        返回 VideoEpisode（边界命中）或 None（继续累积）。
    build_episode_only_fn(episode) -> None:
        负责：topic+fact gather + 写图 + commit segmenter pending。
        必须串行（episode_queue_size=1）以保证 topic 列表的快照一致性 +
        segmenter pending 状态干净。
    episode_queue_size:
        episode 队列容量。**必须 = 1**（详见模块 docstring 约束 1）。
        放参数只是为了将来调优的口子；非 1 的语义未验证，会触发警告。
    """
    if episode_queue_size != 1:
        logger.warning(
            f"[pipeline_v2] episode_queue_size={episode_queue_size}≠1, segmenter "
            f"pending 状态一致性未验证；除非确认安全否则请勿调高。"
        )

    stats = AsyncPipelineV2Stats(n_windows=n_windows)
    t_total_start = time.time()
    loop = asyncio.get_event_loop()

    # caption 入堆（按 w_idx 排序，因为 caption 并发完成顺序不定）
    pending_heap: List[tuple] = []
    pending_lock = asyncio.Lock()
    caption_ready = asyncio.Event()
    captions_done = asyncio.Event()

    # episode 队列：segmenter -> builder
    episode_queue: asyncio.Queue = asyncio.Queue(maxsize=episode_queue_size)
    # builder 已完成的 episode 数（仅用于 stats / 日志）
    builder_done_count = 0

    # --------- caption producer ---------
    async def _caption_one(w_idx: int, sem: asyncio.Semaphore) -> None:
        async with sem:
            t0 = time.time()
            try:
                payload = await loop.run_in_executor(None, caption_window_fn, w_idx)
            except Exception as e:
                logger.error(f"[v2] caption window {w_idx+1}/{n_windows} failed: {e}")
                payload = None
            dt = time.time() - t0
        stats.caption_seconds += dt
        stats.captions_per_window.append({"w_idx": w_idx, "caption_sec": dt})
        if payload is None:
            stats.skipped_windows += 1
        async with pending_lock:
            heapq.heappush(pending_heap, (w_idx, payload))
            caption_ready.set()

    async def producer():
        sem = asyncio.Semaphore(max(1, caption_concurrency))
        tasks = [asyncio.create_task(_caption_one(w, sem)) for w in range(n_windows)]
        await asyncio.gather(*tasks, return_exceptions=True)
        captions_done.set()
        caption_ready.set()

    # --------- segmenter consumer (consumer-1) ---------
    # 按 w_idx 顺序从 pending_heap 取 caption，跑 segment_only_fn + visual_index
    # episode 命中则 put 进 episode_queue（可能 backpressure：queue 满则等）
    async def segmenter_consumer():
        next_expected = 0
        while next_expected < n_windows:
            t_wait = time.time()
            while True:
                async with pending_lock:
                    if pending_heap and pending_heap[0][0] == next_expected:
                        w_idx, payload = heapq.heappop(pending_heap)
                        break
                    if captions_done.is_set():
                        if not pending_heap:
                            w_idx, payload = next_expected, None
                            break
                        if pending_heap[0][0] > next_expected:
                            w_idx, payload = next_expected, None
                            break
                caption_ready.clear()
                try:
                    await asyncio.wait_for(caption_ready.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
            stats.segmenter_wait_seconds += (time.time() - t_wait)

            if payload is None:
                next_expected += 1
                continue

            # 跑 segmenter（含 add_episode_node）
            t_seg = time.time()
            episode = None
            try:
                episode = await segment_only_fn(w_idx, payload)
            except Exception as e:
                logger.error(f"[v2] segment window {w_idx+1}/{n_windows} failed: {e}")
                stats.builder_failures += 1
            stats.segmenter_seconds += (time.time() - t_seg)

            # visual index（便宜，串行紧跟 segmenter）
            t_vis = time.time()
            try:
                await loop.run_in_executor(None, visual_index_fn, w_idx, payload)
            except Exception as e:
                logger.warning(f"[v2] visual_index window {w_idx+1}/{n_windows} failed: {e}")
                stats.visual_index_failures += 1
            stats.visual_index_seconds += (time.time() - t_vis)

            # 命中 episode -> 投到队列，触发 builder（可能 backpressure）
            if episode is not None:
                t_bp = time.time()
                await episode_queue.put(episode)
                stats.segmenter_backpressure_seconds += (time.time() - t_bp)
                stats.n_episodes += 1

            if (w_idx + 1) % progress_log_every == 0:
                logger.info(
                    f"[v2] seg-progress {w_idx+1}/{n_windows} "
                    f"(caption={stats.caption_seconds:.1f}s, "
                    f"seg={stats.segmenter_seconds:.1f}s, "
                    f"build={stats.builder_seconds:.1f}s, "
                    f"episodes={stats.n_episodes}, "
                    f"backpressure={stats.segmenter_backpressure_seconds:.1f}s)"
                )
            next_expected += 1
        # segmenter 退出 -> 通知 builder 通过哨兵
        await episode_queue.put(_DONE)

    # --------- episode builder consumer (consumer-2) ---------
    # 串行从队列取 episode，跑 topic+fact gather + 写图 + commit segmenter pending
    async def builder_consumer():
        nonlocal builder_done_count
        while True:
            t_wait = time.time()
            item = await episode_queue.get()
            stats.builder_wait_seconds += (time.time() - t_wait)
            if item is _DONE:
                break
            episode = item
            t_b = time.time()
            try:
                await build_episode_only_fn(episode)
                builder_done_count += 1
            except Exception as e:
                logger.error(f"[v2] build_episode failed: {e}")
                stats.builder_failures += 1
            stats.builder_seconds += (time.time() - t_b)

    prod_task = asyncio.create_task(producer())
    seg_task = asyncio.create_task(segmenter_consumer())
    build_task = asyncio.create_task(builder_consumer())
    await asyncio.gather(prod_task, seg_task, build_task)

    # ---- 收尾：flush segmenter（可能产生最后一个 episode）+ flush builder ----
    t_flush = time.time()
    try:
        last_ep = await flush_segmenter_fn()
        if last_ep is not None:
            stats.n_episodes += 1
            try:
                await build_episode_only_fn(last_ep)
                builder_done_count += 1
            except Exception as e:
                logger.error(f"[v2] flush build_episode failed: {e}")
                stats.builder_failures += 1
        await flush_builder_fn()
    except Exception as e:
        logger.error(f"[v2] flush failed: {e}")
    stats.flush_seconds = time.time() - t_flush

    try:
        await loop.run_in_executor(None, save_fn)
    except Exception as e:
        logger.error(f"[v2] save_fn failed: {e}")

    stats.total_seconds = time.time() - t_total_start
    logger.info(
        f"[v2] DONE: total={stats.total_seconds:.1f}s, episodes={stats.n_episodes}, "
        f"caption={stats.caption_seconds:.1f}s, seg={stats.segmenter_seconds:.1f}s, "
        f"build={stats.builder_seconds:.1f}s, "
        f"speedup_est={stats._overlap_speedup_est():.2f}x"
    )
    return stats
