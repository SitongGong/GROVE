"""Plan B (v3) 真三段流水线，不靠 backpressure 限制 episode_queue 容量。

vs v2 的唯一区别：episode_queue 容量调高（默认 8），segmenter 关闭新 episode
后 put 进队列不阻塞，因为底层 segmenter 已升级为 MultiPendingSegmenter，
支持多 pending episode FIFO commit。

builder 仍然串行处理 episode（保证 topic 列表快照一致 + segmenter pending
按 FIFO commit 一致性）。

收益：v2 的 segmenter 在 episode 密集出现时 backpressure 卡 builder，
v3 让 segmenter 一直推进直到视频结束，把所有 episode 的 build 时间藏到
segmenter+caption 的累计推进时间里。

正确性约束：
  - builder consumer 仍然单 task 串行从 queue 取
  - segmenter 是 MultiPendingSegmenter 实例（由调用方在调本函数前 rebind 好）
  - builder commit 用 episode_id 精确 pop，FIFO 顺序由 queue + 单 consumer 保证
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
class AsyncPipelineV3Stats:
    total_seconds: float = 0.0
    n_windows: int = 0
    n_episodes: int = 0
    caption_seconds: float = 0.0
    segmenter_seconds: float = 0.0
    builder_seconds: float = 0.0
    visual_index_seconds: float = 0.0
    flush_seconds: float = 0.0
    segmenter_wait_seconds: float = 0.0
    builder_wait_seconds: float = 0.0
    segmenter_backpressure_seconds: float = 0.0  # v3 下应该接近 0
    max_pending_queue_observed: int = 0  # v3 新增：observed max queue depth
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


_DONE = object()


async def build_video_async_v3(
    *,
    n_windows: int,
    caption_window_fn: Callable[[int], Optional[dict]],
    segment_only_fn: Callable[[int, dict], Awaitable[Any]],
    build_episode_only_fn: Callable[[Any], Awaitable[None]],
    visual_index_fn: Callable[[int, dict], None],
    flush_segmenter_fn: Callable[[], Awaitable[Any]],
    flush_builder_fn: Callable[[], Awaitable[None]],
    save_fn: Callable[[], None],
    progress_log_every: int = 10,
    caption_concurrency: int = 1,
    episode_queue_size: int = 8,
    final_flush: bool = True,
) -> AsyncPipelineV3Stats:
    """v3：真三段流水。

    final_flush: True 时本次调用结束前 flush segmenter 剩余 buffer (产出最后一个
        episode); False 时保留 segmenter 状态, 由外层负责 flush. EgoLife week 模式
        跨 clip 共享 segmenter 状态时, 中间每个 clip 应传 False, 最终一次性 flush.
    """
    stats = AsyncPipelineV3Stats(n_windows=n_windows)
    t_total_start = time.time()
    loop = asyncio.get_event_loop()

    pending_heap: List[tuple] = []
    pending_lock = asyncio.Lock()
    caption_ready = asyncio.Event()
    captions_done = asyncio.Event()

    episode_queue: asyncio.Queue = asyncio.Queue(maxsize=episode_queue_size)

    # ---------- caption producer ----------
    async def _caption_one(w_idx: int, sem: asyncio.Semaphore) -> None:
        async with sem:
            t0 = time.time()
            try:
                payload = await loop.run_in_executor(None, caption_window_fn, w_idx)
            except Exception as e:
                logger.error(f"[v3] caption window {w_idx+1}/{n_windows} failed: {e}")
                payload = None
            dt = time.time() - t0
        stats.caption_seconds += dt
        stats.captions_per_window.append({"w_idx": w_idx, "caption_sec": dt})
        if payload is None:
            stats.skipped_windows += 1
        async with pending_lock:
            heapq.heappush(pending_heap, (w_idx, payload))
            caption_ready.set()

    async def producer():        # 这里采用并发的方式同时处理多个window的caption
        sem = asyncio.Semaphore(max(1, caption_concurrency))
        tasks = [asyncio.create_task(_caption_one(w, sem)) for w in range(n_windows)]
        await asyncio.gather(*tasks, return_exceptions=True)
        captions_done.set()
        caption_ready.set()

    # ---------- segmenter consumer ----------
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

            t_seg = time.time()
            episode = None
            try:
                episode = await segment_only_fn(w_idx, payload)
            except Exception as e:
                logger.error(f"[v3] segment window {w_idx+1}/{n_windows} failed: {e}")
                stats.builder_failures += 1
            stats.segmenter_seconds += (time.time() - t_seg)

            t_vis = time.time()
            try:
                await loop.run_in_executor(None, visual_index_fn, w_idx, payload)
            except Exception as e:
                logger.warning(f"[v3] visual_index window {w_idx+1}/{n_windows} failed: {e}")
                stats.visual_index_failures += 1
            stats.visual_index_seconds += (time.time() - t_vis)

            if episode is not None:
                t_bp = time.time()
                await episode_queue.put(episode)
                stats.segmenter_backpressure_seconds += (time.time() - t_bp)
                stats.n_episodes += 1
                qsize = episode_queue.qsize()
                if qsize > stats.max_pending_queue_observed:
                    stats.max_pending_queue_observed = qsize

            if (w_idx + 1) % progress_log_every == 0:
                logger.info(
                    f"[v3] seg-progress {w_idx+1}/{n_windows} "
                    f"(caption={stats.caption_seconds:.1f}s, "
                    f"seg={stats.segmenter_seconds:.1f}s, "
                    f"build={stats.builder_seconds:.1f}s, "
                    f"episodes={stats.n_episodes}, "
                    f"q_now={episode_queue.qsize()}, "
                    f"q_max={stats.max_pending_queue_observed}, "
                    f"backpressure={stats.segmenter_backpressure_seconds:.1f}s)"
                )
            next_expected += 1
        await episode_queue.put(_DONE)

    # ---------- builder consumer（仍串行）----------
    async def builder_consumer():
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
            except Exception as e:
                logger.error(f"[v3] build_episode failed: {e}")
                stats.builder_failures += 1
            stats.builder_seconds += (time.time() - t_b)

    prod_task = asyncio.create_task(producer())
    seg_task = asyncio.create_task(segmenter_consumer())
    build_task = asyncio.create_task(builder_consumer())
    await asyncio.gather(prod_task, seg_task, build_task)

    # ---- flush ----
    # final_flush=False 时 (week 跨 clip 共享 segmenter): 不调 flush_segmenter,
    # 保留 buffer 中 pending 帧给下一个 clip 继续累积; 也不 save (外层统一保存)
    t_flush = time.time()
    if final_flush:
        try:
            last_ep = await flush_segmenter_fn()
            if last_ep is not None:
                stats.n_episodes += 1
                try:
                    await build_episode_only_fn(last_ep)
                except Exception as e:
                    logger.error(f"[v3] flush build_episode failed: {e}")
                    stats.builder_failures += 1
            await flush_builder_fn()
        except Exception as e:
            logger.error(f"[v3] flush failed: {e}")
    stats.flush_seconds = time.time() - t_flush

    if final_flush:
        try:
            await loop.run_in_executor(None, save_fn)
        except Exception as e:
            logger.error(f"[v3] save_fn failed: {e}")

    stats.total_seconds = time.time() - t_total_start
    logger.info(
        f"[v3] DONE: total={stats.total_seconds:.1f}s, episodes={stats.n_episodes}, "
        f"q_max_observed={stats.max_pending_queue_observed}, "
        f"caption={stats.caption_seconds:.1f}s, seg={stats.segmenter_seconds:.1f}s, "
        f"build={stats.builder_seconds:.1f}s, "
        f"backpressure={stats.segmenter_backpressure_seconds:.1f}s, "
        f"speedup_est={stats._overlap_speedup_est():.2f}x"
    )
    return stats


def upgrade_builder_segmenter_to_v3(hypergraph_builder):
    """把现有 builder 的 segmenter rebind 成 MultiPendingSegmenter，保留所有现状态。

    在调 build_video_async_v3 之前调一次。不动 hyper_video_graph.py。
    """
    from hypervideo.extractors.episode_segmenter import VideoEpisodeSegmenter
    from .segmenter_v3 import MultiPendingSegmenter

    old = hypergraph_builder._segmenter
    if isinstance(old, MultiPendingSegmenter):
        return  # 已经升级过
    if not isinstance(old, VideoEpisodeSegmenter):
        logger.warning(
            f"[v3] segmenter 类型未知 ({type(old).__name__})，跳过 v3 升级"
        )
        return

    # rebind 到子类实例：__class__ 直接换，所有实例字段保留
    old.__class__ = MultiPendingSegmenter
    # 补一个 pending_queue 字段（子类 __init__ 里加的，但我们绕过了 __init__）
    from collections import OrderedDict
    if not hasattr(old, "_pending_queue"):
        old._pending_queue = OrderedDict()
        # 如果当前 segmenter 已经有 pending，迁移过去
        if old._pending_episode_id:
            old._pending_queue[old._pending_episode_id] = (
                int(old._pending_episode_frame_count),
                int(old._pending_episode_chunk_count),
            )
    logger.info(
        f"[v3] segmenter rebind: {type(old).__name__} "
        f"(pending_queue={len(old._pending_queue)})"
    )
