"""Dataset-level v3 pipeline: 跨 sub_video 并发 caption + 按时间序消费 segmenter
+ episode_queue 并行 builder。

设计场景: EgoLife week (A1_JAKE 7 天 x 数百个 30s clip)。单 clip 内只有 1-2 个
caption window, 单 video 内的 caption_concurrency 起不到作用。改为 clip 级并发:
N 个 clip 的视频采样 + VLM caption 同时跑, 但 segmenter 按 clip 时间序消费, 跨
clip segmenter 状态共享 (clip_start_seconds 已让时间是 wall-clock 绝对值,
gap>=60s 或 day_num 变化自动触发硬边界切 episode)。

并发模型沿用 v3 同构: asyncio.Semaphore 限并发 + run_in_executor(None, ...) 把
sync 的 VLM HTTP 请求扔到默认线程池。Python 默认线程池大小 min(32, cpu+4),
asyncio 主循环单线程, 资源开销远低于纯线程池方案。

三段流水:
    caption Producer (并发, semaphore=caption_concurrency)
        ↓ (clip_idx-ordered heap)
    segmenter Consumer (单 task 串行, FIFO 按 clip 顺序)
        ↓ (episode_queue, maxsize=8)
    builder Consumer (单 task 串行, FIFO 按 episode 产生顺序)

不动 v3 segmenter / pipeline 原代码, 仅新增本文件。
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class DatasetPipelineStats:
    total_seconds: float = 0.0
    n_clips: int = 0
    n_windows: int = 0  # 累计跨所有 clip 的 window 数
    n_episodes: int = 0
    caption_seconds: float = 0.0  # 并发求和
    segmenter_seconds: float = 0.0
    builder_seconds: float = 0.0
    flush_seconds: float = 0.0
    segmenter_wait_seconds: float = 0.0
    builder_wait_seconds: float = 0.0
    max_pending_queue_observed: int = 0
    skipped_clips: int = 0
    builder_failures: int = 0
    per_clip_caption_seconds: List[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["per_clip_caption_seconds"] = (
            f"<{len(self.per_clip_caption_seconds)} entries>"
        )
        return d


_DONE = object()


# CaptionClipFn: 接 (clip_idx, clip_meta_dict) -> List[window_payload]
#   一个 clip 可能产生多个 window (e.g. 30s clip 含 1 个 30s window). 函数内部
#   完成视频采样 + 调 VLM 给每个 window 一次, 返回该 clip 所有 window 的 payload
#   按时间顺序排列。返回 None / 空列表 = 这个 clip 跳过。
CaptionClipFn = Callable[[int, dict], Optional[List[dict]]]

# SegmentOneFn: 接 (window_payload) -> Optional[Episode], 跟 v3 一致。
# clip 边界由 segmenter 内部的 hard_boundary 检测 (gap_threshold / day_changed)
# 自动切, 外层只需按时间顺序逐 window 喂给 segmenter 即可。
SegmentOneFn = Callable[[dict], Awaitable[Any]]

# BuildEpisodeFn / FlushSegmenterFn / FlushBuilderFn / SaveFn: 跟 v3 一致。


async def build_dataset_async_v3(
    *,
    clip_metas: List[dict],  # clip 元信息列表, caption_clip_fn 拿来取视频路径等
    caption_clip_fn: CaptionClipFn,
    segment_one_fn: SegmentOneFn,
    build_episode_only_fn: Callable[[Any], Awaitable[None]],
    flush_segmenter_fn: Callable[[], Awaitable[Any]],
    flush_builder_fn: Callable[[], Awaitable[None]],
    save_fn: Callable[[], None],
    visual_index_fn: Optional[Callable[[dict], None]] = None,
    caption_concurrency: int = 4,
    episode_queue_size: int = 8,
    progress_log_every: int = 10,
    save_every_n_episodes: int = 20,
    checkpoint_fn: Optional[Callable[[int], None]] = None,
    skip_clip_idx_lt: int = 0,
) -> DatasetPipelineStats:
    """clip-level 三段流水。

    Resume 支持:
      - skip_clip_idx_lt: 跳过 clip_idx < 该值的片段 (resume 时让 caption 不重跑)
      - checkpoint_fn(last_completed_clip_idx): 每当 segmenter 消费完一个 clip 后回调
        (在 save_fn 之后, 这样 checkpoint 一定 ≤ 已持久化的进度)

    Parameters
    ----------
    clip_metas:
        每个元素是个 dict, 给 caption_clip_fn 用 (例如 {"sub_id", "video_path",
        "day_num", "clip_start_seconds"}). 顺序必须是希望 segmenter 消费的时间序。
    caption_clip_fn(clip_idx, meta) -> List[payload] | None:
        sync 函数 (会在 thread executor 跑), 返回该 clip 所有 window 的 payload,
        按时间顺序; None 或空 = 跳过这个 clip.
    segment_one_fn(payload) -> Optional[Episode]:
        async, segmenter 处理单个 window. payload 应包含 caption_dict, time_span,
        day_num 等 segmenter 需要的字段。
    build_episode_only_fn(episode):
        async, builder 处理单个 episode (topic+fact+写图+commit pending).
    flush_segmenter_fn / flush_builder_fn / save_fn:
        最终收尾。
    visual_index_fn(payload):
        sync, 可选; segmenter 处理完 window 后跑 visual indexing.
    caption_concurrency:
        clip 级并发上限。EgoLife week 推荐 4-8。
    """
    stats = DatasetPipelineStats(n_clips=len(clip_metas))
    t_total = time.time()
    loop = asyncio.get_event_loop()

    # caption 结果按 clip_idx 排序进入 heap, segmenter 按 clip_idx 顺序取
    pending_heap: List[Tuple[int, Optional[List[dict]]]] = []
    pending_lock = asyncio.Lock()
    caption_ready = asyncio.Event()
    captions_done = asyncio.Event()

    episode_queue: asyncio.Queue = asyncio.Queue(maxsize=episode_queue_size)

    # -------- caption producer (clip-level 并发) --------
    async def _caption_one_clip(idx: int, meta: dict, sem: asyncio.Semaphore) -> None:
        async with sem:
            t0 = time.time()
            try:
                payloads = await loop.run_in_executor(
                    None, caption_clip_fn, idx, meta,
                )
            except Exception as e:
                logger.error(f"[dataset-v3] caption clip {idx} failed: {e}")
                payloads = None
            dt = time.time() - t0
        stats.caption_seconds += dt
        stats.per_clip_caption_seconds.append(dt)
        if not payloads:
            stats.skipped_clips += 1
        async with pending_lock:
            heapq.heappush(pending_heap, (idx, payloads))
            caption_ready.set()

    async def producer():
        sem = asyncio.Semaphore(max(1, caption_concurrency))
        tasks = []
        for i, m in enumerate(clip_metas):
            if i < skip_clip_idx_lt:
                # resume 时跳过: caption 不重跑, 直接给 heap 推入空 sentinel
                # 让 segmenter 直接前进到 next_expected
                async def _skip_push(idx=i):
                    async with pending_lock:
                        heapq.heappush(pending_heap, (idx, None))
                        caption_ready.set()
                tasks.append(asyncio.create_task(_skip_push()))
                continue
            tasks.append(asyncio.create_task(_caption_one_clip(i, m, sem)))
        await asyncio.gather(*tasks, return_exceptions=True)
        captions_done.set()
        caption_ready.set()  # 唤醒可能在等的 segmenter

    # -------- segmenter consumer (按 clip_idx 严格顺序, 跨 clip 单 task 串行) --------
    async def segmenter_consumer():
        next_expected = 0
        while next_expected < len(clip_metas):
            # 等 heap-top 是 next_expected
            t_wait = time.time()
            while True:
                async with pending_lock:
                    if pending_heap and pending_heap[0][0] == next_expected:
                        c_idx, payloads = heapq.heappop(pending_heap)
                        break
                    if captions_done.is_set():
                        # 所有 caption 都跑完了, 但 heap-top 不是期望值: 该 clip
                        # 失败了 (payloads=None), 跳过
                        if not pending_heap or pending_heap[0][0] > next_expected:
                            c_idx, payloads = next_expected, None
                            break
                caption_ready.clear()
                try:
                    await asyncio.wait_for(caption_ready.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
            stats.segmenter_wait_seconds += (time.time() - t_wait)

            if not payloads:
                # 这个 clip 没产出 (None 或空) - 可能是 caption 失败、跳过 (resume)
                # 或单纯没产 episode。给 builder 推 marker 让它知道进度推进了。
                await episode_queue.put((c_idx, None))
                next_expected += 1
                continue

            # 逐 window 喂给 segmenter (单个 clip 内部可能 1-N 个 window)
            for payload in payloads:
                stats.n_windows += 1
                t_seg = time.time()
                episode = None
                try:
                    episode = await segment_one_fn(payload)
                except Exception as e:
                    logger.error(
                        f"[dataset-v3] segment clip={c_idx} payload time_span="
                        f"{payload.get('time_span')!r} failed: {e}"
                    )
                    stats.builder_failures += 1
                stats.segmenter_seconds += (time.time() - t_seg)

                # visual index (可选, 便宜)
                if visual_index_fn is not None:
                    try:
                        await loop.run_in_executor(None, visual_index_fn, payload)
                    except Exception as e:
                        logger.warning(f"[dataset-v3] visual_index failed: {e}")

                if episode is not None:
                    # 给 episode 打上来源 clip_idx tag, 给 builder 的 checkpoint 用
                    await episode_queue.put((c_idx, episode))
                    stats.n_episodes += 1
                    qsize = episode_queue.qsize()
                    if qsize > stats.max_pending_queue_observed:
                        stats.max_pending_queue_observed = qsize

            # 这个 clip 的所有 payload 都已 enqueue (或没产 episode), 推个
            # marker (c_idx, None) 给 builder, 让它知道这个 clip 已被 segmenter
            # 处理完。builder 看到 marker 不会 build, 只推进 last_seg_done。
            await episode_queue.put((c_idx, None))

            if (c_idx + 1) % progress_log_every == 0:
                logger.info(
                    f"[dataset-v3] seg-progress clip {c_idx+1}/{len(clip_metas)} "
                    f"(caption={stats.caption_seconds:.1f}s, "
                    f"seg={stats.segmenter_seconds:.1f}s, "
                    f"build={stats.builder_seconds:.1f}s, "
                    f"windows={stats.n_windows}, "
                    f"episodes={stats.n_episodes}, "
                    f"q_max={stats.max_pending_queue_observed})"
                )
            next_expected += 1
        await episode_queue.put(_DONE)

    # last_segmenter_completed_clip_idx: segmenter 已完整消费完的最大 clip_idx (含).
    # builder consumer save 时读这个值, 同步写 checkpoint => 保证 checkpoint <=
    # 已持久化进度 (即 resume 时跳过这些 clip 安全).
    # 用 list 包一下让 segmenter / builder closure 共享 (Python closure 单值
    # 不能赋值, 用 list[0] workaround).
    last_seg_done = [-1]
    # 2026-07-19 修 "图没接上" bug: build_episode 因 API 429/超时失败时, 原逻辑
    # 只计数继续, checkpoint 仍推进过该 clip -> 该 clip 的 episode/fact 永久丢失,
    # resume 时被跳过。改为记录第一个 build 失败的 clip_idx, checkpoint 绝不越过它,
    # 保证失败 clip 及之后的会在续跑时重建。
    first_failed_clip = [None]  # None=无失败; 否则=最早失败的 clip_idx

    # -------- builder consumer (串行) --------
    # 周期 save: 每 save_every_n_episodes 个 episode 完成后, 在线程池里跑一次
    # save_fn (hypergraph + bm25 + builder_state). 这样长视频中途中断也能 resume,
    # 不会一直跑完才有持久化。save 后写 checkpoint, 让外层知道安全的 resume 位置。
    async def builder_consumer():
        episodes_since_save = 0
        while True:
            t_wait = time.time()
            item = await episode_queue.get()
            stats.builder_wait_seconds += (time.time() - t_wait)
            if item is _DONE:
                break
            # 现在 item 是 (clip_idx, episode_or_None)
            clip_idx, episode = item
            # 推进 last_seg_done (segmenter 处理完到这里了)
            if clip_idx > last_seg_done[0]:
                last_seg_done[0] = clip_idx
            if episode is None:
                # marker: 这个 clip 没产生 episode 或本批已结束, 只推进进度
                continue

            t_b = time.time()
            try:
                await build_episode_only_fn(episode)
            except Exception as e:
                logger.error(f"[dataset-v3] build_episode failed: {e}")
                stats.builder_failures += 1
                # 记录最早失败的 clip_idx: checkpoint 不能越过它 (否则该 clip
                # 的 episode/fact 丢失且 resume 跳过)。让下次续跑从这里重建。
                if first_failed_clip[0] is None or clip_idx < first_failed_clip[0]:
                    first_failed_clip[0] = clip_idx
                    logger.warning(
                        f"[dataset-v3] clip {clip_idx} build 失败, checkpoint "
                        f"将封顶在 {clip_idx - 1}, 续跑会重建 clip>={clip_idx}")
            stats.builder_seconds += (time.time() - t_b)

            episodes_since_save += 1
            if save_every_n_episodes > 0 and episodes_since_save >= save_every_n_episodes:
                t_save = time.time()
                checkpoint_clip = last_seg_done[0]
                # 若有 build 失败的 clip, checkpoint 封顶在其前一个, 保证失败及之后的
                # clip 在续跑时重建 (修 "图没接上" bug)。
                if first_failed_clip[0] is not None:
                    checkpoint_clip = min(checkpoint_clip, first_failed_clip[0] - 1)
                try:
                    # save_fn 是 sync I/O (写 json + pkl + npz), 扔线程池别阻塞 loop
                    await loop.run_in_executor(None, save_fn)
                    # save 成功之后才能写 checkpoint, 顺序很重要
                    if checkpoint_fn is not None and checkpoint_clip >= 0:
                        try:
                            await loop.run_in_executor(
                                None, checkpoint_fn, checkpoint_clip,
                            )
                        except Exception as e:
                            logger.warning(f"[dataset-v3] checkpoint write failed: {e}")
                    logger.info(
                        f"[dataset-v3] periodic save 完成 "
                        f"(episodes_so_far={stats.n_episodes}, "
                        f"checkpoint_clip={checkpoint_clip}, "
                        f"耗时 {time.time()-t_save:.1f}s)"
                    )
                except Exception as e:
                    logger.warning(f"[dataset-v3] periodic save failed (harmless): {e}")
                episodes_since_save = 0

    prod_task = asyncio.create_task(producer())
    seg_task = asyncio.create_task(segmenter_consumer())
    build_task = asyncio.create_task(builder_consumer())
    await asyncio.gather(prod_task, seg_task, build_task)

    # -------- 最终 flush (整个 dataset 跑完后) --------
    t_flush = time.time()
    try:
        last_ep = await flush_segmenter_fn()
        if last_ep is not None:
            stats.n_episodes += 1
            try:
                await build_episode_only_fn(last_ep)
            except Exception as e:
                logger.error(f"[dataset-v3] final flush build_episode failed: {e}")
                stats.builder_failures += 1
        await flush_builder_fn()
    except Exception as e:
        logger.error(f"[dataset-v3] final flush failed: {e}")
    stats.flush_seconds = time.time() - t_flush

    try:
        await loop.run_in_executor(None, save_fn)
        # 全部跑完, 写最终 checkpoint (n-1 = 最后一个 clip)
        if checkpoint_fn is not None and clip_metas:
            try:
                await loop.run_in_executor(
                    None, checkpoint_fn, len(clip_metas) - 1,
                )
            except Exception as e:
                logger.warning(f"[dataset-v3] final checkpoint write failed: {e}")
    except Exception as e:
        logger.error(f"[dataset-v3] save_fn failed: {e}")

    stats.total_seconds = time.time() - t_total
    logger.info(
        f"[dataset-v3] DONE: total={stats.total_seconds:.1f}s, "
        f"clips={len(clip_metas)} ({stats.skipped_clips} skipped), "
        f"windows={stats.n_windows}, episodes={stats.n_episodes}, "
        f"caption_sum={stats.caption_seconds:.1f}s (concurrent), "
        f"seg={stats.segmenter_seconds:.1f}s, build={stats.builder_seconds:.1f}s, "
        f"q_max={stats.max_pending_queue_observed}"
    )
    return stats
