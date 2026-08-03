"""Plan E 的 builder 适配层。

不修改 hypergraph_builder.py：通过把 builder 实例的"切片调用"封装成两个独立
回调函数，供 pipeline_v2.build_video_async_v2 组合使用。

- segment_only：window caption -> segmenter（不跑 topic/fact）
                  含 add_episode_node（让 episode 节点立刻入图，
                  这样后台 builder 还没完时 segmenter flush 也能找到 episode）。
- build_episode_only：topic+fact gather -> 写图 -> commit segmenter pending。
"""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from hypervideo.extractors.hypergraph_builder import HypergraphBuilder
    from hypervideo.extractors.video_episode import VideoEpisode

logger = logging.getLogger(__name__)


def make_segment_only_fn(builder: "HypergraphBuilder"):
    """返回 async (w_idx, payload) -> episode|None。

    职责：解析 window caption -> 送 segmenter -> 若产生 episode 则
    把 episode 节点入图（不跑 topic/fact）。
    """
    async def _segment_only(w_idx: int, payload: dict) -> Optional["VideoEpisode"]:
        caption_dict = payload["caption_dict"]
        time_span = payload["time_span"]
        day_num = payload["day_num"]

        # 1. 拆帧（复用 builder 私有方法）
        frame_captions = builder._decompose_window(caption_dict, time_span, day_num)
        if not frame_captions:
            logger.warning(f"[v2-seg] 窗口 {time_span} 无 frame captions")
            return None

        description = caption_dict.get("description", caption_dict.get("caption", ""))
        if not description:
            description = " ".join(fc.caption for fc in frame_captions)[:500]

        # 2. 送 segmenter（状态机串行）
        episode = await builder._segmenter.process_caption_chunk(
            new_frames=frame_captions,
            chunk_time_span=time_span,
            chunk_description=description,
        )
        if episode is None:
            return None

        # 3. episode 节点立刻入图（topic/fact 走后台）
        #    与 _process_completed_episode 内 add_episode_node 保持一致。
        builder._hypergraph.add_episode_node(episode)
        return episode

    return _segment_only


def make_build_episode_only_fn(builder: "HypergraphBuilder"):
    """返回 async (episode) -> None。

    职责：在 segmenter 之外的 LLM 部分（topic/fact gather + 写图 + commit）。
    复用 _process_completed_episode 的逻辑，但跳过其中已由 segment_only
    完成的 add_episode_node。
    """
    import asyncio
    from uuid import uuid4
    from hypervideo.extractors.hypergraph_builder import VideoTopic

    async def _build_episode_only(episode: "VideoEpisode") -> None:
        # 复刻 _process_completed_episode 的 2-6 步（跳过 1: add_episode_node 已由 seg 做）

        existing_topics = builder._hypergraph.get_all_topics()
        topic_stub = VideoTopic(
            topic_id=f"__stub_{episode.episode_id}",
            title=episode.subject or "Untitled",
            summary=episode.summary or "",
            episode_ids=[episode.episode_id],
            timestamp=episode.end_seconds,
            keywords=list(episode.keywords or []),
        )

        egolife_accu_on = (
            builder._config.dataset_mode == "egolife"
            and getattr(builder._config, "egolife_accumulative_event_enabled", True)
        )
        context_frames = (
            builder._gather_context_frames(episode)
            if builder._config.dataset_mode == "holoassist"
            else None
        )

        # 2. topic + fact (+ optional accu) 并发跑
        # defer_topic_aggregation: 跳过 topic 聚合 (超长连续 topic 的超线性瓶颈)，
        # 只抽 fact；fact 挂到每个 episode 自己的占位 topic (无 LLM 调用)，
        # topic 留到最后用 rebuild_topics_light 全局重建。
        if getattr(builder._config, "defer_topic_aggregation", False):
            from hypervideo.extractors.topic_aggregator import TopicResult
            fact_result = await builder._fact_extractor.extract_facts(
                topic_stub, [episode], context_frames=context_frames,
            )
            if egolife_accu_on:
                accu_events = await builder._fact_extractor.extract_accumulative_events(
                    episode, day_num=episode.day or 1,
                )
            else:
                accu_events = []
            topic_result = TopicResult(
                topic=topic_stub,
                is_new=True,
                episode_roles={episode.episode_id: "core"},
                episode_weights={episode.episode_id: 1.0},
                coherence_score=1.0,
            )
        elif builder._config.parallel_topic_fact_extraction:
            topic_task = asyncio.create_task(
                builder._topic_aggregator.process_episode(episode, existing_topics)
            )
            fact_task = asyncio.create_task(
                builder._fact_extractor.extract_facts(
                    topic_stub, [episode], context_frames=context_frames,
                )
            )
            tasks = [topic_task, fact_task]
            accu_task = None
            if egolife_accu_on:
                accu_task = asyncio.create_task(
                    builder._fact_extractor.extract_accumulative_events(
                        episode, day_num=episode.day or 1,
                    )
                )
                tasks.append(accu_task)
            results = await asyncio.gather(*tasks)
            topic_result, fact_result = results[0], results[1]
            accu_events = results[2] if accu_task is not None else []
        else:
            topic_result = await builder._topic_aggregator.process_episode(episode, existing_topics)
            fact_result = await builder._fact_extractor.extract_facts(
                topic_stub, [episode], context_frames=context_frames,
            )
            if egolife_accu_on:
                accu_events = await builder._fact_extractor.extract_accumulative_events(
                    episode, day_num=episode.day or 1,
                )
            else:
                accu_events = []

        # 3-4 写图（必须串行，由 pipeline_v2 的 episode_queue_size=1 保证）
        await builder._apply_topic_result(topic_result, episode)
        builder._apply_fact_result(fact_result, episode, topic_result.topic.topic_id)
        for ev in accu_events:
            builder._hypergraph.append_accumulative_event(ev)
        builder._index_dirty = True

        # 5. commit segmenter pending（此时 segmenter 可能已经在处理后续 window，
        #    但因为 pipeline_v2 限制最多 1 个 episode 在 builder 中跑，
        #    segmenter 不会产生 episode2 的 pending state 覆盖掉这次 commit）
        try:
            builder._segmenter.commit_pending_episode(episode.episode_id)
        except Exception as e:
            logger.warning(f"[v2-build] commit_pending_episode failed for {episode.episode_id}: {e}")

        logger.info(
            f"[v2-build] episode='{episode.subject}', "
            f"topic='{topic_result.topic.title}' ({'新建' if topic_result.is_new else '更新'}), "
            f"facts={len(fact_result.facts)}"
        )

        # 6. 后台 fact 去重
        if builder._fact_deduplicator is not None and fact_result.facts:
            recent_facts = builder._recent_facts_in_topic(
                topic_result.topic.topic_id,
                exclude_episode=episode.episode_id,
                limit_episodes=builder._config.fact_dedup_window_episodes,
            )
            builder._fact_deduplicator.schedule(
                topic_id=topic_result.topic.topic_id,
                new_facts=fact_result.facts,
                recent_facts=recent_facts,
            )

    return _build_episode_only


def make_flush_segmenter_fn(builder: "HypergraphBuilder"):
    """flush segmenter，可能产出最后一个 episode（不跑 build，由 pipeline 调
    build_episode_only_fn 处理）。"""
    async def _flush_seg():
        episode = await builder._segmenter.flush()
        if episode is not None:
            builder._hypergraph.add_episode_node(episode)
        return episode

    return _flush_seg


def make_flush_builder_fn(builder: "HypergraphBuilder"):
    """收尾：等后台 fact_deduplicator 跑完。"""
    async def _flush_build():
        if builder._fact_deduplicator is not None:
            await builder._fact_deduplicator.flush()

    return _flush_build
