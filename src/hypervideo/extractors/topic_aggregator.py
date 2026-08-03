"""
主题聚合器

接收完成的 VideoEpisode，判断是否归入已有 topic 或创建新 topic。
灵感来源：HyperMem TopicExtractor
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from ..types import VideoEpisode, VideoTopic
from ..prompts.topic_prompts import (
    TOPIC_MATCH_PROMPT,
    TOPIC_MATCH_GAME_PROMPT,
    TOPIC_MATCH_LIFE_PROMPT,
    TOPIC_CREATE_PROMPT,
    TOPIC_UPDATE_PROMPT,
    TOPIC_CREATE_FIRST_PERSON_PROMPT,
    TOPIC_UPDATE_FIRST_PERSON_PROMPT,
    TOPIC_CREATE_OVOBENCH_PROMPT,
    TOPIC_CREATE_ESTP_PROMPT,
    TOPIC_CREATE_THIRDPERSON_PROMPT,
    EPISODE_ROLE_WEIGHT_PROMPT,
)
from .llm_utils import call_llm_with_retry, parse_json_loose

logger = logging.getLogger(__name__)


@dataclass
class TopicResult:
    """主题聚合结果"""
    topic: VideoTopic
    is_new: bool                                # 是否新创建的 topic
    episode_roles: Dict[str, str] = field(default_factory=dict)   # episode_id -> role
    episode_weights: Dict[str, float] = field(default_factory=dict)  # episode_id -> weight
    coherence_score: float = 0.8


class VideoTopicAggregator:
    """主题聚合器：将语义相关的 episode 归为同一 topic。

    四阶段流水线：
    1. 用 LLM 判断 episode 是否匹配已有 topic
    2. 匹配 → 更新 topic；不匹配 → 创建新 topic
    3. 为 topic 下的 episode 分配角色和权重
    """

    def __init__(
        self,
        llm_func: Callable[..., Awaitable[str]],
        embedding_func: Optional[Callable] = None,
        similarity_threshold: float = 0.6,
        max_episodes_per_topic: int = 30,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        topic_match_batch_size: int = 10,
        topic_resynthesis_recent_full_count: int = 5,
        episode_resolver: Optional[Callable[[str], Optional[VideoEpisode]]] = None,
        summary_min_sentences: int = 4,
        summary_max_sentences: int = 6,
        dataset_mode: str = "qa",   # qa | egolife | estpbench | egoschema | holoassist
    ):
        self._llm_func = llm_func
        self._embedding_func = embedding_func
        self._similarity_threshold = similarity_threshold
        self._max_episodes_per_topic = max_episodes_per_topic
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._topic_match_batch_size = topic_match_batch_size
        self._resynthesis_recent_full_count = topic_resynthesis_recent_full_count
        self._episode_resolver = episode_resolver
        self._summary_min_sents = summary_min_sentences
        self._summary_max_sents = summary_max_sentences
        self._dataset_mode = dataset_mode

    @property
    def _is_first_person(self) -> bool:
        return self._dataset_mode in ("egolife", "estpbench", "egoschema", "holoassist")

    def set_episode_resolver(
        self, resolver: Callable[[str], Optional[VideoEpisode]]
    ) -> None:
        """由 hypergraph_builder 注入，根据 episode_id 取回完整 VideoEpisode。"""
        self._episode_resolver = resolver

    async def process_episode(
        self,
        episode: VideoEpisode,
        existing_topics: List[VideoTopic],
    ) -> TopicResult:
        """处理一个完成的 episode，返回聚合结果。

        Args:
            episode: 新完成的 episode
            existing_topics: 当前所有已有的 topic

        Returns:
            TopicResult 包含 topic、是否新建、以及角色权重
        """
        if not existing_topics:
            # 没有已有 topic → 直接创建新的
            return await self._create_new_topic(episode)

        # Stage 1: 判断是否匹配已有 topic
        matched_topic_id = await self._match_topics(episode, existing_topics)

        if matched_topic_id:
            # Stage 2a: 匹配 → 更新 topic
            matched_topic = next(t for t in existing_topics if t.topic_id == matched_topic_id)
            return await self._update_existing_topic(matched_topic, episode)
        else:
            # Stage 2b: 不匹配 → 创建新 topic
            return await self._create_new_topic(episode)

    async def _match_topics(
        self,
        episode: VideoEpisode,
        topics: List[VideoTopic],
    ) -> Optional[str]:
        """LLM 判断 episode 是否属于某个已有 topic。

        topic 数量超过 ``topic_match_batch_size`` 时切块并行匹配，任一批命中即返回。
        """
        if not topics:
            return None

        batch_size = max(1, self._topic_match_batch_size)
        if len(topics) <= batch_size:
            return await self._match_topics_batch(episode, topics)

        batches = [topics[i:i + batch_size] for i in range(0, len(topics), batch_size)]
        results = await asyncio.gather(
            *(self._match_topics_batch(episode, b) for b in batches),
            return_exceptions=True,
        )
        for r in results:
            if isinstance(r, Exception):
                logger.warning(f"Topic 分批匹配某批异常: {r}")
                continue
            if r:
                return r
        return None

    async def _match_topics_batch(
        self,
        episode: VideoEpisode,
        topics: List[VideoTopic],
    ) -> Optional[str]:
        """单批 topic 匹配。"""
        topics_text_parts = []
        for t in topics:
            topics_text_parts.append(
                f"- **{t.topic_id}**: {t.title}\n"
                f"  Summary: {t.summary}\n"
                f"  Keywords: {', '.join(t.keywords) if t.keywords else 'N/A'}\n"
                f"  Episodes: {len(t.episode_ids)}"
            )
        existing_topics_text = "\n\n".join(topics_text_parts)

        # thirdperson(day/month游戏): 用游戏专用match prompt(按章节/地点/剧情弧聚合,
        # 解决"都是打BOSS就塞进大topic"导致的巨型topic问题, 2026-07-09)
        if self._dataset_mode == "thirdperson":
            match_template = TOPIC_MATCH_GAME_PROMPT
        elif self._dataset_mode in ("egolife", "egoschema"):
            # 2026-07-10: week 生活流用活动线聚合(修TOP1吞51%的巨型topic)
            match_template = TOPIC_MATCH_LIFE_PROMPT
        else:
            match_template = TOPIC_MATCH_PROMPT
        prompt = match_template.format(
            episode_subject=episode.subject,
            episode_summary=episode.summary,
            episode_keywords=", ".join(episode.keywords) if episode.keywords else "N/A",
            episode_time_span=episode.time_span,
            existing_topics_text=existing_topics_text,
        )

        def _parse(response: str) -> Optional[str]:
            data = parse_json_loose(response)
            matches = data.get("matches", {})
            if not isinstance(matches, dict):
                raise ValueError("missing 'matches' dict")
            for topic_id, info in matches.items():
                if isinstance(info, dict) and info.get("match", False):
                    return topic_id
            return None  # 合法但无匹配

        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            fallback=None,
            call_name="topic_match",
        )
        return result

    async def _create_new_topic(self, episode: VideoEpisode) -> TopicResult:
        """创建新 topic"""
        episodes_text = (
            f"Episode: {episode.subject}\n"
            f"Time: {episode.time_span}\n"
            f"Summary: {episode.summary}\n"
            f"Keywords: {', '.join(episode.keywords)}"
        )

        # 按 dataset_mode 分派 TOPIC_CREATE prompt
        if self._dataset_mode == "thirdperson":
            prompt_template = TOPIC_CREATE_THIRDPERSON_PROMPT
        elif self._dataset_mode in ("ovobench", "forward"):
            prompt_template = TOPIC_CREATE_OVOBENCH_PROMPT
        elif self._dataset_mode == "estpbench":
            prompt_template = TOPIC_CREATE_ESTP_PROMPT
        elif self._is_first_person:
            prompt_template = TOPIC_CREATE_FIRST_PERSON_PROMPT
        else:
            prompt_template = TOPIC_CREATE_PROMPT
        prompt = prompt_template.format(
            episodes_text=episodes_text,
            summary_min_sentences=self._summary_min_sents,
            summary_max_sentences=self._summary_max_sents,
        )

        def _parse(response: str) -> dict:
            data = parse_json_loose(response)
            title = str(data.get("title", "")).strip()
            if not title:
                raise ValueError("missing 'title'")
            return {
                "title": title,
                "summary": str(data.get("summary", "")),
                "keywords": list(data.get("keywords", [])),
            }

        def _feedback(exc: Exception, prev: str) -> str:
            return (
                f"Your previous response could not be parsed: {exc}. "
                "Return ONLY a JSON object with 'title', 'summary', and 'keywords' fields."
            )

        fallback = {
            "title": episode.subject or "Unknown Topic",
            "summary": episode.summary,
            "keywords": list(episode.keywords),
        }
        topic_data, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            feedback_on_retry=_feedback,
            fallback=fallback,
            call_name="topic_create",
        )
        if topic_data is None:
            topic_data = fallback

        topic = VideoTopic(
            topic_id=str(uuid4()),
            title=topic_data.get("title", episode.subject),
            summary=topic_data.get("summary", episode.summary),
            episode_ids=[episode.episode_id],
            timestamp=episode.end_seconds,
            keywords=topic_data.get("keywords", episode.keywords),
        )

        logger.info(f"创建新 Topic: {topic.title} (id={topic.topic_id})")

        return TopicResult(
            topic=topic,
            is_new=True,
            episode_roles={episode.episode_id: "initiating"},
            episode_weights={episode.episode_id: 1.0},
            coherence_score=1.0,
        )

    async def _update_existing_topic(
        self,
        topic: VideoTopic,
        episode: VideoEpisode,
    ) -> TopicResult:
        """更新已有 topic。

        如果注入了 ``episode_resolver``，使用 LLM 重合成 title/summary/keywords
        （把 topic 下所有 episode 的信息都喂进去）；否则退回到只用新 episode
        的轻量 prompt（保持旧行为）。

        两者失败后的 fallback：**保留旧 title/summary/keywords，不做字符串拼接**。
        """
        all_topic_episodes = self._resolve_topic_episodes(topic)

        if all_topic_episodes and self._episode_resolver is not None:
            update_data = await self._resynthesize_topic(topic, episode, all_topic_episodes)
        else:
            update_data = await self._light_update_topic(topic, episode)

        # 更新 topic
        new_title = update_data.get("title") or topic.title
        new_summary = update_data.get("summary") or topic.summary
        new_keywords_raw = update_data.get("keywords")
        if new_keywords_raw:
            new_keywords = list(dict.fromkeys(list(topic.keywords or []) + list(new_keywords_raw)))
        else:
            new_keywords = list(topic.keywords or [])

        updated_topic = VideoTopic(
            topic_id=topic.topic_id,
            title=new_title,
            summary=new_summary,
            episode_ids=topic.episode_ids + [episode.episode_id],
            timestamp=max(topic.timestamp, episode.end_seconds),
            keywords=new_keywords,
        )

        logger.info(
            f"更新 Topic: {updated_topic.title} (现有 {len(updated_topic.episode_ids)} 个 episode)"
        )

        # 分配角色和权重（默认值；hypergraph_builder 可能按节奏重算）
        role_result = await self._assign_episode_roles(updated_topic)

        return TopicResult(
            topic=updated_topic,
            is_new=False,
            episode_roles=role_result.get("roles", {episode.episode_id: "developing"}),
            episode_weights=role_result.get("weights", {episode.episode_id: 0.5}),
            coherence_score=role_result.get("coherence_score", 0.8),
        )

    def _resolve_topic_episodes(
        self, topic: VideoTopic
    ) -> Optional[List[VideoEpisode]]:
        """通过 resolver 把 topic.episode_ids 还原为 VideoEpisode 列表。

        任一 resolver 返回 None 则返回 None（退到轻量 update 路径）。
        """
        if self._episode_resolver is None:
            return None
        resolved = []
        for eid in topic.episode_ids:
            ep = self._episode_resolver(eid)
            if ep is None:
                return None
            resolved.append(ep)
        return resolved

    async def _resynthesize_topic(
        self,
        topic: VideoTopic,
        new_episode: VideoEpisode,
        all_existing_episodes: List[VideoEpisode],
    ) -> dict:
        """用 LLM 基于完整 episode 历史重合成 title/summary/keywords。

        Token 控制：最近 ``recent_full_count`` 个 episode 给完整 summary，
        更旧的压成一行 bullet。
        """
        recent_n = max(1, self._resynthesis_recent_full_count)
        old_episodes = all_existing_episodes[:-recent_n] if len(all_existing_episodes) > recent_n else []
        recent_episodes = all_existing_episodes[-recent_n:] if len(all_existing_episodes) > recent_n else all_existing_episodes

        old_bullets = "\n".join(
            f"- [{ep.time_span}] {ep.subject}" for ep in old_episodes
        ) or "(none)"

        recent_blocks = "\n\n".join(
            f"[{ep.time_span}] {ep.subject}\n"
            f"  Summary: {ep.summary}\n"
            f"  Keywords: {', '.join(ep.keywords or [])}"
            for ep in recent_episodes
        )

        new_block = (
            f"[{new_episode.time_span}] {new_episode.subject}\n"
            f"  Summary: {new_episode.summary}\n"
            f"  Keywords: {', '.join(new_episode.keywords or [])}"
        )

        prompt_template = (
            TOPIC_UPDATE_FIRST_PERSON_PROMPT if self._is_first_person else TOPIC_UPDATE_PROMPT
        )
        prompt = prompt_template.format(
            topic_title=topic.title,
            topic_summary=topic.summary,
            topic_keywords=", ".join(topic.keywords) if topic.keywords else "N/A",
            episode_count=len(all_existing_episodes),
            episode_subject=new_episode.subject,
            episode_summary=(
                "## Older Episodes (condensed)\n" + old_bullets +
                "\n\n## Recent Episodes (full)\n" + recent_blocks +
                "\n\n## NEW Episode (just added)\n" + new_block
            ),
            episode_time_span=new_episode.time_span,
            summary_min_sentences=self._summary_min_sents,
            summary_max_sentences=self._summary_max_sents,
        )

        def _parse(response: str) -> dict:
            data = parse_json_loose(response)
            title = str(data.get("title", "")).strip()
            summary = str(data.get("summary", "")).strip()
            if not title or not summary:
                raise ValueError("missing title/summary")
            return {
                "title": title,
                "summary": summary,
                "keywords": list(data.get("keywords", [])),
            }

        def _feedback(exc: Exception, prev: str) -> str:
            return (
                f"Your previous response could not be parsed: {exc}. "
                "Return ONLY a JSON object with non-empty 'title', 'summary', and 'keywords'."
            )

        # fallback: 保留原 title/summary/keywords，不做字符串拼接
        fallback = {
            "title": topic.title,
            "summary": topic.summary,
            "keywords": list(topic.keywords or []),
        }
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            feedback_on_retry=_feedback,
            fallback=fallback,
            call_name="topic_resynthesize",
        )
        return result or fallback

    async def _light_update_topic(
        self, topic: VideoTopic, episode: VideoEpisode
    ) -> dict:
        """轻量 update：不注入 resolver 时保留旧签名行为。

        失败 fallback 也不做字符串拼接——保留旧 summary。
        """
        prompt_template = (
            TOPIC_UPDATE_FIRST_PERSON_PROMPT if self._is_first_person else TOPIC_UPDATE_PROMPT
        )
        prompt = prompt_template.format(
            topic_title=topic.title,
            topic_summary=topic.summary,
            topic_keywords=", ".join(topic.keywords) if topic.keywords else "N/A",
            episode_count=len(topic.episode_ids),
            episode_subject=episode.subject,
            episode_summary=episode.summary,
            episode_time_span=episode.time_span,
            summary_min_sentences=self._summary_min_sents,
            summary_max_sentences=self._summary_max_sents,
        )

        def _parse(response: str) -> dict:
            data = parse_json_loose(response)
            title = str(data.get("title", "")).strip()
            if not title:
                raise ValueError("missing 'title'")
            return {
                "title": title,
                "summary": str(data.get("summary", "")),
                "keywords": list(data.get("keywords", [])),
            }

        fallback = {
            "title": topic.title,
            "summary": topic.summary,
            "keywords": list(topic.keywords or []),
        }
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            fallback=fallback,
            call_name="topic_update_light",
        )
        return result or fallback

    async def _assign_episode_roles(self, topic: VideoTopic) -> dict:
        """为 topic 下的所有 episode 分配角色和权重。

        注意：此方法需要 episode 的详细信息，但在 aggregator 层面只有 episode_ids。
        实际调用时 hypergraph_builder 会提供完整的 episode 数据。
        这里返回默认值，实际角色分配在 hypergraph_builder 中完成。
        """
        # 简化处理：为所有 episode 分配默认角色
        roles = {}
        weights = {}
        for i, eid in enumerate(topic.episode_ids):
            if i == 0:
                roles[eid] = "initiating"
                weights[eid] = 0.8
            elif i == len(topic.episode_ids) - 1:
                roles[eid] = "developing"
                weights[eid] = 0.7
            else:
                roles[eid] = "developing"
                weights[eid] = 0.5

        return {"roles": roles, "weights": weights, "coherence_score": 0.8}

    async def assign_episode_roles_with_llm(
        self,
        topic: VideoTopic,
        episodes: List[VideoEpisode],
    ) -> Tuple[Dict[str, str], Dict[str, float], float]:
        """使用 LLM 为 topic 下的 episode 分配角色和权重（完整版本）"""
        episodes_text_parts = []
        for ep in episodes:
            episodes_text_parts.append(
                f"- **{ep.episode_id}**: {ep.subject}\n"
                f"  Time: {ep.time_span}\n"
                f"  Summary: {ep.summary}"
            )
        episodes_text = "\n\n".join(episodes_text_parts)

        prompt = EPISODE_ROLE_WEIGHT_PROMPT.format(
            topic_title=topic.title,
            topic_summary=topic.summary,
            episodes_text=episodes_text,
        )

        def _parse(response: str) -> Tuple[Dict[str, str], Dict[str, float], float]:
            data = parse_json_loose(response)
            assignments = data.get("assignments", {})
            if not isinstance(assignments, dict) or not assignments:
                raise ValueError("missing 'assignments' dict")
            roles: Dict[str, str] = {}
            weights: Dict[str, float] = {}
            for eid, info in assignments.items():
                if isinstance(info, dict):
                    roles[eid] = str(info.get("role", "developing"))
                    weights[eid] = float(info.get("weight", 0.5))
            coherence = float(data.get("coherence_score", 0.8))
            return roles, weights, coherence

        fallback = (
            {ep.episode_id: "developing" for ep in episodes},
            {ep.episode_id: 0.5 for ep in episodes},
            0.8,
        )
        result, _ = await call_llm_with_retry(
            self._llm_func,
            prompt,
            parser=_parse,
            max_retries=self._max_retries,
            backoff_base=self._backoff_base,
            fallback=fallback,
            call_name="episode_role_assign",
        )
        return result if result is not None else fallback
