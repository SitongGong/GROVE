"""
粗到细层次检索器：Topic → Episode → Fact

灵感来源：HyperMem stage4_hypergraph_retrieval.py
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from ..config import HyperVideoConfig
from ..types import parse_frame_time_to_seconds
from ..structure import VideoHypergraph, VideoFactNode, VideoEpisodeNode, VideoTopicNode
from ..index.dual_index import DualIndex

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """层次检索结果"""
    topics: List[Tuple[str, float]] = field(default_factory=list)     # [(topic_id, score)]
    episodes: List[Tuple[str, float]] = field(default_factory=list)   # [(episode_id, score)]
    facts: List[Tuple[str, float]] = field(default_factory=list)      # [(fact_id, score)]

    def has_results(self) -> bool:
        return bool(self.facts or self.episodes or self.topics)

    @property
    def fact_count(self) -> int:
        return len(self.facts)

    @property
    def episode_count(self) -> int:
        return len(self.episodes)


class HierarchicalRetriever:
    """三阶段粗到细检索：Topic → Episode → Fact。

    Stage 1: Topic 检索 — DualIndex (BM25+语义 RRF)
    Stage 2: Episode 检索 — 受 topic 超边约束 + 时间过滤
    Stage 3: Fact 检索 — 受 episode 超边约束

    冷启动回退：超图为空时返回空结果。
    """

    def __init__(
        self,
        hypergraph: VideoHypergraph,
        dual_index: DualIndex,
        config: Optional[HyperVideoConfig] = None,
    ):
        self._hypergraph = hypergraph
        self._dual_index = dual_index
        self._config = config or HyperVideoConfig()

    async def retrieve(
        self,
        query: str,
        current_time_span: Optional[str] = None,
        mode: str = "hierarchical",
        bm25_query: str = None,
    ) -> RetrievalResult:
        """检索入口。

        Args:
            query: 检索查询 (语义/embedding 用此)
            current_time_span: 当前时间戳（用于时间过滤，只检索此时间之前的内容）
            mode:
              - "hierarchical": 默认三阶段 topic→episode→fact (各层 top_k 约束)
              - "fact_only": 跳过 topic/episode，直接全局 fact 检索 (仅时间过滤)
              - "episode_fact": 跳过 topic，先 episode 检索，再约束到 fact
            bm25_query: 可选, fact 检索的 BM25(关键词) 专用 query; None 回退 query
                (向后兼容)。episode/topic 定位仍用完整语义 query。

        Returns:
            RetrievalResult 包含 topics/episodes/facts
        """
        result = RetrievalResult()

        # 冷启动：超图为空
        stats = self._hypergraph.get_stats()
        if stats["topics"] == 0 and stats.get("facts", 0) == 0:
            logger.debug("超图为空，跳过检索")
            return result

        # 解析当前时间
        current_sec = None
        if current_time_span:
            current_sec = parse_frame_time_to_seconds(current_time_span, "end")

        # ===== fact_only 模式：直接全局 fact 检索 =====
        if mode == "fact_only":
            # 时间过滤：保留 fact 关联的所有 episode 都需 cutoff 之前
            candidate_fact_ids = set(self._hypergraph.facts.keys())
            if current_sec is not None:
                candidate_fact_ids = self._filter_facts_by_time(
                    candidate_fact_ids, current_sec
                )
            if candidate_fact_ids:
                result.facts = await self._dual_index.search_within(
                    query, candidate_fact_ids, "fact", self._config.fact_top_k,
                    bm25_query=bm25_query,
                )
            logger.info(
                f"fact_only 检索完成: candidate_facts={len(candidate_fact_ids)}, "
                f"facts={len(result.facts)}"
            )
            return result

        # ===== episode_fact 模式：跳 topic, 先 episode 再 fact =====
        if mode == "episode_fact":
            candidate_episode_ids = set(self._hypergraph.episodes.keys())
            if current_sec is not None:
                candidate_episode_ids = {
                    eid for eid in candidate_episode_ids
                    if self._hypergraph.episodes[eid].end_seconds <= current_sec
                }
            if candidate_episode_ids:
                result.episodes = await self._dual_index.search_within(
                    query, candidate_episode_ids, "episode",
                    self._config.episode_top_k,
                )
            if result.episodes:
                episode_ids = {eid for eid, _ in result.episodes}
                fact_cands = self._expand_episode_to_facts(episode_ids)
                if fact_cands:
                    result.facts = await self._dual_index.search_within(
                        query, fact_cands, "fact", self._config.fact_top_k,
                        bm25_query=bm25_query,
                    )
            logger.info(
                f"episode_fact 检索完成: episodes={len(result.episodes)}, "
                f"facts={len(result.facts)}"
            )
            return result

        # ===== hierarchical 模式 (默认) =====
        topic_results = await self._dual_index.search(
            query, "topic", self._config.topic_top_k
        )
        result.topics = topic_results

        if not topic_results:
            # 如果 topic 检索无结果，直接在所有 episode 和 fact 中搜索
            logger.debug("Topic 检索无结果，回退到全局 episode/fact 检索")
            result.episodes = await self._dual_index.search(
                query, "episode", self._config.episode_top_k
            )
            # 从 episode 扩展到 fact
            if result.episodes:
                fact_candidates = self._expand_episode_to_facts(
                    {eid for eid, _ in result.episodes}
                )
                if fact_candidates:
                    result.facts = await self._dual_index.search_within(
                        query, fact_candidates, "fact", self._config.fact_top_k,
                        bm25_query=bm25_query,
                    )
            return result

        # Stage 2: Episode 检索（受 topic 超边约束）
        topic_ids = {tid for tid, _ in topic_results}
        candidate_episode_ids = self._expand_topics_to_episodes(topic_ids)

        # 时间过滤
        if current_sec is not None:
            candidate_episode_ids = {
                eid for eid in candidate_episode_ids
                if eid in self._hypergraph.episodes
                and self._hypergraph.episodes[eid].end_seconds <= current_sec
            }

        if candidate_episode_ids:
            episode_results = await self._dual_index.search_within(
                query, candidate_episode_ids, "episode", self._config.episode_top_k
            )
        else:
            episode_results = []

        result.episodes = episode_results

        # Stage 3: Fact 检索（受 episode 超边约束）
        if episode_results:
            episode_ids = {eid for eid, _ in episode_results}
            candidate_fact_ids = self._expand_episode_to_facts(episode_ids)

            if candidate_fact_ids:
                fact_results = await self._dual_index.search_within(
                    query, candidate_fact_ids, "fact", self._config.fact_top_k,
                    bm25_query=bm25_query,
                )
            else:
                fact_results = []
        else:
            fact_results = []

        result.facts = fact_results

        logger.info(
            f"层次检索完成: topics={len(result.topics)}, "
            f"episodes={len(result.episodes)}, facts={len(result.facts)}"
        )
        return result

    def _filter_facts_by_time(self, fact_ids: Set[str], cutoff_sec: float) -> Set[str]:
        """fact_only 模式专用: 通过 fact 关联的 episode 做时间过滤。
        如果 fact 没绑定 episode 或所有 episode 都已过 cutoff, 则丢弃。
        """
        kept = set()
        for fid in fact_ids:
            f = self._hypergraph.facts.get(fid)
            if f is None:
                continue
            eids = getattr(f, 'episode_ids', None) or []
            if not eids:
                # 无 episode 绑定的 fact 一律保留 (谨慎，宁多不少)
                kept.add(fid)
                continue
            for eid in eids:
                ep = self._hypergraph.episodes.get(eid)
                if ep and ep.end_seconds <= cutoff_sec:
                    kept.add(fid)
                    break
        return kept

    def _expand_topics_to_episodes(self, topic_ids: Set[str]) -> Set[str]:
        """通过 topic 超边展开到关联的 episode"""
        episode_ids = set()
        for tid in topic_ids:
            he = self._hypergraph.get_episode_hyperedge_for_topic(tid)
            if he:
                episode_ids.update(he.relation.keys())
        return episode_ids

    def _expand_episode_to_facts(self, episode_ids: Set[str]) -> Set[str]:
        """通过 episode 超边展开到关联的 fact"""
        fact_ids = set()
        for eid in episode_ids:
            fhe = self._hypergraph.get_fact_hyperedge_for_episode(eid)
            if fhe:
                fact_ids.update(fhe.relation.keys())
        return fact_ids

    def format_for_llm(
        self,
        result: RetrievalResult,
        max_facts: int = 10,
        max_episodes: int = 3,
    ) -> str:
        """将检索结果格式化为推理模型可用的上下文字符串。

        Args:
            result: 层次检索结果
            max_facts: 最多展示的 fact 数
            max_episodes: 最多展示的 episode 摘要数

        Returns:
            格式化的上下文字符串
        """
        parts = []

        # Facts（最细粒度，最有价值）
        if result.facts:
            parts.append("=== Retrieved Facts ===")
            for i, (fid, score) in enumerate(result.facts[:max_facts]):
                fact_node = self._hypergraph.get_fact(fid)
                if fact_node:
                    temporal_str = f"[{fact_node.temporal}] " if fact_node.temporal else ""
                    parts.append(f"{temporal_str}{fact_node.content}")

        # Episode 摘要（提供上下文）
        if result.episodes:
            parts.append("\n=== Retrieved Episode Summaries ===")
            for i, (eid, score) in enumerate(result.episodes[:max_episodes]):
                ep_node = self._hypergraph.get_episode(eid)
                if ep_node:
                    subject = ep_node.subject or "Unknown"
                    summary = ep_node.summary or ""
                    parts.append(f"[{ep_node.time_span}] {subject}: {summary}")

        return "\n".join(parts) if parts else ""
