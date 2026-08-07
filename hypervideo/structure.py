"""
三层视频超图结构定义（从 HyperMem structure.py 适配）

- L1: VideoFactNode / FactHyperedge — 从 episode 中提取的原子事实
- L2: VideoEpisodeNode / EpisodeHyperedge — 语义连贯的视频活动片段
- L3: VideoTopicNode — 跨时间段的主题聚合
"""

import json
import logging
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pydantic import BaseModel, Field
from enum import Enum

from .types import (
    VideoEpisode, VideoFact, VideoTopic, FrameCaption,
    parse_frame_time_to_seconds,
    AccumulativeEvent, AccumulativeEventLog,
)

logger = logging.getLogger(__name__)


# ==================== 角色枚举 ====================

class FactRole(str, Enum):
    """Fact 在 episode 中的角色"""
    CORE = "core"           # 核心事实
    CONTEXT = "context"     # 上下文事实
    DETAIL = "detail"       # 细节事实
    TEMPORAL = "temporal"   # 时间性事实
    CAUSAL = "causal"       # 因果性事实


class EpisodeRole(str, Enum):
    """Episode 在 topic 中的角色"""
    INITIATING = "initiating"       # 发起事件
    DEVELOPING = "developing"       # 发展事件
    CLIMAX = "climax"               # 高潮事件
    CONCLUDING = "concluding"       # 结束事件
    RECURRING = "recurring"         # 重复模式
    BACKGROUND = "background"       # 背景事件
    KEY_MOMENT = "key_moment"       # 关键时刻
    TRANSITION = "transition"       # 过渡事件


# ==================== L1 层：Fact ====================

class VideoFactNode(BaseModel):
    """L1 层 Fact 节点"""
    id: str = Field(..., description="Fact 唯一标识")
    content: str = Field(..., description="事实内容")
    episode_ids: List[str] = Field(default_factory=list, description="来源 episode ID 列表")
    topic_id: str = Field(default="", description="来源 topic ID")

    confidence: float = Field(default=0.8, description="置信度 (0.0-1.0)")
    temporal: Optional[str] = Field(default=None, description="时间信息，格式: DAY1-HH:MM:SS")
    spatial: Optional[str] = Field(default=None, description="位置信息")
    keywords: List[str] = Field(default_factory=list, description="关键词")
    query_patterns: List[str] = Field(default_factory=list, description="可回答的查询模式")

    # 超图结构字段
    hyperedge: Dict[str, str] = Field(
        default_factory=dict,
        description="超边 ID → 角色映射 (hyperedge_id -> role)"
    )

    # ---- HoloAssist 扩展字段（QA/EgoLife 为 None）----
    action_verb: Optional[str] = Field(default=None)
    target_noun: Optional[str] = Field(default=None)
    modifier: Optional[str] = Field(default=None)
    correctness: Optional[str] = Field(default=None)
    error_description: Optional[str] = Field(default=None)
    severity: Optional[str] = Field(default=None)

    # ---- Forward / Proactive 扩展字段（其他模式为空 list）----
    relevant_question_ids: List[str] = Field(
        default_factory=list,
        description="该 fact 为哪些用户问题（qid）提供证据；仅 forward 模式填充",
    )

    # ---- Entity ID 模块字段 (--enable_entity_id 时由 LLM 填充) ----
    entity_canonical_name: Optional[str] = Field(default=None)
    entity_state: Optional[str] = Field(default=None)
    entity_instance_signal: Optional[str] = Field(default=None)
    entity_lifecycle_marker: Optional[str] = Field(default=None)

    # 向后兼容：允许旧版 hypergraph.json 里存在 service_category 等字段但忽略
    model_config = {"extra": "ignore"}

    @classmethod
    def from_video_fact(cls, fact: VideoFact, hyperedge: Optional[Dict[str, str]] = None) -> "VideoFactNode":
        return cls(
            id=fact.fact_id,
            content=fact.content,
            episode_ids=fact.episode_ids,
            topic_id=fact.topic_id,
            confidence=fact.confidence,
            temporal=fact.temporal,
            spatial=fact.spatial,
            keywords=fact.keywords,
            query_patterns=fact.query_patterns,
            hyperedge=hyperedge or {},
            action_verb=fact.action_verb,
            target_noun=fact.target_noun,
            modifier=fact.modifier,
            correctness=fact.correctness,
            error_description=fact.error_description,
            severity=fact.severity,
            relevant_question_ids=list(getattr(fact, "relevant_question_ids", []) or []),
            entity_canonical_name=getattr(fact, "entity_canonical_name", None),
            entity_state=getattr(fact, "entity_state", None),
            entity_instance_signal=getattr(fact, "entity_instance_signal", None),
            entity_lifecycle_marker=getattr(fact, "entity_lifecycle_marker", None),
        )

    def to_video_fact(self) -> VideoFact:
        return VideoFact(
            fact_id=self.id,
            content=self.content,
            episode_ids=self.episode_ids,
            topic_id=self.topic_id,
            confidence=self.confidence,
            temporal=self.temporal,
            spatial=self.spatial,
            keywords=self.keywords,
            query_patterns=self.query_patterns,
            action_verb=self.action_verb,
            target_noun=self.target_noun,
            modifier=self.modifier,
            correctness=self.correctness,
            error_description=self.error_description,
            severity=self.severity,
            relevant_question_ids=list(self.relevant_question_ids),
            entity_canonical_name=self.entity_canonical_name,
            entity_state=self.entity_state,
            entity_instance_signal=self.entity_instance_signal,
            entity_lifecycle_marker=self.entity_lifecycle_marker,
        )

    def to_text(self) -> str:
        parts = [self.content]
        if self.temporal:
            parts.append(f"Time: {self.temporal}")
        if self.spatial:
            parts.append(f"Location: {self.spatial}")
        return f"{parts[0]} ({'; '.join(parts[1:])})" if len(parts) > 1 else self.content


class FactHyperedge(BaseModel):
    """L1 层 Fact 超边，连接同一 episode 下的多个 fact 节点"""
    id: str = Field(..., description="超边唯一标识")
    relation: Dict[str, str] = Field(default_factory=dict, description="Fact ID → 角色映射")
    weights: Optional[Dict[str, float]] = Field(default=None, description="各 fact 的重要性权重")
    episode_node_id: str = Field(default="", description="对应的 episode 节点 ID（双向链接）")
    extraction_confidence: float = Field(default=0.8, description="提取置信度")


# ==================== L2 层：Episode ====================

class VideoEpisodeNode(BaseModel):
    """L2 层 Episode 节点"""
    id: str = Field(..., description="Episode 唯一标识")
    time_span: str = Field(default="", description="时间范围，如 1-11:09:26-11:15:00")
    start_seconds: float = Field(default=0.0, description="开始绝对秒数")
    end_seconds: float = Field(default=0.0, description="结束绝对秒数")
    day: int = Field(default=0, description="天数")
    frame_captions: List[Dict[str, Any]] = Field(default_factory=list, description="帧级 caption 列表（序列化形式）")
    summary: Optional[str] = Field(default=None, description="Episode 摘要")
    subject: Optional[str] = Field(default=None, description="Episode 主题")
    keywords: Optional[List[str]] = Field(default=None, description="关键词")
    episode_description: Optional[str] = Field(default=None, description="详细描述")

    # 超图结构字段
    hyperedge: Dict[str, str] = Field(
        default_factory=dict,
        description="超边 ID → 角色映射 (hyperedge_id -> role)"
    )
    fact_hyperedge_id: str = Field(default="", description="对应的 fact 超边 ID（双向链接）")
    window_hyperedge_id: str = Field(default="", description="对应的 visual window 超边 ID (双向链接), 关联该 episode 的所有 5s VisualClipNode")

    @classmethod
    def from_video_episode(cls, episode: VideoEpisode, fact_hyperedge_id: str = "",
                           hyperedge: Optional[Dict[str, str]] = None) -> "VideoEpisodeNode":
        return cls(
            id=episode.episode_id,
            time_span=episode.time_span,
            start_seconds=episode.start_seconds,
            end_seconds=episode.end_seconds,
            day=episode.day,
            frame_captions=[fc.to_dict() for fc in episode.frame_captions],
            summary=episode.summary,
            subject=episode.subject,
            keywords=episode.keywords,
            episode_description=episode.episode_description,
            hyperedge=hyperedge or {},
            fact_hyperedge_id=fact_hyperedge_id,
        )

    def to_video_episode(self) -> VideoEpisode:
        fcs = [FrameCaption.from_dict(fc) for fc in self.frame_captions]
        return VideoEpisode(
            episode_id=self.id,
            time_span=self.time_span,
            start_seconds=self.start_seconds,
            end_seconds=self.end_seconds,
            day=self.day,
            frame_captions=fcs,
            summary=self.summary or "",
            subject=self.subject or "",
            keywords=self.keywords or [],
            episode_description=self.episode_description or "",
        )


class EpisodeHyperedge(BaseModel):
    """L2 层 Episode 超边，连接同一 topic 下的多个 episode 节点"""
    id: str = Field(..., description="超边唯一标识")
    relation: Dict[str, str] = Field(default_factory=dict, description="Episode ID → 角色映射")
    weights: Optional[Dict[str, float]] = Field(default=None, description="各 episode 的重要性权重")
    topic_node_id: str = Field(default="", description="对应的 topic 节点 ID（双向链接）")
    coherence_score: float = Field(default=0.8, description="主题连贯性评分 (0.0-1.0)")


# ==================== L3 层：Topic ====================

class VideoTopicNode(BaseModel):
    """L3 层 Topic 节点"""
    id: str = Field(..., description="Topic 唯一标识")
    title: str = Field(..., description="主题标题")
    summary: str = Field(default="", description="主题摘要")
    episode_ids: List[str] = Field(default_factory=list, description="关联的 episode ID 列表")
    timestamp: float = Field(default=0.0, description="最后更新时间（绝对秒数）")
    keywords: Optional[List[str]] = Field(default=None, description="关键词")

    # 超图结构字段
    episode_hyperedge_id: str = Field(default="", description="对应的 episode 超边 ID（双向链接）")

    @classmethod
    def from_video_topic(cls, topic: VideoTopic, episode_hyperedge_id: str = "") -> "VideoTopicNode":
        return cls(
            id=topic.topic_id,
            title=topic.title,
            summary=topic.summary,
            episode_ids=topic.episode_ids,
            timestamp=topic.timestamp,
            keywords=topic.keywords,
            episode_hyperedge_id=episode_hyperedge_id,
        )

    def to_video_topic(self) -> VideoTopic:
        return VideoTopic(
            topic_id=self.id,
            title=self.title,
            summary=self.summary,
            episode_ids=self.episode_ids,
            timestamp=self.timestamp,
            keywords=self.keywords or [],
        )


# ==================== L4 层 (新): VisualClip ====================
# VisualClipNode 对应一个 frame_caption (5s 窗口, 1 帧).
# 每个 episode 通过 episode_window_hyperedge 关联其所有 VisualClips.

class VisualClipNode(BaseModel):
    """L4 视觉片段节点: 一个 5s 窗口的视觉 embedding + 复用 frame_caption."""
    id: str = Field(..., description="visual clip 唯一标识 (uuid)")
    day: int = Field(..., description="所属 day (1..7)")
    start_seconds: float = Field(..., description="绝对秒 (含 day offset 同 episode)")
    end_seconds: float = Field(..., description="同上")
    frame_time_span: str = Field(default="", description="原始 frame_caption 的 time_span (e.g. DAY1-11:09:42-11:09:47)")
    caption_text: str = Field(default="", description="对应的 frame_caption 文本 (复用, 不重生成)")
    parent_episode_id: str = Field(default="", description="所属 episode")
    visual_embedding_dim: int = Field(default=0, description="向量维度 (实际向量存储在 npz, 不在 pydantic)")
    # embedding 单独存 hypergraph_visual.npz, key = id (避免 JSON 文件过大)


class EpisodeWindowHyperedge(BaseModel):
    """连接一个 episode 与它所有 5s 窗口 VisualClips 的超边.

    与 fact_hyperedge 平行: 每个 episode 一条 fact_hyperedge + 一条 window_hyperedge.
    """
    id: str = Field(..., description="超边唯一标识")
    episode_id: str = Field(..., description="所属 episode")
    relation: Dict[str, str] = Field(default_factory=dict,
        description="visual_clip_id -> role (e.g. 'window_0', 'window_1', ...)")
    weights: Optional[Dict[str, float]] = Field(default=None,
        description="可选: 每个 window 的权重, 默认 uniform 1.0")


# ==================== 超图容器 ====================

class VideoHypergraph(BaseModel):
    """视频四层超图容器

    L1: Fact 层 — fact 节点和超边
    L2: Episode 层 — episode 节点和超边
    L3: Topic 层 — topic 节点
    L4: VisualClip 层 — visual clip 节点 (5s 窗口) + episode_window 超边
    """
    facts: Dict[str, VideoFactNode] = Field(default_factory=dict)
    fact_hyperedges: Dict[str, FactHyperedge] = Field(default_factory=dict)
    episodes: Dict[str, VideoEpisodeNode] = Field(default_factory=dict)
    episode_hyperedges: Dict[str, EpisodeHyperedge] = Field(default_factory=dict)
    topics: Dict[str, VideoTopicNode] = Field(default_factory=dict)
    visual_clips: Dict[str, VisualClipNode] = Field(default_factory=dict)
    episode_window_hyperedges: Dict[str, EpisodeWindowHyperedge] = Field(default_factory=dict)

    # EgoLife 积累事件日志（drink / sit_start/stop / phone_use_start/stop / session_gap）
    # QA / HoloAssist 场景下保持空（但字段永远存在,避免 JSON 解析分支）。
    accumulative_events: List[Dict[str, Any]] = Field(default_factory=list)

    # ---- 积累事件 API ----

    def append_accumulative_event(self, ev: AccumulativeEvent) -> None:
        self.accumulative_events.append(ev.to_dict())

    def get_accumulative_event_log(self) -> AccumulativeEventLog:
        """返回封装好的 AccumulativeEventLog —— proactive monitor 使用这个接口。"""
        return AccumulativeEventLog(
            events=[AccumulativeEvent.from_dict(d) for d in self.accumulative_events]
        )

    # ---- 添加操作 ----

    def add_fact_node(self, fact: VideoFact, hyperedge: Optional[Dict[str, str]] = None):
        node = VideoFactNode.from_video_fact(fact, hyperedge)
        self.facts[node.id] = node

    def add_fact_hyperedge(self, hyperedge_id: str, relation: Dict[str, str],
                           weights: Optional[Dict[str, float]], episode_node_id: str,
                           extraction_confidence: float = 0.8):
        he = FactHyperedge(
            id=hyperedge_id,
            relation=relation,
            weights=weights,
            episode_node_id=episode_node_id,
            extraction_confidence=extraction_confidence,
        )
        self.fact_hyperedges[hyperedge_id] = he
        # 更新 fact 节点的邻接表
        for fact_id, role in relation.items():
            if fact_id in self.facts:
                self.facts[fact_id].hyperedge[hyperedge_id] = role

    def add_episode_node(self, episode: VideoEpisode, fact_hyperedge_id: str = "",
                         hyperedge: Optional[Dict[str, str]] = None):
        node = VideoEpisodeNode.from_video_episode(episode, fact_hyperedge_id, hyperedge)
        self.episodes[node.id] = node

    def add_episode_hyperedge(self, hyperedge_id: str, relation: Dict[str, str],
                              weights: Optional[Dict[str, float]], topic_node_id: str,
                              coherence_score: float = 0.8):
        he = EpisodeHyperedge(
            id=hyperedge_id,
            relation=relation,
            weights=weights,
            topic_node_id=topic_node_id,
            coherence_score=coherence_score,
        )
        self.episode_hyperedges[hyperedge_id] = he
        # 更新 episode 节点的邻接表
        for ep_id, role in relation.items():
            if ep_id in self.episodes:
                self.episodes[ep_id].hyperedge[hyperedge_id] = role

    def add_topic_node(self, topic: VideoTopic, episode_hyperedge_id: str = ""):
        node = VideoTopicNode.from_video_topic(topic, episode_hyperedge_id)
        self.topics[node.id] = node

    # ---- 更新操作 ----

    def update_topic_node(self, topic: VideoTopic):
        """更新已有 topic 节点（保留超边链接）"""
        if topic.topic_id in self.topics:
            existing = self.topics[topic.topic_id]
            existing.title = topic.title
            existing.summary = topic.summary
            existing.episode_ids = topic.episode_ids
            existing.timestamp = topic.timestamp
            existing.keywords = topic.keywords
        else:
            self.add_topic_node(topic)

    def update_episode_fact_hyperedge_link(self, episode_id: str, fact_hyperedge_id: str):
        """设置 episode ↔ fact_hyperedge 的双向链接"""
        if episode_id in self.episodes:
            self.episodes[episode_id].fact_hyperedge_id = fact_hyperedge_id
        if fact_hyperedge_id in self.fact_hyperedges:
            self.fact_hyperedges[fact_hyperedge_id].episode_node_id = episode_id

    def update_topic_episode_hyperedge_link(self, topic_id: str, episode_hyperedge_id: str):
        """设置 topic ↔ episode_hyperedge 的双向链接"""
        if topic_id in self.topics:
            self.topics[topic_id].episode_hyperedge_id = episode_hyperedge_id
        if episode_hyperedge_id in self.episode_hyperedges:
            self.episode_hyperedges[episode_hyperedge_id].topic_node_id = topic_id

    # ==================== L4 VisualClip 操作 ====================

    def add_visual_clip_node(
        self,
        clip_id: str,
        day: int,
        start_seconds: float,
        end_seconds: float,
        frame_time_span: str,
        caption_text: str,
        parent_episode_id: str,
        embedding_dim: int,
    ):
        """添加一个 VisualClipNode (不存 embedding, embedding 单独 npz 文件)."""
        self.visual_clips[clip_id] = VisualClipNode(
            id=clip_id,
            day=day,
            start_seconds=start_seconds,
            end_seconds=end_seconds,
            frame_time_span=frame_time_span,
            caption_text=caption_text,
            parent_episode_id=parent_episode_id,
            visual_embedding_dim=embedding_dim,
        )

    def add_episode_window_hyperedge(
        self,
        hyperedge_id: str,
        episode_id: str,
        visual_clip_ids: List[str],
        weights: Optional[Dict[str, float]] = None,
    ):
        """添加一条 episode_window 超边, 关联 episode 与它的所有 VisualClips."""
        relation = {cid: f"window_{i}" for i, cid in enumerate(visual_clip_ids)}
        he = EpisodeWindowHyperedge(
            id=hyperedge_id,
            episode_id=episode_id,
            relation=relation,
            weights=weights,
        )
        self.episode_window_hyperedges[hyperedge_id] = he
        # 双向: episode 端记录 window_hyperedge_id
        if episode_id in self.episodes:
            self.episodes[episode_id].window_hyperedge_id = hyperedge_id

    def merge_facts(self, canonical_id: str, duplicate_ids: List[str]) -> bool:
        """把 duplicate_ids 合并到 canonical_id。

        - canonical 吸收所有 duplicate 的 episode_ids / keywords / query_patterns
        - 所有 fact 超边里的 duplicate fact_id 引用改为 canonical_id
        - duplicate 节点从 self.facts 删除

        Returns:
            bool: 是否至少合并了一条。若 canonical 不存在则返回 False。
        """
        if canonical_id not in self.facts:
            return False

        canonical = self.facts[canonical_id]
        merged_any = False

        for dup_id in duplicate_ids:
            if dup_id == canonical_id or dup_id not in self.facts:
                continue
            dup = self.facts[dup_id]
            # 合并 episode_ids / keywords / query_patterns（去重保序）
            for eid in dup.episode_ids:
                if eid not in canonical.episode_ids:
                    canonical.episode_ids.append(eid)
            if dup.keywords:
                for kw in dup.keywords:
                    if kw not in (canonical.keywords or []):
                        if canonical.keywords is None:
                            canonical.keywords = []
                        canonical.keywords.append(kw)
            if dup.query_patterns:
                for qp in dup.query_patterns:
                    if qp not in (canonical.query_patterns or []):
                        if canonical.query_patterns is None:
                            canonical.query_patterns = []
                        canonical.query_patterns.append(qp)
            # 取高 confidence
            if dup.confidence > canonical.confidence:
                canonical.confidence = dup.confidence

            # 重写每条 fact_hyperedge 里 dup_id → canonical_id
            for he_id, he in list(self.fact_hyperedges.items()):
                if dup_id in he.relation:
                    role = he.relation.pop(dup_id)
                    # 若 canonical 已在同一超边里，保留更高权重 + 取 role 简单覆盖
                    if canonical_id not in he.relation:
                        he.relation[canonical_id] = role
                    if he.weights and dup_id in he.weights:
                        w = he.weights.pop(dup_id)
                        he.weights[canonical_id] = max(he.weights.get(canonical_id, 0.0), w)
                    # 同步 canonical 节点邻接表
                    canonical.hyperedge[he_id] = he.relation[canonical_id]

            # 删除 duplicate fact 节点
            del self.facts[dup_id]
            merged_any = True

        return merged_any

    # ---- 查询操作 ----

    def get_episode(self, episode_id: str) -> Optional[VideoEpisodeNode]:
        return self.episodes.get(episode_id)

    def get_fact(self, fact_id: str) -> Optional[VideoFactNode]:
        return self.facts.get(fact_id)

    def get_topic(self, topic_id: str) -> Optional[VideoTopicNode]:
        return self.topics.get(topic_id)

    def get_all_topics(self) -> List[VideoTopic]:
        """获取所有 topic（转为 VideoTopic 数据类）"""
        return [node.to_video_topic() for node in self.topics.values()]

    def get_episodes_in_time_range(self, start_sec: float, end_sec: float) -> List[VideoEpisodeNode]:
        """获取时间范围内的所有 episode"""
        return [
            ep for ep in self.episodes.values()
            if ep.start_seconds >= start_sec and ep.end_seconds <= end_sec
        ]

    def get_episodes_before(self, timestamp_sec: float) -> List[VideoEpisodeNode]:
        """获取某时间点之前的所有 episode"""
        return [ep for ep in self.episodes.values() if ep.end_seconds <= timestamp_sec]

    def get_episode_containing(self, frame_time_span: str) -> Optional[VideoEpisodeNode]:
        """找到包含某帧时间的 episode"""
        frame_start = parse_frame_time_to_seconds(frame_time_span, "start")
        frame_end = parse_frame_time_to_seconds(frame_time_span, "end")
        for ep in self.episodes.values():
            if ep.start_seconds <= frame_start and ep.end_seconds >= frame_end:
                return ep
        return None

    def get_topic_for_episode(self, episode_id: str) -> Optional[VideoTopicNode]:
        """向上遍历：episode → topic"""
        ep = self.episodes.get(episode_id)
        if not ep:
            return None
        for he_id in ep.hyperedge:
            he = self.episode_hyperedges.get(he_id)
            if he and he.topic_node_id:
                return self.topics.get(he.topic_node_id)
        return None

    def get_facts_for_episode(self, episode_id: str) -> List[VideoFactNode]:
        """向下遍历：episode → facts"""
        ep = self.episodes.get(episode_id)
        if not ep or not ep.fact_hyperedge_id:
            return []
        fhe = self.fact_hyperedges.get(ep.fact_hyperedge_id)
        if not fhe:
            return []
        return [self.facts[fid] for fid in fhe.relation if fid in self.facts]

    def get_episode_hyperedge_for_topic(self, topic_id: str) -> Optional[EpisodeHyperedge]:
        """获取 topic 对应的 episode 超边"""
        topic = self.topics.get(topic_id)
        if not topic or not topic.episode_hyperedge_id:
            return None
        return self.episode_hyperedges.get(topic.episode_hyperedge_id)

    def get_fact_hyperedge_for_episode(self, episode_id: str) -> Optional[FactHyperedge]:
        """获取 episode 对应的 fact 超边"""
        ep = self.episodes.get(episode_id)
        if not ep or not ep.fact_hyperedge_id:
            return None
        return self.fact_hyperedges.get(ep.fact_hyperedge_id)

    def get_recent_facts_before(self, timestamp_sec: float,
                                limit: int = 5) -> List[VideoFactNode]:
        """获取某时间点之前的近期 facts（按时间倒序取 limit 条）。"""
        candidates = []
        for f in self.facts.values():
            if f.temporal:
                f_sec = parse_frame_time_to_seconds(f.temporal, "start")
                if f_sec <= timestamp_sec:
                    candidates.append((f_sec, f))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in candidates[:limit]]

    # ---- 统计 ----

    def get_stats(self) -> Dict[str, int]:
        return {
            "facts": len(self.facts),
            "fact_hyperedges": len(self.fact_hyperedges),
            "episodes": len(self.episodes),
            "episode_hyperedges": len(self.episode_hyperedges),
            "topics": len(self.topics),
            "visual_clips": len(self.visual_clips),
            "episode_window_hyperedges": len(self.episode_window_hyperedges),
        }

    # ---- 序列化 ----

    def to_dict(self) -> Dict[str, Any]:
        return {
            "facts": {k: v.model_dump(mode="json") for k, v in self.facts.items()},
            "fact_hyperedges": {k: v.model_dump(mode="json") for k, v in self.fact_hyperedges.items()},
            "episodes": {k: v.model_dump(mode="json") for k, v in self.episodes.items()},
            "episode_hyperedges": {k: v.model_dump(mode="json") for k, v in self.episode_hyperedges.items()},
            "topics": {k: v.model_dump(mode="json") for k, v in self.topics.items()},
            "visual_clips": {k: v.model_dump(mode="json") for k, v in self.visual_clips.items()},
            "episode_window_hyperedges": {k: v.model_dump(mode="json") for k, v in self.episode_window_hyperedges.items()},
            # EgoLife 积累事件(drink / sit / phone_use / session_gap), 其他数据集为空列表
            "accumulative_events": list(self.accumulative_events),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoHypergraph":
        return cls(
            facts={k: VideoFactNode(**v) for k, v in data.get("facts", {}).items()},
            fact_hyperedges={k: FactHyperedge(**v) for k, v in data.get("fact_hyperedges", {}).items()},
            episodes={k: VideoEpisodeNode(**v) for k, v in data.get("episodes", {}).items()},
            episode_hyperedges={k: EpisodeHyperedge(**v) for k, v in data.get("episode_hyperedges", {}).items()},
            topics={k: VideoTopicNode(**v) for k, v in data.get("topics", {}).items()},
            visual_clips={k: VisualClipNode(**v) for k, v in data.get("visual_clips", {}).items()},
            episode_window_hyperedges={k: EpisodeWindowHyperedge(**v) for k, v in data.get("episode_window_hyperedges", {}).items()},
            accumulative_events=list(data.get("accumulative_events", [])),
        )

    def save(self, filepath: str):
        """保存超图到 JSON 文件"""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        logger.info(f"Hypergraph saved to {filepath}, stats: {self.get_stats()}")

    @classmethod
    def load(cls, filepath: str) -> "VideoHypergraph":
        """从 JSON 文件加载超图"""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        hg = cls.from_dict(data)
        logger.info(f"Hypergraph loaded from {filepath}, stats: {hg.get_stats()}")
        return hg

    # ---- 双向链接验证 ----

    def validate_bidirectional_links(self) -> Dict[str, List[str]]:
        """验证超图中所有双向链接的一致性"""
        errors: Dict[str, List[str]] = {}

        def _add_error(category: str, msg: str):
            errors.setdefault(category, []).append(msg)

        # L1: FactNode ↔ FactHyperedge
        for fid, fact in self.facts.items():
            for he_id, role in fact.hyperedge.items():
                if he_id not in self.fact_hyperedges:
                    _add_error("fact_to_hyperedge", f"Fact '{fid}' 引用了不存在的超边 '{he_id}'")
                elif fid not in self.fact_hyperedges[he_id].relation:
                    _add_error("fact_to_hyperedge", f"Fact '{fid}' 引用超边 '{he_id}'，但超边未反向引用")

        for he_id, he in self.fact_hyperedges.items():
            for fid in he.relation:
                if fid not in self.facts:
                    _add_error("hyperedge_to_fact", f"Fact 超边 '{he_id}' 引用了不存在的 fact '{fid}'")

        # L1↔L2: FactHyperedge ↔ EpisodeNode
        for he_id, he in self.fact_hyperedges.items():
            if he.episode_node_id and he.episode_node_id not in self.episodes:
                _add_error("fact_he_to_episode", f"Fact 超边 '{he_id}' 引用了不存在的 episode '{he.episode_node_id}'")

        for ep_id, ep in self.episodes.items():
            if ep.fact_hyperedge_id and ep.fact_hyperedge_id not in self.fact_hyperedges:
                _add_error("episode_to_fact_he", f"Episode '{ep_id}' 引用了不存在的 fact 超边 '{ep.fact_hyperedge_id}'")

        # L2: EpisodeNode ↔ EpisodeHyperedge
        for ep_id, ep in self.episodes.items():
            for he_id in ep.hyperedge:
                if he_id not in self.episode_hyperedges:
                    _add_error("episode_to_hyperedge", f"Episode '{ep_id}' 引用了不存在的超边 '{he_id}'")

        for he_id, he in self.episode_hyperedges.items():
            for ep_id in he.relation:
                if ep_id not in self.episodes:
                    _add_error("hyperedge_to_episode", f"Episode 超边 '{he_id}' 引用了不存在的 episode '{ep_id}'")

        # L2↔L3: EpisodeHyperedge ↔ TopicNode
        for he_id, he in self.episode_hyperedges.items():
            if he.topic_node_id and he.topic_node_id not in self.topics:
                _add_error("ep_he_to_topic", f"Episode 超边 '{he_id}' 引用了不存在的 topic '{he.topic_node_id}'")

        for tid, topic in self.topics.items():
            if topic.episode_hyperedge_id and topic.episode_hyperedge_id not in self.episode_hyperedges:
                _add_error("topic_to_ep_he", f"Topic '{tid}' 引用了不存在的 episode 超边 '{topic.episode_hyperedge_id}'")

        return {k: v for k, v in errors.items() if v}


# ==================== 超图嵌入容器 ====================

class HypergraphEmbedding(BaseModel):
    """三层超图嵌入容器"""
    model_config = {"arbitrary_types_allowed": True}

    facts: Dict[str, Any] = Field(default_factory=dict)            # fact_id -> np.ndarray
    fact_hyperedges: Dict[str, Any] = Field(default_factory=dict)  # he_id -> np.ndarray
    episodes: Dict[str, Any] = Field(default_factory=dict)
    episode_hyperedges: Dict[str, Any] = Field(default_factory=dict)
    topics: Dict[str, Any] = Field(default_factory=dict)

    def add_embedding(self, layer: str, node_id: str, embedding: np.ndarray):
        target = {
            "fact": self.facts,
            "fact_hyperedge": self.fact_hyperedges,
            "episode": self.episodes,
            "episode_hyperedge": self.episode_hyperedges,
            "topic": self.topics,
        }.get(layer)
        if target is None:
            raise ValueError(f"无效的层: {layer}")
        target[node_id] = embedding

    def get_embedding(self, layer: str, node_id: str) -> Optional[np.ndarray]:
        target = {
            "fact": self.facts,
            "fact_hyperedge": self.fact_hyperedges,
            "episode": self.episodes,
            "episode_hyperedge": self.episode_hyperedges,
            "topic": self.topics,
        }.get(layer)
        if target is None:
            return None
        return target.get(node_id)

    def get_stats(self) -> Dict[str, int]:
        return {
            "facts": len(self.facts),
            "fact_hyperedges": len(self.fact_hyperedges),
            "episodes": len(self.episodes),
            "episode_hyperedges": len(self.episode_hyperedges),
            "topics": len(self.topics),
        }

    def save(self, filepath: str):
        """保存嵌入到 npz 文件"""
        arrays = {}
        for layer_name, layer_dict in [
            ("fact", self.facts), ("fact_he", self.fact_hyperedges),
            ("episode", self.episodes), ("ep_he", self.episode_hyperedges),
            ("topic", self.topics),
        ]:
            for node_id, emb in layer_dict.items():
                key = f"{layer_name}__{node_id}"
                arrays[key] = np.asarray(emb)
        np.savez_compressed(filepath, **arrays)
        logger.info(f"Embeddings saved to {filepath}, stats: {self.get_stats()}")

    @classmethod
    def load(cls, filepath: str) -> "HypergraphEmbedding":
        """从 npz 文件加载嵌入"""
        emb = cls()
        data = np.load(filepath, allow_pickle=False)
        layer_map = {
            "fact": emb.facts,
            "fact_he": emb.fact_hyperedges,
            "episode": emb.episodes,
            "ep_he": emb.episode_hyperedges,
            "topic": emb.topics,
        }
        for key in data.files:
            parts = key.split("__", 1)
            if len(parts) == 2:
                layer_name, node_id = parts
                target = layer_map.get(layer_name)
                if target is not None:
                    target[node_id] = data[key]
        logger.info(f"Embeddings loaded from {filepath}, stats: {emb.get_stats()}")
        return emb
