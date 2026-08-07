"""
HyperVideo 核心数据类型

- FrameCaption: 单帧级原子 caption（~5秒）
- VideoEpisode: 语义连贯的活动片段
- VideoFact: 从 episode 中提取的原子事实
- VideoTopic: 跨时间段的主题聚合
"""

import re
import logging
from dataclasses import dataclass, field, fields
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


# ==================== 时间工具 ====================

def parse_frame_time_to_seconds(frame_time_span: str, which: str = "start") -> float:
    """从帧时间字符串解析绝对秒数。

    Args:
        frame_time_span: 如 "DAY1-11:09:28-11:09:33" 或 "1-11:09:28-11:09:33"
        which: "start" 或 "end"

    Returns:
        绝对秒数 = day * 86400 + hours * 3600 + minutes * 60 + seconds
    """
    s = frame_time_span.strip()
    # 去掉 "DAY" 前缀（如果有）
    if s.upper().startswith("DAY"):
        s = s[3:]

    parts = s.split("-")
    # 格式: {day}-{HH:MM:SS}-{HH:MM:SS} 或 {day}-{HH:MM:SS}
    if len(parts) < 2:
        return 0.0

    try:
        day = int(parts[0])
    except ValueError:
        day = 0

    if which == "start":
        time_str = parts[1]
    elif which == "end" and len(parts) >= 3:
        time_str = parts[2]
    else:
        time_str = parts[1]

    hms = time_str.split(":")
    if len(hms) < 3:
        return day * 86400.0

    try:
        hours = int(hms[0])
        minutes = int(hms[1])
        seconds = float(hms[2])
    except ValueError:
        return day * 86400.0

    return day * 86400.0 + hours * 3600.0 + minutes * 60.0 + seconds


def seconds_to_time_span(start_seconds: float, end_seconds: float) -> str:
    """将绝对秒数转换为 time_span 字符串。

    Returns:
        如 "1-11:09:26-11:15:00"
    """
    def _sec_to_parts(sec):
        day = int(sec // 86400)
        remainder = sec % 86400
        h = int(remainder // 3600)
        remainder = remainder % 3600
        m = int(remainder // 60)
        s = int(remainder % 60)
        return day, h, m, s

    s_day, s_h, s_m, s_s = _sec_to_parts(start_seconds)
    e_day, e_h, e_m, e_s = _sec_to_parts(end_seconds)

    # 使用 start 的 day
    return f"{s_day}-{s_h:02d}:{s_m:02d}:{s_s:02d}-{e_h:02d}:{e_m:02d}:{e_s:02d}"


def extract_day_from_time_span(time_span: str) -> int:
    """从 time_span 中提取天数。"""
    s = time_span.strip()
    if s.upper().startswith("DAY"):
        s = s[3:]
    parts = s.split("-")
    try:
        return int(parts[0])
    except (ValueError, IndexError):
        return 0


# ==================== 数据类型 ====================
#
# 注：历史上曾有 ServiceCategory 枚举用于 EgoLife 主动服务分类（safety/
# tool_misuse/habit_health/... 共 11 类）。当前针对 StreamingBench 的纯 QA
# 场景已经移除该字段，代码不再依赖分类。如果以后要恢复 EgoLife 主动服务，
# 需要：
#   * 在此处恢复 ServiceCategory 类
#   * 给 VideoFact 加回 service_category 字段
#   * fact_extractor 切换到 FACT_EXTRACTION_WITH_ROLES_PROMPT_LEGACY
# 见 prompts/fact_prompts.py 中保留的 legacy prompt。

@dataclass
class FrameCaption:
    """单帧级原子 caption（~5秒），是 Episode Segmenter 的最小输入单位。"""
    frame_time_span: str        # "DAY1-11:09:28-11:09:33" 该帧的时间范围
    caption: str                # "用户右手拿起蓝色马克杯" 该帧的描述
    day: int                    # 天数，如 1
    start_seconds: float        # 绝对秒数
    end_seconds: float          # 绝对秒数
    window_time_span: str       # "1-11:09:26-11:10:00" 所属的30秒窗口
    window_description: str     # "用户从厨房拿杯子去饮水机接水喝" 30秒窗口整体描述

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_time_span": self.frame_time_span,
            "caption": self.caption,
            "day": self.day,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "window_time_span": self.window_time_span,
            "window_description": self.window_description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FrameCaption":
        return cls(**data)

    def __repr__(self) -> str:
        cap_preview = self.caption[:40] + "..." if len(self.caption) > 40 else self.caption
        return f"FrameCaption([{self.frame_time_span}] {cap_preview})"


@dataclass
class VideoEpisode:
    """语义连贯的活动片段，由多个帧级 caption 组成。"""
    episode_id: str
    time_span: str              # "1-11:09:26-11:15:00" 起止时间
    start_seconds: float
    end_seconds: float
    day: int
    frame_captions: List[FrameCaption] = field(default_factory=list)
    summary: str = ""           # LLM 生成的 episode 摘要
    subject: str = ""           # 主题标题（如"在厨房泡茶"）
    keywords: List[str] = field(default_factory=list)
    episode_description: str = ""

    def __post_init__(self):
        if not self.episode_id:
            raise ValueError("episode_id is required")

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def frame_count(self) -> int:
        return len(self.frame_captions)

    def get_frame_texts(self) -> str:
        """获取所有帧描述的文本拼接"""
        return "\n".join(
            f"[{fc.frame_time_span}] {fc.caption}" for fc in self.frame_captions
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "time_span": self.time_span,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "day": self.day,
            "frame_captions": [fc.to_dict() for fc in self.frame_captions],
            "summary": self.summary,
            "subject": self.subject,
            "keywords": self.keywords,
            "episode_description": self.episode_description,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoEpisode":
        fcs = [FrameCaption.from_dict(fc) for fc in data.pop("frame_captions", [])]
        ep = cls(**data, frame_captions=fcs) if "frame_captions" not in data else cls(**{**data, "frame_captions": fcs})
        return ep

    def to_text(self) -> str:
        """用于检索的可搜索文本"""
        parts = []
        if self.subject:
            parts.append(self.subject)
        if self.summary:
            parts.append(self.summary)
        if self.keywords:
            parts.append(" ".join(self.keywords))
        if self.episode_description:
            parts.append(self.episode_description)
        return " | ".join(parts) if parts else self.get_frame_texts()

    def __repr__(self) -> str:
        return (f"VideoEpisode(id={self.episode_id}, time_span={self.time_span}, "
                f"frames={self.frame_count}, subject='{self.subject}')")


@dataclass
class VideoFact:
    """从 episode 中提取的原子事实。"""
    fact_id: str
    content: str                # 原子事实
    episode_ids: List[str] = field(default_factory=list)
    topic_id: str = ""
    confidence: float = 0.8
    temporal: str = ""          # "DAY1-11:05:30" 时间点
    spatial: Optional[str] = None   # 位置
    keywords: List[str] = field(default_factory=list)
    query_patterns: List[str] = field(default_factory=list)

    # ---- HoloAssist 专用字段（其他数据集为 None / 可忽略） ----
    # 直接对齐 HoloAssist Fine grained action 标注体系；QA/EgoLife 场景下保持 None。
    # action_verb / target_noun / modifier 为动作描述三元组
    action_verb: Optional[str] = None         # "grab" / "press" / "align"
    target_noun: Optional[str] = None         # "battery" / "screw" / "gopro"
    modifier: Optional[str] = None            # "carefully" / "at wrong angle"
    # correctness: "correct" | "wrong_action" | "hesitation" | "retry"
    # 仅依据视觉证据判定（无音频、无引导员）。其他数据集留 None
    correctness: Optional[str] = None
    # error_description / severity: 仅 correctness != "correct" 时填写
    error_description: Optional[str] = None
    severity: Optional[str] = None            # "low" | "med" | "high"

    # ---- Forward / Proactive 数据集字段（其他模式留空 list） ----
    relevant_question_ids: List[str] = field(default_factory=list)

    # ---- Entity ID 模块字段 (EgoLife week / mmlifelong 跨天物体&人物追踪) ----
    # 由 hypervideo/modules/entity_id/prompts.py 的 ENTITY_AWARE_FACT_ADDON 让 LLM 填,
    # 由 hypervideo/modules/entity_id/entity_timeline.py build_entity_timelines 消费,
    # 构造跨天物体状态时间线 (e.g. "yellow_onion: whole → chopped → cooked")。
    entity_canonical_name: Optional[str] = None  # 跨 fact / 跨天的 ID, e.g. "yellow_onion", "person_alice"
    entity_state: Optional[str] = None           # 当前状态, e.g. "whole" / "chopped" / "open" / "empty"
    entity_instance_signal: Optional[str] = None # "first" | "same_as_previous" | "new_instance" | "lifecycle_end"
    entity_lifecycle_marker: Optional[str] = None # "destroyed" | "left_scene" | "replaced" | "state_irreversible"

    def __post_init__(self):
        if not self.fact_id:
            raise ValueError("fact_id is required")
        if not self.content:
            raise ValueError("content is required")

    @property
    def temporal_seconds(self) -> float:
        """将 temporal 字符串转为绝对秒数"""
        if not self.temporal:
            return 0.0
        return parse_frame_time_to_seconds(self.temporal, "start")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "content": self.content,
            "episode_ids": self.episode_ids,
            "topic_id": self.topic_id,
            "confidence": self.confidence,
            "temporal": self.temporal,
            "spatial": self.spatial,
            "keywords": self.keywords,
            "query_patterns": self.query_patterns,
            # HoloAssist 扩展字段：只在非空时序列化，保持旧 hypergraph 兼容
            **({"action_verb": self.action_verb} if self.action_verb else {}),
            **({"target_noun": self.target_noun} if self.target_noun else {}),
            **({"modifier": self.modifier} if self.modifier else {}),
            **({"correctness": self.correctness} if self.correctness else {}),
            **({"error_description": self.error_description} if self.error_description else {}),
            **({"severity": self.severity} if self.severity else {}),
            # Entity ID 模块: 只在非空时序列化, 保持旧 hypergraph 兼容
            **({"entity_canonical_name": self.entity_canonical_name} if self.entity_canonical_name else {}),
            **({"entity_state": self.entity_state} if self.entity_state else {}),
            **({"entity_instance_signal": self.entity_instance_signal} if self.entity_instance_signal else {}),
            **({"entity_lifecycle_marker": self.entity_lifecycle_marker} if self.entity_lifecycle_marker else {}),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoFact":
        # 宽容策略：旧版 hypergraph.json 可能带有 service_category 字段，忽略即可
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def to_text(self) -> str:
        """用于检索的可搜索文本"""
        parts = [self.content]
        if self.temporal:
            parts.append(f"Time: {self.temporal}")
        if self.spatial:
            parts.append(f"Location: {self.spatial}")
        if self.keywords:
            parts.append(f"Keywords: {', '.join(self.keywords)}")
        if self.query_patterns:
            parts.append(f"Queries: {'; '.join(self.query_patterns)}")
        return " | ".join(parts)

    def __repr__(self) -> str:
        content_preview = self.content[:50] + "..." if len(self.content) > 50 else self.content
        return f"VideoFact(id={self.fact_id}, '{content_preview}')"


# ==================== EgoLife 积累事件 ====================
#
# EgoLife 主动服务里，健康习惯类提醒（喝水 / 久坐 / 玩手机）需要跨 episode
# 的时间累积判定。这些事件不是"事实"，而是时间点标记（drink 时刻 / sit_start 时刻），
# 因此单独存一份 AccumulativeEventLog，不进 VideoFact 节点，也不进 hyperedge 索引。
# proactive.ProactiveMonitor 订阅这个 log 做规则判定。
#
# 其他类型的提醒（购物清单、吃饭提示、物品遗漏）走普通 VideoFact 检索路径。

# 合法事件类型（与 prompts/fact_prompts.py 里的 ACCUMULATIVE_EVENT_EXTRACTION_PROMPT 对齐）
ACCUMULATIVE_EVENT_TYPES = {
    "drink",              # 用户喝水/饮料的时间点 (data: item, is_water)
    "sit_start",          # 坐下开始
    "sit_stop",           # 起身离开座位
    "phone_use_start",    # 开始看手机/屏幕
    "phone_use_stop",     # 放下手机
    "meal_start",         # 开始进食 (data: food_items, meal_type, is_healthy)
    "meal_stop",          # 结束进食
    "bedtime",            # 上床睡觉
    "wake_up",            # 起床
    "session_gap",        # 视频时间跳变（上午结束 → 下午开始）—— 由时间线工具插入，不是 LLM 抽
}


@dataclass
class AccumulativeEvent:
    """一条积累型事件记录。"""
    event_type: str                         # 必须是 ACCUMULATIVE_EVENT_TYPES 之一
    time_sec: float                         # 发生的绝对秒数（参与者时间轴起点以来）
    episode_id: str = ""                    # 归属 episode（session_gap 时为 ""）
    data: Dict[str, Any] = field(default_factory=dict)   # 细节：{"item": "water"} / {"location": "desk"}

    def __post_init__(self):
        if self.event_type not in ACCUMULATIVE_EVENT_TYPES:
            logger.warning(f"[AccumulativeEvent] unknown event_type={self.event_type!r}, accepted anyway")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_type": self.event_type,
            "time_sec": self.time_sec,
            "episode_id": self.episode_id,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AccumulativeEvent":
        return cls(
            event_type=d["event_type"],
            time_sec=float(d.get("time_sec", 0.0)),
            episode_id=d.get("episode_id", ""),
            data=d.get("data") or {},
        )


@dataclass
class AccumulativeEventLog:
    """按时间排序的积累事件列表。appender 调用方负责保证 append 的单调顺序。"""
    events: List[AccumulativeEvent] = field(default_factory=list)

    def append(self, ev: AccumulativeEvent) -> None:
        self.events.append(ev)

    def latest_of(self, event_type: str) -> Optional[AccumulativeEvent]:
        """返回某类型最近一次事件，没有则 None。"""
        for ev in reversed(self.events):
            if ev.event_type == event_type:
                return ev
        return None

    def since(self, t_sec: float, event_type: Optional[str] = None) -> List[AccumulativeEvent]:
        """返回 time_sec >= t_sec 的事件（可选按类型过滤）。"""
        out = []
        for ev in self.events:
            if ev.time_sec < t_sec:
                continue
            if event_type is not None and ev.event_type != event_type:
                continue
            out.append(ev)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {"events": [e.to_dict() for e in self.events]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AccumulativeEventLog":
        return cls(events=[AccumulativeEvent.from_dict(e) for e in d.get("events", [])])


@dataclass
class VideoTopic:
    """跨时间段的主题聚合，将语义相关的 episode 归为一组。"""
    topic_id: str
    title: str                  # 如"厨房烹饪活动"
    summary: str = ""
    episode_ids: List[str] = field(default_factory=list)
    timestamp: float = 0.0      # 最后更新时间（绝对秒数）
    keywords: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.topic_id:
            raise ValueError("topic_id is required")
        if not self.title:
            raise ValueError("title is required")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topic_id": self.topic_id,
            "title": self.title,
            "summary": self.summary,
            "episode_ids": self.episode_ids,
            "timestamp": self.timestamp,
            "keywords": self.keywords,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VideoTopic":
        return cls(**data)

    def to_text(self) -> str:
        """用于检索的可搜索文本"""
        parts = [self.title]
        if self.summary:
            parts.append(self.summary)
        if self.keywords:
            parts.append(" ".join(self.keywords))
        return " | ".join(parts)

    def __repr__(self) -> str:
        return (f"VideoTopic(id={self.topic_id}, title='{self.title}', "
                f"episodes={len(self.episode_ids)})")
