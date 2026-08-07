"""跨层得分传递 — 把 topic 得分 / episode 得分传递到下层 fact / visual_clip 得分.

3 种公式 (opt-in, 默认 'none' 保持当前行为):
  - 'none':       完全不传递, 用各层独立得分 (当前 hierarchical_day 行为)
  - 'mult':       fact_final = fact_score × episode_score × topic_score
                  (PageRank-style, 若某层 0 分则路径死亡)
  - 'additive':   fact_final = α·fact + β·episode + γ·topic
                  (默认 α=0.6 β=0.3 γ=0.1, 鲁棒)
  - 'rrf':        基于排名, 1/(60+rank_fact) + 1/(60+rank_ep) + 1/(60+rank_topic)
                  (最鲁棒但丢绝对分数)
"""
from __future__ import annotations
from typing import Dict, List, Tuple


def propagate_mult(
    fact_scores: Dict[str, float],          # fact_id -> score (raw retrieval score)
    fact_to_episode: Dict[str, str],        # fact_id -> parent_episode_id
    episode_scores: Dict[str, float],       # episode_id -> score (or 1.0 default)
    episode_to_topic: Dict[str, str],       # episode_id -> parent_topic_id (or "")
    topic_scores: Dict[str, float],         # topic_id -> score (or 1.0 default)
    default_score: float = 1.0,
) -> Dict[str, float]:
    """乘法传递: fact_final = fact × parent_ep × parent_topic"""
    final = {}
    for fid, fs in fact_scores.items():
        eid = fact_to_episode.get(fid, "")
        es = episode_scores.get(eid, default_score) if eid else default_score
        tid = episode_to_topic.get(eid, "") if eid else ""
        ts = topic_scores.get(tid, default_score) if tid else default_score
        final[fid] = fs * es * ts
    return final


def propagate_additive(
    fact_scores: Dict[str, float],
    fact_to_episode: Dict[str, str],
    episode_scores: Dict[str, float],
    episode_to_topic: Dict[str, str],
    topic_scores: Dict[str, float],
    alpha: float = 0.6,
    beta: float = 0.3,
    gamma: float = 0.1,
    default_score: float = 0.0,
) -> Dict[str, float]:
    """加法传递: fact_final = α·fact + β·ep + γ·topic"""
    final = {}
    for fid, fs in fact_scores.items():
        eid = fact_to_episode.get(fid, "")
        es = episode_scores.get(eid, default_score) if eid else default_score
        tid = episode_to_topic.get(eid, "") if eid else ""
        ts = topic_scores.get(tid, default_score) if tid else default_score
        final[fid] = alpha * fs + beta * es + gamma * ts
    return final


def propagate_rrf(
    fact_ranks: Dict[str, int],
    fact_to_episode: Dict[str, str],
    episode_ranks: Dict[str, int],
    episode_to_topic: Dict[str, str],
    topic_ranks: Dict[str, int],
    k: int = 60,
    default_rank: int = 1000,
) -> Dict[str, float]:
    """RRF 基于排名: 1/(k+r_fact) + 1/(k+r_ep) + 1/(k+r_topic)"""
    final = {}
    for fid, fr in fact_ranks.items():
        eid = fact_to_episode.get(fid, "")
        er = episode_ranks.get(eid, default_rank) if eid else default_rank
        tid = episode_to_topic.get(eid, "") if eid else ""
        tr = topic_ranks.get(tid, default_rank) if tid else default_rank
        final[fid] = 1.0/(k+fr) + 1.0/(k+er) + 1.0/(k+tr)
    return final


def normalize_scores(scores: Dict[str, float]) -> Dict[str, float]:
    """归一化到 [0, 1] (min-max). 全 0 时返回 1.0 默认值."""
    if not scores:
        return {}
    vmin = min(scores.values())
    vmax = max(scores.values())
    if vmax == vmin:
        return {k: 1.0 for k in scores}
    return {k: (v - vmin) / (vmax - vmin) for k, v in scores.items()}
