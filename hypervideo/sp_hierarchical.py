"""超图层级检索 (2026-07-09, 用户要求: 跨层检索必须用 HyperMem 的方式, 不能平表BM25糊弄)。

照原版 mmlifelong_week_retrieval_v2 的 hierarchical_day 逻辑, 实现真·三层传播:
  topic 层检索(BM25+语义 RRF) → 收集命中 topic 的 episode_ids
  → 在这些 episode 里检索(RRF) → 通过 fact_hyperedge 展开这些 episode 的 facts
  → 在展开的 facts 里检索(RRF) → 返回 top facts(带来源 episode/topic + 时间)

与平表检索的本质区别: fact 检索范围被 topic→episode 逐层收窄, 而非全库 BM25。
这是超图 topic→episode→fact 结构的价值所在(消融 C1)。

检索打分: BM25(rank_bm25) + 语义(text-embedding-3-small, 缓存自 hyper_emb_cache.npz),
RRF 融合(与原版 DualIndex 一致)。embedding 缺失时自动降级为纯 BM25(仍保留层级传播)。

供 SPIndexV2 组合使用(HierIndex 独立加载超图结构+embedding, 不动 SPIndexV2 平表部分)。
"""
from __future__ import annotations
import json
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


def _tok(s):
    import re
    s = str(s or "").lower()
    return re.findall(r"[a-z0-9]+", s) + re.findall(r"[一-鿿]", s)


def _rrf(rank_lists: List[List[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion (与原版 DualIndex 一致)。输入多个已排序 id 列表。"""
    from collections import defaultdict
    score: Dict[str, float] = defaultdict(float)
    for lst in rank_lists:
        for rank, doc_id in enumerate(lst):
            score[doc_id] += 1.0 / (k + rank + 1)
    return sorted(score.items(), key=lambda x: -x[1])


class HierIndex:
    """超图层级索引: topic/episode/fact 三层, 各层 BM25 + 语义 embedding, 支持层级传播检索。

    embedding 缓存来自 build_hyper_embeddings.py 生成的 hyper_emb_cache.npz。
    时间: day_offset 与 SPIndexV2 一致(day=86400 归零, week=0 绝对秒)。
    """

    def __init__(self, working_dir: str, day_offset: float = 86400.0,
                 emb_cache: Optional[str] = None):
        from rank_bm25 import BM25Okapi
        self.day_offset = day_offset
        hg = json.load(open(os.path.join(working_dir, "hypergraph.json")))
        self._hg = hg

        # ---- 结构链 ----
        self.topics = hg.get("topics") or {}
        self.episodes = hg.get("episodes") or {}
        self.facts = hg.get("facts") or {}
        self.fact_hyperedges = hg.get("fact_hyperedges") or {}

        # ---- 各层文本 + BM25 + id 顺序 ----
        def _span0(e):
            from hypervideo.graph_gt_check import _span_to_abs
            try:
                return _span_to_abs(e.get("time_span") or "")[0] - day_offset
            except Exception:
                return None

        self.topic_ids = list(self.topics.keys())
        topic_texts = [" ".join([str(self.topics[t].get("title") or ""),
                                 str(self.topics[t].get("summary") or ""),
                                 " ".join(self.topics[t].get("keywords") or [])])
                       for t in self.topic_ids]
        self.ep_ids = list(self.episodes.keys())
        ep_texts = [" ".join([str(self.episodes[e].get("summary")
                              or self.episodes[e].get("episode_description") or ""),
                              " ".join(self.episodes[e].get("keywords") or [])])
                    for e in self.ep_ids]
        self.fact_ids = list(self.facts.keys())
        fact_texts = []
        for fid in self.fact_ids:
            f = self.facts[fid]
            extra = " ".join(str(f.get(k, "") or "") for k in (
                "entity_canonical_name", "action_verb", "target_noun", "modifier", "entity_state"))
            fact_texts.append(f"{f.get('content','')} {extra} {' '.join(f.get('keywords') or [])}")

        self._bm25 = {
            "topic": BM25Okapi([_tok(t) for t in topic_texts]) if topic_texts else None,
            "episode": BM25Okapi([_tok(t) for t in ep_texts]) if ep_texts else None,
            "fact": BM25Okapi([_tok(t) for t in fact_texts]) if fact_texts else None}
        self._ids = {"topic": self.topic_ids, "episode": self.ep_ids, "fact": self.fact_ids}
        self._idpos = {kind: {i: p for p, i in enumerate(ids)}
                       for kind, ids in self._ids.items()}

        # episode 时间(供返回时间跨度)
        self.ep_time = {}
        for eid in self.ep_ids:
            s = _span0(self.episodes[eid])
            if s is not None:
                from hypervideo.graph_gt_check import _span_to_abs
                try:
                    sp = _span_to_abs(self.episodes[eid].get("time_span") or "")
                    self.ep_time[eid] = (sp[0] - day_offset, sp[1] - day_offset)
                except Exception:
                    pass

        # ---- 语义 embedding 缓存 ----
        self._emb = {"topic": None, "episode": None, "fact": None}
        self._emb_idpos = {"topic": {}, "episode": {}, "fact": {}}
        cache = emb_cache or os.path.join(working_dir, "hyper_emb_cache.npz")
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            for kind in ("topic", "episode", "fact"):
                if f"{kind}_emb" in z and f"{kind}_ids" in z:
                    mat = z[f"{kind}_emb"].astype(np.float32)
                    # L2 normalize 供 cosine
                    norm = np.linalg.norm(mat, axis=1, keepdims=True)
                    norm[norm == 0] = 1
                    self._emb[kind] = mat / norm
                    self._emb_idpos[kind] = {i: p for p, i in enumerate(list(z[f"{kind}_ids"]))}
        self.has_emb = self._emb["fact"] is not None
        self._client = None

    def _query_emb(self, query: str):
        if not self.has_emb:
            return None
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        try:
            r = self._client.embeddings.create(model="text-embedding-3-small", input=[query[:8000]])
            v = np.asarray(r.data[0].embedding, dtype=np.float32)
            return v / (np.linalg.norm(v) or 1.0)
        except Exception:
            return None

    def _rank_bm25(self, kind: str, query: str, cand: Optional[Set[str]], top_n: int) -> List[str]:
        bm = self._bm25[kind]
        if bm is None:
            return []
        scores = bm.get_scores(_tok(query))
        ids = self._ids[kind]
        order = sorted(range(len(ids)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if cand is not None and ids[i] not in cand:
                continue
            out.append(ids[i])
            if len(out) >= top_n:
                break
        return out

    def _rank_emb(self, kind: str, qvec, cand: Optional[Set[str]], top_n: int) -> List[str]:
        if qvec is None or self._emb[kind] is None:
            return []
        mat = self._emb[kind]
        sims = mat @ qvec
        idpos = self._emb_idpos[kind]
        pos2id = {p: i for i, p in idpos.items()}
        order = np.argsort(-sims)
        out = []
        for p in order:
            did = pos2id.get(int(p))
            if did is None:
                continue
            if cand is not None and did not in cand:
                continue
            out.append(did)
            if len(out) >= top_n:
                break
        return out

    def _fused(self, kind: str, query: str, qvec, cand: Optional[Set[str]],
               top_n: int) -> List[str]:
        """单层 BM25+语义 RRF 融合检索, 返回 top_n 个 id。"""
        bm = self._rank_bm25(kind, query, cand, top_n * 2)
        em = self._rank_emb(kind, qvec, cand, top_n * 2)
        if not em:
            return bm[:top_n]
        if not bm:
            return em[:top_n]
        return [d for d, _ in _rrf([bm, em])][:top_n]

    def locate_spans(self, query: str, keywords: str = None,
                     topic_top_n: int = 3, ep_top_n: int = 10,
                     merge_gap: float = 120.0, max_spans: int = 5):
        """U2 图定位: topic→episode 两层检索, 返回命中episode的时间区间
        (相邻<merge_gap合并), 供 scoped 计数工具使用 —— 模型无需自己给时间范围。"""
        qvec = self._query_emb(query)
        kw_text = keywords or query
        top_topics = self._fused("topic", kw_text, qvec, None, topic_top_n)
        cand_eps = set()
        for tid in top_topics:
            cand_eps.update(self.topics[tid].get("episode_ids") or [])
        if not cand_eps:
            cand_eps = set(self.ep_ids)
        top_eps = self._fused("episode", kw_text, qvec, cand_eps, ep_top_n)
        spans = []
        for eid in top_eps:
            e = self.episodes.get(eid) or {}
            t0, t1 = e.get("start_seconds"), e.get("end_seconds")
            if t0 is None or t1 is None:
                continue
            spans.append((float(t0), float(t1)))
        spans.sort()
        merged = []
        for t0, t1 in spans:
            if merged and t0 - merged[-1][1] <= merge_gap:
                merged[-1] = (merged[-1][0], max(merged[-1][1], t1))
            else:
                merged.append((t0, t1))
        return merged[:max_spans]

    def hierarchical_search(self, query: str, topic_top_n: int = 3,
                            ep_top_n: int = 8, fact_top_n: int = 15,
                            keywords: str = None) -> List[dict]:
        """真·层级传播: topic → episode(收窄到命中topic) → fact(收窄到命中episode的超边facts)。
        返回 fact 记录 (含 content/时间/来源episode)。"""
        qvec = self._query_emb(query)
        kw_text = keywords or query   # BM25 用词袋, 语义用自然语句
        # 1. topic 层
        top_topics = self._fused("topic", kw_text, qvec, None, topic_top_n)
        # 2. 收集这些 topic 的 episode_ids
        cand_eps: Set[str] = set()
        for tid in top_topics:
            cand_eps.update(self.topics[tid].get("episode_ids") or [])
        if not cand_eps:
            cand_eps = set(self.ep_ids)   # 兜底: topic 无 episode 时全库
        # 3. episode 层(收窄到 cand_eps)
        top_eps = self._fused("episode", kw_text, qvec, cand_eps, ep_top_n)
        # 4. 通过 fact_hyperedge 展开这些 episode 的 facts
        cand_facts: Set[str] = set()
        for eid in top_eps:
            fhe_id = self.episodes[eid].get("fact_hyperedge_id")
            fhe = self.fact_hyperedges.get(fhe_id) if fhe_id else None
            if fhe and "relation" in fhe:
                cand_facts.update(fhe["relation"].keys())
        if not cand_facts:
            cand_facts = None   # 兜底: 全库 fact 检索
        # 5. fact 层(收窄到 cand_facts)
        top_facts = self._fused("fact", kw_text, qvec, cand_facts, fact_top_n)
        # 组装返回(含时间 + 来源)
        out = []
        for fid in top_facts:
            f = self.facts.get(fid)
            if not f:
                continue
            from hypervideo.graph_gt_check import _temporal_to_abs
            ta = _temporal_to_abs(f.get("temporal") or "")
            t = (ta - self.day_offset) if ta is not None else None
            out.append({"t": t, "text": str(f.get("content", "")),
                        "topic_hits": top_topics, "ep_hits": top_eps})
        return out
