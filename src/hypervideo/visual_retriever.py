"""Visual retrieval 模块: 用 visual_index.npz 做 query 时检索.

Query → text → encoder.encode_text → cosine 与 visual segments → top-K
→ 收集 parent_episode_id → 把这些 episode 的 caption 当作"视觉证据"喂 LLM

集成方式:
  retrieval_v2 在 Stage 2 检索时, 如果开 --enable_visual, 把 visual_top_k
  也加入候选集 (与 BM25/embedding 用 RRF 融合).

参考 MAGIC 不去重策略 + 我们的 day-scoped 过滤.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class VisualRetriever:
    """Visual segment 检索器. 单例, 复用 encoder + embedding matrix."""

    def __init__(self, visual_index_path: str, device: str = "cuda"):
        from hypervideo.visual_indexing import load_visual_index, VLM2VecEncoder
        self.embeddings, self.meta, self.backbone, self.dim = load_visual_index(visual_index_path)
        # 归一化 embedding 矩阵供 cosine 用
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings_norm = self.embeddings / norms
        # 按 day 分桶
        self.day_to_idx: Dict[int, List[int]] = {}
        for i, m in enumerate(self.meta):
            self.day_to_idx.setdefault(m['day'], []).append(i)
        logger.info(
            f"VisualRetriever: {len(self.meta)} segments, backbone={self.backbone}, "
            f"dim={self.dim}, days={dict((d, len(v)) for d, v in self.day_to_idx.items())}"
        )

        # 复用同一 encoder 编码 query
        self.encoder = VLM2VecEncoder(
            prefer_vlm2vec=(self.backbone == 'vlm2vec'),
            device=device,
        )

    def search(
        self,
        query: str,
        days: Optional[List[int]] = None,
        top_k: int = 12,
    ) -> List[Tuple[int, float, dict]]:
        """文本 query → top-K visual segments.

        Args:
            query: 文本查询
            days: 限定查询哪些 day, None=全 days
            top_k: 返回前 K 个

        Returns:
            [(seg_idx, score, meta), ...] 按 cosine 降序.
        """
        # 候选 idx
        if days:
            cand = []
            for d in days:
                cand.extend(self.day_to_idx.get(d, []))
            if not cand:
                return []
        else:
            cand = list(range(len(self.meta)))

        # 编码 query
        try:
            q = self.encoder.encode_text(query)
        except Exception as e:
            logger.warning(f"visual encode_text failed: {e}")
            return []
        q = q / (np.linalg.norm(q) + 1e-8)

        # 仅在 cand 上算 cosine
        cand_arr = np.array(cand)
        sub_emb = self.embeddings_norm[cand_arr]
        sims = sub_emb @ q  # (len(cand),)
        # 取 top-K
        if top_k >= len(sims):
            order = np.argsort(-sims)
        else:
            top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
            order = top_idx[np.argsort(-sims[top_idx])]

        results = []
        for local_i in order[:top_k]:
            global_i = cand[local_i]
            results.append((int(global_i), float(sims[local_i]), self.meta[global_i]))
        return results

    def get_episode_ids(self, search_results: List[Tuple[int, float, dict]]) -> List[str]:
        """从 visual search 结果取出 parent episode ids (去重保序)."""
        seen, out = set(), []
        for _, _, meta in search_results:
            eid = meta.get('episode_id')
            if eid and eid not in seen:
                seen.add(eid)
                out.append(eid)
        return out


# =============================================================================
# CLI 测试
# =============================================================================

def _cli_test():
    """python -m hypervideo.visual_retriever --index /path --query 'red dress'"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', required=True)
    ap.add_argument('--query', required=True)
    ap.add_argument('--days', default='', help='过滤 day, e.g. "1,2"')
    ap.add_argument('--top_k', type=int, default=10)
    args = ap.parse_args()

    days = [int(d) for d in args.days.split(',') if d.strip()] if args.days else None
    vr = VisualRetriever(args.index)
    results = vr.search(args.query, days=days, top_k=args.top_k)
    for rank, (idx, score, m) in enumerate(results, 1):
        print(f"  #{rank} score={score:.3f} day{m['day']} "
              f"[{m['start_sec_in_day']:.0f}-{m['end_sec_in_day']:.0f}s] "
              f"ep={m['episode_id'][:8]}")


if __name__ == '__main__':
    _cli_test()
