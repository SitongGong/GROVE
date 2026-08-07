"""
双索引统一管理器（BM25 + 语义嵌入 + RRF 融合）
"""

import logging
import os
import numpy as np
from typing import Callable, Dict, List, Optional, Set, Tuple, Awaitable

from ..config import HyperVideoConfig
from ..structure import VideoHypergraph
from .bm25_index import IncrementalBM25Index
from .embedding_index import HypergraphEmbeddingIndex
from ..retrieval.rrf_fusion import reciprocal_rank_fusion

logger = logging.getLogger(__name__)


class DualIndex:
    """双索引管理器。

    统一管理 BM25 和语义嵌入索引，支持 RRF 融合检索。
    """

    def __init__(
        self,
        embedding_func: Callable[..., Awaitable],
        config: Optional[HyperVideoConfig] = None,
    ):
        self._config = config or HyperVideoConfig()
        self._embedding_func = embedding_func

        self._bm25 = IncrementalBM25Index(
            k1=self._config.bm25_k1,
            b=self._config.bm25_b,
        )
        self._emb_index = HypergraphEmbeddingIndex(
            embedding_func=embedding_func,
            propagation_lambda=self._config.embedding_propagation_lambda,
            aggregate_type=self._config.hyperedge_aggregate_type,
            propagation_mode=getattr(self._config, "embedding_propagation_mode", "residual"),
        )

    @property
    def bm25(self) -> IncrementalBM25Index:
        return self._bm25

    @property
    def embedding_index(self) -> HypergraphEmbeddingIndex:
        return self._emb_index

    async def rebuild(self, hypergraph: VideoHypergraph):
        """从超图重建所有索引"""
        self._bm25.rebuild_from_hypergraph(hypergraph)
        await self._emb_index.rebuild_from_hypergraph(hypergraph)
        logger.info("双索引重建完成")

    async def search(
        self,
        query: str,
        doc_type: str,
        top_n: int = 10,
        mode: str = "rrf",
        bm25_query: str = None,
    ) -> List[Tuple[str, float]]:
        """统一搜索接口。

        Args:
            query: 查询文本 (语义检索/embedding 用此)
            doc_type: "fact", "episode", "topic"
            top_n: 返回前 N 个结果
            mode: "rrf" (BM25+语义融合), "bm25", "semantic"
            bm25_query: 可选, BM25(关键词) 检索专用 query。None 时回退用 query
                (向后兼容原行为)。供 agentic 分路检索: query=语义句, bm25_query=关键词。

        Returns:
            [(doc_id, score), ...]
        """
        bq = bm25_query if bm25_query else query

        if mode == "bm25":
            return self._bm25.search(bq, doc_type, top_n)

        if mode == "semantic":
            query_emb = await self._get_query_embedding(query)
            if query_emb is None:
                return []
            return self._emb_index.search(query_emb, doc_type, top_n)

        # RRF 融合
        bm25_results = self._bm25.search(bq, doc_type, top_n * 2)
        query_emb = await self._get_query_embedding(query)
        if query_emb is not None:
            emb_results = self._emb_index.search(query_emb, doc_type, top_n * 2)
        else:
            emb_results = []

        if not bm25_results and not emb_results:
            return []

        fused = reciprocal_rank_fusion(
            [bm25_results, emb_results],
            k=self._config.rrf_k,
        )
        return fused[:top_n]

    async def search_within(
        self,
        query: str,
        candidate_ids: Set[str],
        doc_type: str,
        top_n: int = 10,
        bm25_query: str = None,
    ) -> List[Tuple[str, float]]:
        """在候选集内进行 RRF 融合搜索。

        bm25_query: 可选, BM25 专用关键词 query; None 时回退 query (向后兼容)。
        """
        if not candidate_ids:
            return []

        bq = bm25_query if bm25_query else query
        bm25_results = self._bm25.search_within(bq, candidate_ids, doc_type, top_n * 2)
        query_emb = await self._get_query_embedding(query)
        if query_emb is not None:
            emb_results = self._emb_index.search_within(query_emb, candidate_ids, doc_type, top_n * 2)
        else:
            emb_results = []

        if not bm25_results and not emb_results:
            return []

        fused = reciprocal_rank_fusion(
            [bm25_results, emb_results],
            k=self._config.rrf_k,
        )
        return fused[:top_n]

    async def _get_query_embedding(self, query: str) -> Optional[np.ndarray]:
        """获取查询的嵌入向量"""
        try:
            result = await self._embedding_func([query])
            if isinstance(result, np.ndarray):
                return result[0] if result.ndim > 1 else result
            if isinstance(result, list) and len(result) > 0:
                return np.array(result[0])
            return None
        except Exception as e:
            logger.warning(f"查询嵌入计算失败: {e}")
            return None

    def save(self, working_dir: str, config: Optional[HyperVideoConfig] = None):
        """保存索引到工作目录"""
        cfg = config or self._config
        bm25_path = os.path.join(working_dir, cfg.bm25_index_filename)
        emb_path = os.path.join(working_dir, cfg.hypergraph_embeddings_filename)
        self._bm25.save(bm25_path)
        self._emb_index.embeddings.save(emb_path)

    def load(self, working_dir: str, config: Optional[HyperVideoConfig] = None):
        """从工作目录加载索引"""
        cfg = config or self._config
        bm25_path = os.path.join(working_dir, cfg.bm25_index_filename)
        emb_path = os.path.join(working_dir, cfg.hypergraph_embeddings_filename)
        if os.path.exists(bm25_path):
            self._bm25 = IncrementalBM25Index.load(bm25_path)
        if os.path.exists(emb_path):
            from ..structure import HypergraphEmbedding
            self._emb_index._embeddings = HypergraphEmbedding.load(emb_path)
