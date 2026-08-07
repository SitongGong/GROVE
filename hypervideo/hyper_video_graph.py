"""
HyperVideoGraph — 新核心类

替代 VideoGraphSeparated，使用三层语义超图进行记忆构建和检索。
保留 visual embedding 和 video_segments 存储，去掉 text_chunks/chunks_vdb/entities_vdb/KG。

设计原则：
- 帧采样 + caption 生成逻辑从 VideoGraphSeparated.streaming_graph_construction 复制
- 超图构建通过 VideoHypergraphBuilder 完成
- 层次检索通过 HierarchicalRetriever 完成
"""

import os
import sys
import json
import glob
import time
import asyncio
import logging
import torch
from dataclasses import dataclass, field, asdict
from datetime import datetime
from functools import partial
from typing import Callable, Dict, List, Optional, Type, Union

from videorag._llm import LLMConfig, openai_config
from videorag._storage import (
    JsonKVStorage,
    NanoVectorDBVideoSegmentStorage,
)
from videorag._utils import (
    compute_mdhash_id,
    limit_async_func_call,
    wrap_embedding_func_with_attrs,
    convert_response_to_json,
    always_get_an_event_loop,
    logger as videorag_logger,
)
from videorag.base import (
    BaseKVStorage,
    BaseVectorStorage,
)
from videorag.video_processing import sample_frames_by_interval, extract_eyewo_video_frames

from hypervideo.config import HyperVideoConfig
from hypervideo.types import parse_frame_time_to_seconds
from hypervideo.structure import VideoHypergraph
from hypervideo.extractors.hypergraph_builder import VideoHypergraphBuilder
from hypervideo.index.dual_index import DualIndex
from hypervideo.retrieval.hierarchical_retriever import HierarchicalRetriever, RetrievalResult

logger = logging.getLogger(__name__)


# 从 egograph_retrieval_optimize_.py 复制的辅助函数
def _format_timestamp_to_hhmmss(timestamp_number, datasets_type=None):
    """将 HHMMSSCC 格式的时间戳转换为 HH:MM:SS 字符串"""
    if datasets_type in ("proassist", "eyewo"):
        # proassist/eyewo 使用秒数格式
        total_seconds = float(timestamp_number)
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    else:
        # 标准 HHMMSSCC 格式
        ts = int(timestamp_number)
        hours = ts // 10000_00
        minutes = (ts % 10000_00) // 100_00
        seconds = (ts % 100_00) // 100
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _timestamp_number_to_seconds(timestamp_number):
    """HHMMSSCC -> 秒数"""
    ts = int(timestamp_number)
    hours = ts // 10000_00
    minutes = (ts % 10000_00) // 100_00
    seconds = (ts % 100_00) // 100
    centiseconds = ts % 100
    return hours * 3600 + minutes * 60 + seconds + centiseconds / 100.0


def _calculate_time_diff_seconds(ts1, ts2, datasets_type="egolife"):
    """计算两个时间戳之间的秒数差"""
    if datasets_type in ("proassist", "eyewo"):
        return abs(float(ts1) - float(ts2))
    else:
        return abs(_timestamp_number_to_seconds(ts1) - _timestamp_number_to_seconds(ts2))


class ModelHolder:
    """临时类用于存储模型和处理器"""
    def __init__(self):
        self.video_llm = None
        self.processor = None
        self.image_processor = None


@dataclass
class HyperVideoGraph:
    """基于超图的视频记忆系统核心类。

    保留：
    - video_segments (JsonKV) — 原始帧数据和 caption
    - video_segment_feature_vdb (NanoVectorDB) — 视觉特征嵌入
    - llm_response_cache (JsonKV) — LLM 缓存

    新增：
    - hypergraph_builder — 三层超图构建器
    - retriever — 层次检索器
    - dual_index — BM25+语义双索引
    """
    working_dir: str = field(
        default_factory=lambda: f"./hypervideo_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )

    # 视频参数
    video_embedding_dim: int = 1024
    video_embedding_batch_num: int = 32
    video_embedding_gpu: int = 0

    # LLM 配置
    llm: LLMConfig = field(default_factory=openai_config)

    # 存储类
    key_string_value_json_storage_cls: Type[BaseKVStorage] = JsonKVStorage
    vs_vector_db_storage_cls: Type[BaseVectorStorage] = NanoVectorDBVideoSegmentStorage
    enable_llm_cache: bool = True

    # HyperVideo 配置
    hyper_config: HyperVideoConfig = field(default_factory=HyperVideoConfig)

    # 扩展
    always_create_working_dir: bool = True
    addon_params: dict = field(default_factory=dict)

    def __post_init__(self):
        if not os.path.exists(self.working_dir) and self.always_create_working_dir:
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        # 保留的存储
        self.video_segments = self.key_string_value_json_storage_cls(
            namespace="video_segments", global_config=asdict(self)
        )
        self.llm_response_cache = (
            self.key_string_value_json_storage_cls(
                namespace="llm_response_cache", global_config=asdict(self)
            )
            if self.enable_llm_cache else None
        )
        self.video_segment_feature_vdb = self.vs_vector_db_storage_cls(
            namespace="video_segment_feature",
            global_config=asdict(self),
            embedding_func=None,
        )

        # Embedding 函数（复用原有）
        self.embedding_func = limit_async_func_call(self.llm.embedding_func_max_async)(
            wrap_embedding_func_with_attrs(
                embedding_dim=self.llm.embedding_dim,
                max_token_size=self.llm.embedding_max_token_size,
                model_name=self.llm.embedding_model_name,
            )(self.llm.embedding_func)
        )

        # LLM 函数（带缓存）
        self.llm.best_model_func = limit_async_func_call(self.llm.best_model_max_async)(
            partial(self.llm.best_model_func, hashing_kv=self.llm_response_cache)
        )
        self.llm.cheap_model_func = limit_async_func_call(self.llm.cheap_model_max_async)(
            partial(self.llm.cheap_model_func, hashing_kv=self.llm_response_cache)
        )

        # 创建异步 LLM 包装器供超图构建器使用
        # 注意: self.llm.cheap_model_func 是 lambda(prompt, *args, **kwargs), 已内置 model_name
        async def _llm_wrapper(prompt: str) -> str:
            return await self.llm.cheap_model_func(prompt)

        # 超图构建器（传 working_dir 供 visual_index 落盘）
        self.hypergraph_builder = VideoHypergraphBuilder(
            llm_func=_llm_wrapper,
            embedding_func=self.embedding_func,
            config=self.hyper_config,
            working_dir=self.working_dir,
        )

        # 双索引
        self.dual_index = DualIndex(
            embedding_func=self.embedding_func,
            config=self.hyper_config,
        )

        # 层次检索器
        self.retriever = HierarchicalRetriever(
            hypergraph=self.hypergraph_builder.hypergraph,
            dual_index=self.dual_index,
            config=self.hyper_config,
        )

        # 尝试加载已有超图
        self.hypergraph_builder.load(self.working_dir)

        # builder.load() 会重新赋值 self._hypergraph (整体替换)，
        # 之前 line 196 创建 retriever 时持有的是空 hypergraph 引用，必须同步
        self.retriever._hypergraph = self.hypergraph_builder.hypergraph

        # caption 模型（延迟加载）
        self.caption_model = None
        self.caption_processor = None
        self.video_llm = None
        self.processor = None
        self.mllm_response = None

    def load_caption_model(self, model_name: str, device_map=None, max_memory=None, **api_kwargs):
        """加载 caption 模型 — 复制自 VideoGraphSeparated.load_caption_model"""
        # 清理旧模型
        if hasattr(self, 'caption_model') and self.caption_model is not None:
            if hasattr(self.caption_model, 'cpu'):
                self.caption_model.cpu()
            del self.caption_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        from videorag.egograph_retrieval_optimize_ import MODEL_MAP
        model_name_lower = model_name.lower()
        model_path = MODEL_MAP.get(model_name, model_name)

        # 若未指定 device_map, 按原 VideoGraphSeparated 的策略:
        #   CUDA_VISIBLE_DEVICES 已设 -> device_map={"": 0} + max_memory
        #   未设 -> device_map="auto"
        if device_map is None:
            cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
            if cuda_visible_devices:
                device_map = {"": 0}
                if max_memory is None:
                    max_memory = {0: "140GB", "cpu": "10GB"}
                logger.info(
                    f"CUDA_VISIBLE_DEVICES={cuda_visible_devices}, "
                    f"using device_map={device_map}, max_memory={max_memory}"
                )
            else:
                device_map = "auto"
                num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
                if max_memory is None and num_gpus > 0:
                    max_memory = {i: "140GB" for i in range(num_gpus)}
                    max_memory["cpu"] = "10GB"
                logger.info(
                    f"No CUDA_VISIBLE_DEVICES, using device_map='auto', max_memory={max_memory}"
                )

        if "gemini" in model_name_lower and ("api" in model_name_lower or "gemini_api" in model_name_lower):
            from videorag.llm.gemini_api import mllm_response as gemini_func
            def gemini_mllm_response(video_llm, processor, user_prompt, system_prompt=None,
                                     base64_frames=None, max_new_tokens=2048, has_image=True,
                                     temperature=None, top_p=None):
                return gemini_func(
                    video_llm, processor, user_prompt, system_prompt, base64_frames,
                    max_new_tokens, has_image, temperature, top_p,
                    api_key=api_kwargs.get("api_key", ""),
                    model_name=api_kwargs.get("api_model_name", api_kwargs.get("model_name", "gemini-2.5-pro")),
                )
            self.mllm_response = gemini_mllm_response
            self.caption_model = None
            self.caption_processor = None
            self.video_llm = None
            self.processor = None
        elif "gpt" in model_name_lower and "api" in model_name_lower:
            from videorag.llm.gpt4o_api import mllm_response as gpt_func
            def gpt_mllm_response(video_llm, processor, user_prompt, system_prompt=None,
                                   base64_frames=None, max_new_tokens=2048, has_image=True,
                                   temperature=None, top_p=None):
                return gpt_func(
                    video_llm, processor, user_prompt, system_prompt, base64_frames,
                    max_new_tokens, has_image, temperature, top_p,
                    model_name=api_kwargs.get("api_model_name", api_kwargs.get("model_name", "gpt-4o")),
                )
            self.mllm_response = gpt_mllm_response
            self.caption_model = None
            self.caption_processor = None
            self.video_llm = None
            self.processor = None
        elif "qwen" in model_name_lower and "api" in model_name_lower:
            # DashScope Qwen3-VL API（qwen-vl-max / qwen-vl-plus 等）
            # 注意: load_caption_model 的第一个位置参数就叫 model_name,
            # 所以 caller 只能用 api_model_name 这个 kwarg 传 DashScope 模型名,不能复用 model_name
            from videorag.llm.qwen3vl_api import mllm_response as qwen_api_func
            api_model = api_kwargs.get("api_model_name", api_kwargs.get("model_name", "qwen-vl-max"))

            def qwen_api_mllm_response(video_llm, processor, user_prompt, system_prompt=None,
                                       base64_frames=None, max_new_tokens=2048, has_image=True,
                                       temperature=None, top_p=None):
                return qwen_api_func(
                    video_llm, processor, user_prompt, system_prompt, base64_frames,
                    max_new_tokens, has_image, temperature, top_p,
                    model_name=api_model,
                    api_key=api_kwargs.get("api_key", ""),
                )
            self.mllm_response = qwen_api_mllm_response
            self.caption_model = None
            self.caption_processor = None
            self.video_llm = None
            self.processor = None
        elif "qwen" in model_name_lower and "vllm" in model_name_lower:
            # 本地 vLLM serve 的 Qwen3-VL-8B-Instruct (OpenAI 兼容).
            # 与 qwen_api 分支并列, 完全不影响其他路径.
            # 启动 server: bash scripts/launch_vllm_qwen3vl.sh
            from videorag.llm.qwen3vl_vllm import mllm_response as qwen_vllm_func
            vllm_base_url = api_kwargs.get("vllm_base_url", "http://localhost:8000/v1")
            vllm_model = api_kwargs.get("vllm_model_name", "Qwen3-VL-8B-Instruct")
            vllm_api_key = api_kwargs.get("vllm_api_key", "EMPTY")

            def qwen_vllm_mllm_response(video_llm, processor, user_prompt, system_prompt=None,
                                        base64_frames=None, max_new_tokens=2048, has_image=True,
                                        temperature=None, top_p=None):
                return qwen_vllm_func(
                    video_llm, processor, user_prompt, system_prompt, base64_frames,
                    max_new_tokens, has_image, temperature, top_p,
                    base_url=vllm_base_url,
                    api_key=vllm_api_key,
                    model_name=vllm_model,
                )
            self.mllm_response = qwen_vllm_mllm_response
            self.caption_model = None
            self.caption_processor = None
            self.video_llm = None
            self.processor = None
        elif "minicpm" in model_name.lower():
            from videorag.llm.minicpm import mllm_response, _load_minicpm_model
            self.mllm_response = mllm_response
            holder = ModelHolder()
            video_llm, tokenizer, image_processor = _load_minicpm_model(holder, model_path, device_map=device_map)
            self.caption_model = video_llm
            self.caption_processor = tokenizer
            self.processor = tokenizer
            self.video_llm = video_llm
        else:
            from videorag.llm.qwen_vl import mllm_response
            self.mllm_response = mllm_response
            from transformers import AutoProcessor
            load_kwargs = {
                "torch_dtype": torch.bfloat16,
                "attn_implementation": "flash_attention_2",
                "device_map": device_map,
                "low_cpu_mem_usage": True,
            }
            if max_memory is not None:
                load_kwargs["max_memory"] = max_memory

            if "Qwen3.5" in model_path or "Qwen3_5" in model_path:
                from transformers import Qwen3_5ForConditionalGeneration
                video_llm = Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
            elif "Qwen2.5" in model_path or "Qwen2_5" in model_path:
                try:
                    from transformers import Qwen2_5_VLForConditionalGeneration
                    video_llm = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
                except ImportError:
                    from transformers import Qwen2VLForConditionalGeneration
                    video_llm = Qwen2VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
            elif "Qwen3" in model_path:
                from transformers import Qwen3VLForConditionalGeneration
                video_llm = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
            else:
                from transformers import Qwen2VLForConditionalGeneration
                video_llm = Qwen2VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)

            processor = AutoProcessor.from_pretrained(model_path)
            self.caption_model = video_llm
            self.caption_processor = processor
            self.processor = processor
            self.video_llm = video_llm

        logger.info(f"Caption model loaded: {model_name}")

    async def ensure_retrieval_index(self):
        """确保检索索引是最新的（在检索前调用）.

        优化: 优先 load 现有 dual_index 落盘文件 (bm25_index.pkl +
        hypergraph_embeddings.npz). 命中 ≥ 95% 节点就直接复用, 跳过 rebuild
        (每次 ~6 min OpenAI embedding 调用). 否则 rebuild + 立即 save.
        """
        if not self.hypergraph_builder.index_dirty:
            return
        try:
            self.dual_index.load(self.working_dir, self.hyper_config)
            n_emb = (
                len(self.dual_index._emb_index._embeddings.facts)
                + len(self.dual_index._emb_index._embeddings.episodes)
                + len(self.dual_index._emb_index._embeddings.topics)
            )
            n_nodes = (
                len(self.hypergraph_builder.hypergraph.facts)
                + len(self.hypergraph_builder.hypergraph.episodes)
                + len(self.hypergraph_builder.hypergraph.topics)
            )
            cov = n_emb / max(n_nodes, 1)
            # 也要 check BM25: 如果序列化时 rank_bm25 没装, _bm25 dict 里全是 None
            bm25_dict = getattr(self.dual_index._bm25, "_bm25", {}) or {}
            bm25_ok = any(v is not None for v in bm25_dict.values())
            if cov >= 0.95 and bm25_ok:
                logger.info(
                    f"[ensure_retrieval_index] LOADED cached dual_index "
                    f"(emb {n_emb}/{n_nodes}={cov:.0%}, bm25=ready), skip rebuild"
                )
                self.hypergraph_builder.mark_index_clean()
                return
            logger.info(
                f"[ensure_retrieval_index] cache stale "
                f"(emb {n_emb}/{n_nodes}={cov:.0%}, bm25_ok={bm25_ok}), do rebuild + save"
            )
        except Exception as e:
            logger.info(f"[ensure_retrieval_index] no usable cache ({e}), rebuild")

        await self.dual_index.rebuild(self.hypergraph_builder.hypergraph)
        try:
            self.dual_index.save(self.working_dir, self.hyper_config)
            logger.info(f"[ensure_retrieval_index] rebuilt + saved dual_index to {self.working_dir}")
        except Exception as e:
            logger.warning(f"[ensure_retrieval_index] dual_index.save failed (harmless): {e}")
        self.hypergraph_builder.mark_index_clean()

    async def retrieve(
        self,
        query: str,
        current_time_span: str = None,
        mode: str = "hierarchical",
        bm25_query: str = None,
    ) -> RetrievalResult:
        """层次检索入口

        Args:
            mode: "hierarchical" / "fact_only" / "episode_fact"
            bm25_query: 可选, fact 检索的 BM25 关键词 query; None 回退 query。
        """
        await self.ensure_retrieval_index()
        return await self.retriever.retrieve(query, current_time_span, mode=mode, bm25_query=bm25_query)

    def format_retrieval_for_llm(self, result: RetrievalResult) -> str:
        """格式化检索结果为 LLM 上下文"""
        return self.retriever.format_for_llm(result)

    def save_hypergraph(self):
        """保存超图和索引"""
        self.hypergraph_builder.save(self.working_dir)
        self.dual_index.save(self.working_dir, self.hyper_config)

    def _save_video_segments(self):
        """保存 video_segments 数据"""
        loop = always_get_an_event_loop()
        if hasattr(self.video_segments, '_data'):
            self.video_segments._data  # 触发保存
