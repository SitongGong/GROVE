"""
HyperVideo 配置类
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class HyperVideoConfig:
    """HyperVideo 系统配置"""

    # ---- Episode Segmenter ----
    # 最大 buffer 时长（秒），超过后强制生成 episode
    max_buffer_seconds: float = 120.0
    # 最小 buffer 帧数，积累到此数量后才开始语义边界检测
    min_buffer_frames: int = 5
    # 时间间隙阈值（秒），超过此值强制分割 episode
    gap_threshold_seconds: float = 60.0
    # 每 N 帧调用一次 LLM 判断边界（减少 LLM 调用频率，仅 frame 模式使用）
    boundary_check_every_n_frames: int = 3
    # 边界检测模式:
    #   "frame"         = 逐帧送入 segmenter, 每 N 帧 LLM probe 一次 (旧实现, 默认)
    #   "window"        = 每个 VLM caption window 完成后做 1 次 LLM 判断,
    #                     可返回 split_at_frame 指定窗口内的截停帧索引
    #   "window_binary" = 每个 VLM caption window 完成后做 1 次 LLM 判断,
    #                     只返回 2 选 1 (window 整体延续 or 整体开新 episode),
    #                     不让 LLM 做窗口内部切分 (避免同一窗口内帧同质化)
    boundary_detection_mode: str = "window"

    # ---- Caption 生成模式 ----
    # Caption 生成模式 (由 processing 脚本读取):
    #   "batch"     = 每 window_frames 帧一次 VLM 调用, 返回多帧 dense caption (默认)
    #   "per_frame" = 每帧一次独立 VLM 调用, 简化 prompt, 帧间无上下文
    caption_mode: str = "batch"

    # ---- Topic Aggregator ----
    # Topic 相似度阈值，低于此值创建新 topic
    topic_similarity_threshold: float = 0.75
    # 每个 topic 最多关联的 episode 数
    max_episodes_per_topic: int = 30

    # ---- Fact Extractor ----
    # 每个 episode 最多提取的 fact 数（上限；下限和每 5s 覆盖目标在 fact_extractor 常量里）
    max_facts_per_episode: int = 30

    # ---- LLM 鲁棒性 (llm_utils) ----
    # LLM 调用总尝试次数（含首次）
    llm_max_retries: int = 3
    # 指数退避基数（秒）
    llm_retry_backoff_base: float = 0.5
    # 是否启用 json_repair 兜底解析
    llm_json_repair_enabled: bool = True

    # ---- Topic 处理 ----
    # Topic 匹配分批阈值：topic 数超过此值时切块并行匹配
    topic_match_batch_size: int = 10
    # Topic 重合成时给出完整 summary 的最近 episode 数量（更旧的压成一行）
    topic_resynthesis_recent_full_count: int = 5
    # 每 N 次 topic 更新重算一次 coherence + role/weight
    role_reassignment_every_n: int = 3

    # ---- Fact 去重 ----
    # 是否启用后台异步 fact 去重
    fact_dedup_enabled: bool = True
    # 去重时对比的最近 episode 窗口
    fact_dedup_window_episodes: int = 3
    # 后台去重最大并发任务数
    fact_dedup_max_concurrent: int = 2

    # ---- 优化开关 ----
    # intra-episode 并行：topic 处理和 fact 抽取同时跑
    parallel_topic_fact_extraction: bool = True
    # 合并 fact 抽取 + role 分配为一次 LLM 调用
    merge_fact_extraction_and_roles: bool = True
    # 建图期跳过 topic 聚合 (只抽 fact)。默认 False 保持原行为。
    # 开启后每个 episode 不做 topic 匹配/重合成/role重算 (超长连续 topic 的
    # 超线性瓶颈)，fact 挂到一个占位 topic；topic 留到最后用
    # rebuild_topics_light 全局重建。drain 阶段可提速 3-5 倍。
    defer_topic_aggregation: bool = False

    # ---- V2 粒度控制 ----
    # 'per_frame'     = 旧实现：每帧独立 VLM 调用（最慢但帧质量最高）
    # 'window_batch'  = 旧实现：一次 VLM 出多帧 caption
    # 'per_window'    = V2：一次 VLM 同时输出 5 个 2s frame captions + 1 个 10s 整体 description
    caption_granularity: str = "per_window"

    # ---- V2 边界检测策略 ----
    # 'stream'        = V2：每来一个 10s chunk 就 LLM 判一次（descriptions + 最近 K
    #                   个 window 的 frame captions，保留稳定锚点抗镜头切换干扰）
    # 'frame'/'window'/'window_binary' = 旧实现（见 boundary_detection_mode）
    boundary_strategy: str = "stream"

    # V2 stream 边界判断时喂的历史 frame-level captions 覆盖的 window 数。
    # 给 LLM 保留最近 K 个 window 的帧级细节，用于识别跨视角的稳定锚点
    # （场地、服装、屏幕文字等）。K=3 约 30s 历史。设为 0 则退回到"仅 description"。
    boundary_recent_window_k: int = 3

    # ---- V2 summary 规模 ----
    # Episode summary 硬性句数范围
    episode_summary_min_sentences: int = 3
    episode_summary_max_sentences: int = 4
    # Topic summary 硬性句数范围
    topic_summary_min_sentences: int = 4
    topic_summary_max_sentences: int = 6

    # ---- V2 Fact 策略 ----
    # V2 路径下要求 fact.temporal 必填（缺失用 episode.start_seconds 兜底）
    fact_temporal_required: bool = True

    # ---- Visual Embedding (可选) ----
    # 总开关：关闭时不加载 ImageBind、不落 vdb 文件、不影响任何现有流程
    visual_embedding_enabled: bool = False
    # ImageBind huge 输出维度
    visual_embedding_dim: int = 1024
    # ImageBind 放在哪张 GPU；建议与 VLM 分卡避免抢显存
    visual_embedding_device: str = "cuda:0"
    # fp16 推理：显存减半 (~2.3GB)，精度损失可忽略
    visual_embedding_use_fp16: bool = True
    # 检索返回的 window 数
    visual_retrieval_top_k: int = 5
    # NanoVectorDB 文件命名空间：vdb_{namespace}.json
    visual_retrieval_namespace: str = "window_visual"

    # ---- Index ----
    # 超图嵌入传播权重 λ
    embedding_propagation_lambda: float = 0.5
    # 超边嵌入聚合方式
    hyperedge_aggregate_type: str = "weighted_mean"
    # 嵌入传播形式: "none" / "residual" (h+λ·agg) / "hypermem" (λ·h+(1-λ)·sib_mean)
    embedding_propagation_mode: str = "residual"
    # BM25 参数
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # ---- Retrieval ----
    # 各层检索的 top-k
    topic_top_k: int = 3
    episode_top_k: int = 5
    fact_top_k: int = 10
    # RRF 参数
    rrf_k: int = 60

    # ---- 推理 ----
    # 近期关键 facts 展示数量
    recent_facts_limit: int = 5

    # ---- 数据集场景路由 ----
    # "qa"         : 通用 QA 场景（StreamingBench / OVO-Bench / 第三人称视频），沿用现有 prompt 套件
    # "holoassist" : 第一人称工具操作场景（HoloAssist），切换为 tool-focused caption/summary/fact prompt
    # "egolife"    : 第一人称长期日常场景（EgoLife），启用积累事件抽取 + proactive 服务
    dataset_mode: str = "qa"

    # ---- Caption prompt profile ----
    # "qa"         : FRAME_CAPTION_WINDOW_V2 / V2_WITH_PRIOR (默认, 通用)
    # "holoassist" : FRAME_CAPTION_WINDOW_HOLOASSIST (手部/工具/工件细节, 第一人称可用)
    # "egolife"    : FRAME_CAPTION_WINDOW_EGOLIFE (日常生活/社交/消耗品/物品放置/设备状态, 第一人称)
    caption_prompt_profile: str = "qa"
    # Caption 窗口长度 (EgoLife 对齐源视频切片 30s, 其他保持 10s)
    caption_window_seconds: float = 10.0
    # Caption 抽帧间隔 (EgoLife 3s, 其他 2s)
    caption_frame_interval_sec: float = 2.0

    # ---- EgoLife 积累事件 ----
    # EgoLife 场景下是否在每个 episode 完成后并行抽取积累事件 (drink/sit/phone_use)
    egolife_accumulative_event_enabled: bool = True
    # session_gap 阈值: 相邻视频片段之间间隔超过此值视为"中断"
    egolife_session_gap_threshold_sec: float = 60.0

    # ---- HoloAssist task knowledge injection ----
    # 由 launcher 从 GT 文件读 taskType 后写入 (如 "setup camera"),
    # 让 fact LLM 在做错误检测时参考此任务的常见错误模式。
    holoassist_task_type: Optional[str] = None
    holoassist_task_error_hints: Optional[List[str]] = None

    # ---- Forward / Proactive question injection ----
    # forward 模式下 launcher 把视频对应的 user questions 注入这里,
    # fact_extractor / caption / episode summary 都会看到。
    # 格式: [{"qid": "Q1", "question": "..."}, ...]
    forward_questions: Optional[List[Dict[str, str]]] = None
    forward_viewpoint: str = "third_person"  # "third_person" | "first_person"

    # ---- 存储 ----
    # 超图 JSON 文件名
    hypergraph_filename: str = "hypergraph.json"
    # 超图嵌入文件名
    hypergraph_embeddings_filename: str = "hypergraph_embeddings.npz"
    # BM25 索引文件名
    bm25_index_filename: str = "bm25_index.pkl"
    # checkpoint 文件名
    checkpoint_filename: str = "hyper_streaming_checkpoint.json"
