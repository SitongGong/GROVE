"""
OVO-Bench 建图入口 — 使用 HyperVideoGraph 构建三层语义超图

对齐 HyperMem stage1 的流式边界检测模式：
  1. 按 interval_seconds 采样视频帧（每帧代表 [t_i, t_{i+1}] 这一小段）
  2. 用 HyperVideoGraph 自己的 VLM (caption_model) **逐窗口 K 帧**生成
     dense frame captions（key 为 "DAY1-HH:MM:SS-HH:MM:SS"）
  3. 把 dense_caption dict 送入 hypergraph_builder.process_window_caption:
     内部拆成一条条 FrameCaption → VideoEpisodeSegmenter 流式
     边界检测 → 命中边界则用 LLM 生成 Episode summary → 主题聚合
     → 事实提取 → 更新三层超图
  4. 视频处理完调用 flush() 把尾部 buffer 也 finalize
  5. 保存 hypergraph.json + 索引

本脚本与 eyewo_hyper_processing.py / egolife_hyper_retrieval.py 保持一致:
  - 完全基于 HyperVideoGraph (load_caption_model / hypergraph_builder),
    不使用 VideoGraphSeparated
  - 建图与推理检索 (ovobench_hyper_retrieval.py) 是分开的两个阶段
"""

import os
import sys
import argparse
import asyncio
import json
import logging
import time
import gc
from typing import List, Dict, Optional, Tuple
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from videorag._llm import (
    LLMConfig, openai_embedding, gpt_4o_mini_complete,
)
from videorag._utils import always_get_an_event_loop
from videorag.video_processing import sample_frames_by_interval
from videorag.ovobench_prompt import OVOBENCH_PROMPTS, OUTPUT_FORMAT

from hypervideo.hyper_video_graph import HyperVideoGraph
from hypervideo.config import HyperVideoConfig
from hypervideo.prompts.frame_caption_prompt import (
    FRAME_CAPTION_SINGLE_PROMPT,
    FRAME_CAPTION_WINDOW_DETAILED_PROMPT,
    FRAME_CAPTION_WINDOW_OVOBENCH_PROMPT,
    FRAME_CAPTION_WINDOW_FORWARD_EXO_PROMPT,
    FRAME_CAPTION_WINDOW_FORWARD_EGO_PROMPT,
)
from concurrent.futures import ThreadPoolExecutor

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
)
logger = logging.getLogger(__name__)


# ==================== LLM 配置 ====================

default_llm_config = LLMConfig(
    embedding_func_raw=openai_embedding,
    embedding_model_name="text-embedding-3-small",
    embedding_dim=1536,
    embedding_max_token_size=8192,
    embedding_batch_num=32,
    embedding_func_max_async=16,
    query_better_than_threshold=0.2,
    best_model_func_raw=gpt_4o_mini_complete,
    best_model_name="gpt-5-mini",
    best_model_max_token_size=32768,
    best_model_max_async=16,
    cheap_model_func_raw=gpt_4o_mini_complete,
    cheap_model_name="gpt-4.1-mini",
    cheap_model_max_token_size=32768,
    cheap_model_max_async=16,
)


# ==================== 工具函数 ====================

def clear_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def _seconds_to_hms(sec: float) -> str:
    sec = max(0, int(sec))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _timestamp_num_to_seconds(ts_num) -> float:
    """sample_frames_by_interval 在 time_span_info=None 时返回 HHMMSSCC 整数,
    解析回秒数。"""
    try:
        ts = int(ts_num)
    except (ValueError, TypeError):
        return float(ts_num) if ts_num else 0.0
    h = ts // 1_000_000
    m = (ts % 1_000_000) // 10_000
    s = (ts % 10_000) // 100
    cs = ts % 100
    return h * 3600 + m * 60 + s + cs / 100.0


def _safe_json_parse(text: str) -> Optional[dict]:
    """尝试把 VLM 输出解析成 dict, 失败返回 None"""
    if not text or not isinstance(text, str):
        return None
    s = text.strip()
    # 去掉 ```json ... ``` 外壳
    if s.startswith("```"):
        lines = s.split("\n")
        s = "\n".join(lines[1:-1]) if len(lines) > 2 else s
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # 尝试找第一个 {...} 块
        import re
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
        return None


# ==================== Caption 生成 (batch / per_frame) ====================

def _caption_window_batch(
    hyper_vg: HyperVideoGraph,
    window_b64: List[str],
    window_ranges: List[dict],
    caption_prompt: str,
    max_new_tokens: int,
    day_num: int,
) -> Optional[dict]:
    """批量模式: 一次 VLM 调用返回 K 帧 dense caption。

    兼容两种 frames key 格式:
      (a) 整数索引 "0" / "1" / ... — 旧版 OUTPUT_FORMAT
      (b) 时间戳范围 "DAYd-HH:MM:SS-HH:MM:SS" — 新版 OUTPUT_FORMAT
    """
    # 预先算每帧的期望时间戳 key, 供时间戳模式解析
    expected_ts_to_fi: Dict[str, int] = {}
    for fi in range(len(window_ranges)):
        f_start = _seconds_to_hms(_timestamp_num_to_seconds(window_ranges[fi]['start']))
        f_end = _seconds_to_hms(_timestamp_num_to_seconds(window_ranges[fi]['end']))
        expected_ts_to_fi[f"DAY{day_num}-{f_start}-{f_end}"] = fi

    def _key_to_fi(raw_key: str) -> Optional[int]:
        # 整数索引
        try:
            fi = int(raw_key)
            if 0 <= fi < len(window_ranges):
                return fi
        except (ValueError, TypeError):
            pass
        # 时间戳范围 key (DAYd-HH:MM:SS-HH:MM:SS)
        if not isinstance(raw_key, str):
            return None
        s = raw_key.strip()
        if s in expected_ts_to_fi:
            return expected_ts_to_fi[s]
        # 容错: 只匹配开头的 DAYd-HH:MM:SS 前缀
        import re as _re
        m = _re.match(r"\s*(DAY\d+-\d{2}:\d{2}:\d{2})", s)
        if m:
            prefix = m.group(1)
            for full_key, fi in expected_ts_to_fi.items():
                if full_key.startswith(prefix):
                    return fi
        return None

    for retry in range(3):
        try:
            caption_text = hyper_vg.mllm_response(
                hyper_vg.video_llm, hyper_vg.processor,
                caption_prompt, None,
                base64_frames=window_b64,
                max_new_tokens=max_new_tokens, has_image=True,
            )
            parsed = _safe_json_parse(caption_text)
            if not (isinstance(parsed, dict) and "frames" in parsed
                    and isinstance(parsed["frames"], dict)):
                logger.warning(f"  [Caption-batch] 格式不合法 retry {retry+1}/3")
                continue
            dense_caption = {}
            seen_fis = set()
            for raw_key, frame_caption in parsed["frames"].items():
                fi = _key_to_fi(raw_key)
                if fi is None or fi in seen_fis:
                    continue
                seen_fis.add(fi)
                f_start = _seconds_to_hms(_timestamp_num_to_seconds(window_ranges[fi]['start']))
                f_end = _seconds_to_hms(_timestamp_num_to_seconds(window_ranges[fi]['end']))
                dense_caption[f"DAY{day_num}-{f_start}-{f_end}"] = str(frame_caption)
            if not dense_caption:
                logger.warning(f"  [Caption-batch] 解析后 dense_caption 为空 retry {retry+1}/3")
                continue
            return {
                "dense_caption": dense_caption,
                "description": str(parsed.get("caption", "")),
            }
        except Exception as e:
            logger.error(f"  [Caption-batch] 失败 retry {retry+1}/3: {e}")
            continue
    return None


def _caption_single_frame(
    hyper_vg: HyperVideoGraph,
    frame_b64: str,
    max_new_tokens: int,
) -> Optional[str]:
    """单帧模式: 对一帧独立调用 VLM, 返回该帧 caption 文本。"""
    for retry in range(3):
        try:
            resp = hyper_vg.mllm_response(
                hyper_vg.video_llm, hyper_vg.processor,
                FRAME_CAPTION_SINGLE_PROMPT, None,
                base64_frames=[frame_b64],
                max_new_tokens=max_new_tokens, has_image=True,
            )
            parsed = _safe_json_parse(resp)
            if isinstance(parsed, dict) and "caption" in parsed:
                return str(parsed["caption"])
            if isinstance(resp, str) and resp.strip():
                return resp.strip()
        except Exception as e:
            logger.warning(f"  [Caption-single] 失败 retry {retry+1}/3: {e}")
    return None


def _caption_window_per_frame(
    hyper_vg: HyperVideoGraph,
    window_b64: List[str],
    window_ranges: List[dict],
    max_new_tokens: int,
    day_num: int,
    concurrency: int = 5,
) -> Optional[dict]:
    """逐帧独立 caption, N 帧并发。返回与 batch 模式兼容的 caption_dict。"""
    if not window_b64:
        return None
    dense_caption: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(concurrency, len(window_b64))) as pool:
        futures = {
            pool.submit(_caption_single_frame, hyper_vg, fb, max_new_tokens): i
            for i, fb in enumerate(window_b64)
        }
        results: Dict[int, Optional[str]] = {}
        for fut in futures:
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                logger.error(f"  [Caption-per_frame] frame {i} 失败: {e}")
                results[i] = None

    for i, caption_text in results.items():
        if not caption_text:
            continue
        f_start = _seconds_to_hms(_timestamp_num_to_seconds(window_ranges[i]['start']))
        f_end = _seconds_to_hms(_timestamp_num_to_seconds(window_ranges[i]['end']))
        dense_caption[f"DAY{day_num}-{f_start}-{f_end}"] = caption_text

    if not dense_caption:
        return None
    return {"dense_caption": dense_caption, "description": ""}


# ==================== 流式建图核心 ====================

def run_streaming_hyper_construction(
    hyper_vg: HyperVideoGraph,
    video_path: str,
    question_with_option: str = "",
    interval_seconds: float = 2.0,
    window_frames: int = 5,
    max_new_tokens: int = 2048,
    day_num: int = 1,
    caption_prompt_template: str = None,
    frame_captions_out_path: Optional[str] = None,
    caption_mode: str = "batch",
    per_frame_concurrency: int = 5,
    max_seconds: Optional[float] = None,
    min_seconds: Optional[float] = None,
):
    """流式建图：
      - 以 interval_seconds 采样所有帧
      - 每 window_frames 帧做一次 VLM 调用, 得到每帧的 caption
      - 打包成 dense_caption dict → process_window_caption (内部逐帧送 segmenter)

    这不是一次性 load 全部帧, 而是每批 window_frames 帧流式处理。
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    loop = always_get_an_event_loop()

    # 1. 视频采样（middle-of-interval 采样, OVO-Bench 无 time_span_info）
    # max_seconds: StreamingBench / OVO-Bench 早停, 只采样 [0, max_seconds] 内的帧, 避免泄漏未来
    # min_seconds: ESTP / ProAssist 等 clip 协议下跳过 [0, clip_start] 段, 只采样 [clip_start, max_seconds]
    if max_seconds is not None or min_seconds is not None:
        min_str = f"{min_seconds:.0f}s" if min_seconds else "0"
        max_str = f"{max_seconds:.0f}s" if max_seconds else "full"
        logger.info(
            f"  [Sample] 视频={os.path.basename(video_path)}, "
            f"interval={interval_seconds}s, "
            f"clip=[{min_str}, {max_str}]"
        )
    else:
        logger.info(f"  [Sample] 视频={os.path.basename(video_path)}, interval={interval_seconds}s")
    base64_frames, _, time_ranges = sample_frames_by_interval(
        video_path,
        interval_seconds=interval_seconds,
        output_format='base64',
        time_span_info=None,
        max_seconds=max_seconds,
        min_seconds=min_seconds,
    )
    n_frames = len(base64_frames)
    logger.info(f"  [Sample] 共采样 {n_frames} 帧")
    if n_frames == 0:
        logger.warning("  没有可用帧, 跳过")
        return

    # 2. caption prompt template (仅 batch 模式使用; per_frame 模式内部有简化 prompt)
    # 默认使用 FRAME_CAPTION_WINDOW_OVOBENCH_PROMPT — 兼顾第一/第三人称, 含时间占位符。
    # 每个 window 在循环里独立 format (传入该 window 的绝对时间), 不能在循环外 format。
    # 外部显式传入 caption_prompt_template 时仍可覆盖, 自定义模板需要包含相同的占位符
    # 才能正确接收时间信息。
    if caption_mode == "batch":
        caption_template = caption_prompt_template if caption_prompt_template is not None \
            else FRAME_CAPTION_WINDOW_OVOBENCH_PROMPT
    else:
        caption_template = None

    # 收集所有 frame captions + window descriptions, 供 retrieval 脚本使用
    all_frame_captions: List[dict] = []     # [{time_span, caption}, ...]
    window_descriptions: List[dict] = []    # [{time_span, description}, ...]

    # 3. 分批滑过所有帧
    n_windows = (n_frames + window_frames - 1) // window_frames
    for w_idx in range(n_windows):
        s = w_idx * window_frames
        e = min(s + window_frames, n_frames)
        window_frames_b64 = base64_frames[s:e]
        window_ranges = time_ranges[s:e]

        win_start_sec = _timestamp_num_to_seconds(window_ranges[0]['start'])
        win_end_sec = _timestamp_num_to_seconds(window_ranges[-1]['end'])
        # OVO-Bench 里这些 start/end 是以秒为单位（HHMMSSCC 格式仅在 time_span_info 存在时使用）
        # sample_frames_by_interval 在 time_span_info=None 时 _seconds_to_timestamp_number
        # 会退化成秒数, 所以 win_start_sec/win_end_sec 已经是秒数
        win_time_span = (
            f"{day_num}-{_seconds_to_hms(win_start_sec)}-{_seconds_to_hms(win_end_sec)}"
        )

        # ---- 3.1 按 caption_mode 分派 VLM 调用 ----
        t0 = time.time()
        if caption_mode == "per_frame":
            caption_dict = _caption_window_per_frame(
                hyper_vg=hyper_vg,
                window_b64=window_frames_b64,
                window_ranges=window_ranges,
                max_new_tokens=max_new_tokens,
                day_num=day_num,
                concurrency=per_frame_concurrency,
            )
        else:
            # 把当前 window 的绝对时间 + 帧间隔等信息填入 prompt 模板
            # (与 holoassist 一致, 避免 VLM 不知道当前 window 的时间范围)
            n_w_frames = len(window_frames_b64)
            window_seconds = max(
                int(round(win_end_sec - win_start_sec)),
                int(interval_seconds) * n_w_frames,
            )
            abs_start = f"DAY{day_num}-{_seconds_to_hms(win_start_sec)}"
            abs_end = f"DAY{day_num}-{_seconds_to_hms(win_end_sec)}"
            first_ts_example = f"DAY{day_num}-{_seconds_to_hms(_timestamp_num_to_seconds(window_ranges[0]['start']))}"
            last_ts_example = f"DAY{day_num}-{_seconds_to_hms(_timestamp_num_to_seconds(window_ranges[-1]['start']))}"
            try:
                caption_prompt_filled = caption_template.format(
                    output_format=OUTPUT_FORMAT,
                    num_frames=n_w_frames,
                    interval_sec=int(interval_seconds),
                    window_seconds=window_seconds,
                    abs_start=abs_start,
                    abs_end=abs_end,
                    first_ts_example=first_ts_example,
                    last_ts_example=last_ts_example,
                )
            except KeyError as e:
                logger.warning(f"  [Caption] 模板缺占位符 {e}, fallback 仅填 output_format")
                caption_prompt_filled = caption_template.format(output_format=OUTPUT_FORMAT)
            caption_dict = _caption_window_batch(
                hyper_vg=hyper_vg,
                window_b64=window_frames_b64,
                window_ranges=window_ranges,
                caption_prompt=caption_prompt_filled,
                max_new_tokens=max_new_tokens,
                day_num=day_num,
            )
        dt = time.time() - t0

        if not caption_dict:
            logger.error(f"  [Caption] window {w_idx+1}/{n_windows} 最终失败, 跳过")
            continue

        logger.info(
            f"  [Caption-{caption_mode}] window {w_idx+1}/{n_windows} "
            f"({win_time_span}) {len(window_frames_b64)} 帧, "
            f"{len(caption_dict['dense_caption'])} captions, 耗时 {dt:.1f}s"
        )

        # ---- 3.2 记录 frame captions + window description ----
        for fk, fv in caption_dict["dense_caption"].items():
            all_frame_captions.append({"time_span": fk, "caption": fv})
        window_descriptions.append({
            "time_span": win_time_span,
            "description": caption_dict["description"],
        })

        # ---- 3.3 流式送入超图 builder (V2 路径, 与 egolife/holoassist 一致) ----
        try:
            loop.run_until_complete(
                hyper_vg.hypergraph_builder.process_window_caption_v2(
                    caption_dict=caption_dict,
                    time_span=win_time_span,
                    day_num=day_num,
                )
            )
        except Exception as e:
            logger.error(f"  [Hyper] window {w_idx+1}/{n_windows} process_window_caption_v2 失败: {e}")
            continue

        # ---- 3.4 Visual embedding: 复用 window_frames_b64 过 ImageBind ----
        try:
            hyper_vg.hypergraph_builder.index_window_visual(win_time_span, window_frames_b64)
        except Exception as e:
            logger.warning(f"  [Visual] window {w_idx+1}/{n_windows} 索引失败: {e}")

        if (w_idx + 1) % 10 == 0:
            stats = hyper_vg.hypergraph_builder.hypergraph.get_stats()
            logger.info(f"  [Progress] {w_idx+1}/{n_windows} windows, stats={stats}")

    # 4. flush 尾部 buffer
    try:
        loop.run_until_complete(hyper_vg.hypergraph_builder.flush())
    except Exception as e:
        logger.error(f"  Flush buffer 失败: {e}")

    # 5. 保存
    try:
        hyper_vg.save_hypergraph()
    except Exception as e:
        logger.error(f"  保存超图失败: {e}")

    # 5.1 保存 frame captions + window descriptions 供 retrieval 使用
    if frame_captions_out_path:
        try:
            with open(frame_captions_out_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "frame_captions": all_frame_captions,
                    "window_descriptions": window_descriptions,
                    "interval_seconds": interval_seconds,
                    "window_frames": window_frames,
                    "day_num": day_num,
                }, f, ensure_ascii=False, indent=2)
            logger.info(f"  [Save] frame_captions.json -> {frame_captions_out_path}")
        except Exception as e:
            logger.error(f"  保存 frame_captions 失败: {e}")

    stats = hyper_vg.hypergraph_builder.hypergraph.get_stats()
    logger.info(f"  [Done] 超图构建完成, stats={stats}")


# ==================== Forward 数据集 question 标准化 ====================

def build_forward_questions(video_data: dict) -> Tuple[List[Dict[str, str]], str]:
    """把不同 forward 数据集的样本转成统一的 questions 列表 + viewpoint。

    支持:
      - OVO Forward CRR: 单 question, 第三人称
      - OVO Forward SSR: 多 step → 每个 step 转成一个"is current step X" question
      - OVO Forward REC: 单 activity → "how many times has X occurred?"
      - StreamingBench Proactive Output: question 描述触发条件
      - ESTP-Bench: 单 question, 第一人称

    Returns:
        (questions_list, viewpoint)
        questions_list: [{"qid":"Q1","question":"..."}, ...]
        viewpoint: "third_person" | "first_person"
    """
    task = video_data.get('task') or video_data.get('Task Type', '') or ''
    questions = []

    # ---- OVO Forward CRR ----
    if task == 'CRR':
        q = video_data.get('question', '')
        if q:
            questions.append({"qid": "Q1", "question": q})
        return questions, "third_person"

    # ---- OVO Forward SSR (tutorial step recognition) ----
    if task == 'SSR':
        tutorial = video_data.get('tutorial', '')
        steps = video_data.get('all_steps', []) or []
        # 单个总问题
        steps_str = "; ".join(f"({i+1}) {s}" for i, s in enumerate(steps))
        q = (
            f"In the tutorial '{tutorial}', the steps are: {steps_str}. "
            f"At any moment, identify which step is currently being performed, "
            f"or 'none' if between steps."
        )
        questions.append({"qid": "Q1", "question": q})
        return questions, "third_person"

    # ---- OVO Forward REC (repeat count) ----
    if task == 'REC':
        activity = video_data.get('activity', '')
        q = f"How many times has the activity '{activity}' been completed so far?"
        questions.append({"qid": "Q1", "question": q})
        return questions, "third_person"

    # ---- StreamingBench Proactive Output ----
    # csv 行已转成 dict (调用方负责), 字段: question, ground_truth_output
    if task in ('Proactive Output', 'Active Output'):
        q = video_data.get('question', '')
        if q:
            questions.append({"qid": "Q1", "question": q})
        return questions, "third_person"

    # ---- ESTP-Bench ----
    if task == 'estp' or task.strip() == 'Object Recognition' or task.startswith(' ') or 'estp_qid' in video_data:
        q = video_data.get('question', '')
        if q:
            questions.append({"qid": "Q1", "question": q})
        return questions, "first_person"

    # ---- EgoSchema (first-person, MCQ 5 choices) ----
    if task == 'egoschema':
        q = video_data.get('question', '')
        opts = video_data.get('options', []) or []
        if q:
            # 把选项也注入 question 文本, 让 caption / fact 能关注 5 个选项相关的视觉证据
            options_str = " | ".join(f"({chr(65+i)}) {o}" for i, o in enumerate(opts))
            q_full = f"{q}  Options: {options_str}"
            questions.append({"qid": "Q1", "question": q_full})
        return questions, "first_person"

    # ---- ProAssist (first-person, dialog-based task guidance) ----
    if task == 'proassist':
        # task_goal + knowledge 注入到 caption/fact, 加上 user 对话; 这样 VLM 关注 step 进度
        goal = (video_data.get('task_goal', '') or '').strip()
        kg = (video_data.get('task_knowledge', '') or '').strip()
        umsgs = video_data.get('user_messages', []) or []
        user_block = "; ".join(u.get('content', '') for u in umsgs)
        parts = []
        if goal:
            parts.append(f"User goal: {goal}")
        if kg:
            parts.append(f"Step knowledge:\n{kg}")
        if user_block:
            parts.append(f"User utterances: {user_block}")
        parts.append(
            "Capture step boundaries (which step is starting / completing / being skipped), "
            "errors, missing tools, and moments where proactive guidance is needed."
        )
        q = "\n".join(parts) if parts else (video_data.get('question', '') or '')
        if q:
            questions.append({"qid": "Q1", "question": q})
        return questions, "first_person"

    # ---- StreamingBench Sequential QA (third-person, MCQ 4 choices, multi-question per sample) ----
    if task == 'streamingbench_sequential':
        qs_list = video_data.get('questions_list', []) or []
        for i, q in enumerate(qs_list):
            opts = q.get('options', []) or []
            opts_str = " | ".join(f"({chr(65+j)}) {o}" for j, o in enumerate(opts))
            q_full = f"[@ {q.get('time_stamp', '')}] {q.get('question', '')}  Options: {opts_str}"
            questions.append({"qid": f"Q{i+1}", "question": q_full})
        if not questions and video_data.get('question'):
            questions.append({"qid": "Q1", "question": video_data['question']})
        return questions, "third_person"

    # ---- StreamingBench Contextual_Understanding (third-person, Misleading + Anomaly MCQ) ----
    if task == 'streamingbench_contextual':
        # 2026-07-17 合规修正: ctx 的题目在视频中途 time_stamp 才提出, 建图覆盖全程,
        # 把问题+选项注入建图=时间穿越(旧图 streamingbench_ctx_hyper 即此建法, 已判废弃)。
        # 改为无问题建图; 只保留与题目无关的通用细节提示(anomaly/misleading 是子集固有属性,
        # 不含任何具体题目信息, 属于"场景类型"级别的引导)。
        questions.append({"qid": "Q0", "question": (
            "Describe events carefully. Pay attention to subtle visual details, anomalies, "
            "and any cues that contradict a naive interpretation of the scene.")})
        return questions, "third_person"

    # ---- StreamingBench JSON-based (video-aggregated, OVO-Bench Forward 风格) ----
    # 同 sample_N 视频里所有 question 共享一张 hypergraph;
    # 每 q 自带 time_stamp_sec (全片绝对秒), 推理时按 q.time_stamp_sec 截断 hypergraph.
    if task == 'streamingbench_sqa':
        qs_list = video_data.get('questions_list', []) or []
        for q in qs_list:
            opts = q.get('options', []) or []
            opts_str = " | ".join(f"({chr(65+j)}) {o}" for j, o in enumerate(opts))
            q_full = f"[@ {q.get('time_stamp', '')}] {q.get('question', '')}  Options: {opts_str}"
            questions.append({"qid": q["qid"], "question": q_full})
        return questions, "third_person"

    if task == 'streamingbench_proactive':
        # 2026-07-17 合规修正: ①GT 输出绝不注入建图(旧版曾注入 ground_truth_output,
        # 违反"不以任何形式泄露答案"红线, 已删——幸而该模式从未跑过建图);
        # ②Proactive 的问题在视频中途 ask_t 才提出, 建图覆盖全程, 带问题=时间穿越,
        # 故问题本身也不注入 —— 走通用无问题建图(空 questions 列表)。
        return [], "third_person"

    if task in ('streamingbench_contextual_mcu', 'streamingbench_contextual_acu'):
        is_mcu = task.endswith('_mcu')
        hint = (
            "Pay attention to easily-missed visual details (counts, colors, suits, positions); avoid being misled by salient but partial cues."
            if is_mcu
            else "Pay attention to subtle visual details, anomalies, and any cues that contradict naive interpretation."
        )
        qs_list = video_data.get('questions_list', []) or []
        for q in qs_list:
            opts = q.get('options', []) or []
            # omni MCU/ACU options 已带 'A. ' 前缀, 直接拼; SQA options 没前缀, 加 (A)/(B)/..
            if opts and isinstance(opts[0], str) and opts[0][:2] in ("A.", "B.", "C.", "D."):
                opts_str = " | ".join(opts)
            else:
                opts_str = " | ".join(f"({chr(65+j)}) {o}" for j, o in enumerate(opts))
            q_full = (
                f"[@ {q.get('time_stamp', '')}] {q.get('question', '')}  Options: {opts_str}\n"
                f"  Hint: {hint}"
            )
            questions.append({"qid": q["qid"], "question": q_full})
        return questions, "third_person"

    # ---- 兜底：通用 question 字段 ----
    q = video_data.get('question', '')
    if q:
        questions.append({"qid": "Q1", "question": q})
    return questions, video_data.get('viewpoint', 'third_person')


# ==================== 单样本处理 ====================

def process_one_video(video_data: dict, hyper_vg: HyperVideoGraph, args):
    """对一条 forward 样本完成建图。

    假设 hyper_vg 已 load_caption_model, 复用同一个 VLM（每条样本换 working_dir）。
    """
    video_id = video_data['id']
    working_dir = (
        f"{args.save_root}/{args.datasets_type}/{video_id}_{args.caption_model_name}"
    )
    hypergraph_path = os.path.join(working_dir, "hypergraph.json")

    if os.path.exists(hypergraph_path):
        logger.info(f"跳过 id={video_id}（hypergraph.json 已存在）")
        return False

    # loader 已经把绝对路径填到 video_path, 兼容旧式 video 字段
    video_path = video_data.get('video_path') or ''
    if not os.path.exists(video_path):
        # 兜底: 拼 args.video_path / video_id.mp4
        candidate = os.path.join(args.video_path, f"{video_id}.mp4")
        if os.path.exists(candidate):
            video_path = candidate
        else:
            rel = video_data.get('video', '')
            if rel:
                video_path = os.path.join(args.video_path, rel)
    if not os.path.exists(video_path):
        logger.error(f"  视频不存在: {video_path}")
        return False

    # ---- 注入 forward questions 到 cfg, 再 reset working_dir ----
    forward_qs, viewpoint = build_forward_questions(video_data)
    if not forward_qs:
        logger.warning(f"  id={video_id} 无 forward questions, 跳过")
        return False
    hyper_vg.hyper_config.forward_questions = forward_qs
    hyper_vg.hyper_config.forward_viewpoint = viewpoint
    logger.info(f"  forward questions: {forward_qs}, viewpoint={viewpoint}")

    # 重定向 hyper_vg 到当前样本 working_dir（重新初始化 storages + builder）
    # builder 在 _reset 时重建, 会读 cfg.forward_questions 注入 fact_extractor
    os.makedirs(working_dir, exist_ok=True)
    _reset_hyper_vg_working_dir(hyper_vg, working_dir)

    # caption prompt 拼 question 段
    qb_lines = [f"  [{q['qid']}] {q['question']}" for q in forward_qs]
    questions_block = "\n".join(qb_lines)
    if viewpoint == "first_person":
        caption_template = FRAME_CAPTION_WINDOW_FORWARD_EGO_PROMPT
    else:
        caption_template = FRAME_CAPTION_WINDOW_FORWARD_EXO_PROMPT
    # 把 questions_block 预先填进去 (其余 {abs_start} 等占位符在 inner loop 才 format)
    # 用 partial 替换技巧: 通过两次 format 不可行 (其它 {} 会报错)
    # 直接把 caption_template 字符串里的 {questions_block} 替换掉
    caption_template_filled_q = caption_template.replace(
        "{questions_block}", questions_block
    )

    q_with_opts = forward_qs[0]['question']
    if video_data.get('options'):
        q_with_opts += " Options: " + ", ".join(video_data['options'])

    # StreamingBench JSON loaders 把 max_ts 放在 video_data['cut_end_sec'];
    # 其它数据集 (OVO-Bench / EgoSchema) 没有这个字段, 走全片
    max_seconds_arg = video_data.get("cut_end_sec")
    # ESTP/ProAssist clip 协议: 跳过 [0, clip_start] 段
    min_seconds_arg = video_data.get("clip_start_time")
    try:
        run_streaming_hyper_construction(
            hyper_vg=hyper_vg,
            video_path=video_path,
            question_with_option=q_with_opts,
            interval_seconds=args.interval_seconds,
            window_frames=args.window_frames,
            max_new_tokens=args.max_new_tokens,
            day_num=1,
            frame_captions_out_path=os.path.join(working_dir, "frame_captions.json"),
            caption_mode=args.caption_mode,
            per_frame_concurrency=args.per_frame_concurrency,
            caption_prompt_template=caption_template_filled_q,
            max_seconds=max_seconds_arg,
            min_seconds=min_seconds_arg,
        )
        return True
    except Exception as e:
        logger.error(f"  建图失败 id={video_id}: {e}")
        return False
    finally:
        clear_gpu_memory()


def _reset_hyper_vg_working_dir(hyper_vg: HyperVideoGraph, new_working_dir: str):
    """把 hyper_vg 的 working_dir 指向新样本目录, 重置超图/索引/存储,
    但保留已加载的 caption_model, 以便批处理复用 VLM 权重。
    """
    from dataclasses import asdict
    from functools import partial
    from videorag._storage import JsonKVStorage, NanoVectorDBVideoSegmentStorage
    from videorag._utils import limit_async_func_call, wrap_embedding_func_with_attrs
    from hypervideo.structure import VideoHypergraph
    from hypervideo.extractors.hypergraph_builder import VideoHypergraphBuilder
    from hypervideo.index.dual_index import DualIndex
    from hypervideo.retrieval.hierarchical_retriever import HierarchicalRetriever

    hyper_vg.working_dir = new_working_dir
    os.makedirs(new_working_dir, exist_ok=True)

    # KV / VDB 等按新路径重建
    hyper_vg.video_segments = hyper_vg.key_string_value_json_storage_cls(
        namespace="video_segments", global_config=asdict(hyper_vg)
    )
    if hyper_vg.enable_llm_cache:
        hyper_vg.llm_response_cache = hyper_vg.key_string_value_json_storage_cls(
            namespace="llm_response_cache", global_config=asdict(hyper_vg)
        )
    hyper_vg.video_segment_feature_vdb = hyper_vg.vs_vector_db_storage_cls(
        namespace="video_segment_feature",
        global_config=asdict(hyper_vg),
        embedding_func=None,
    )

    # 重置超图 builder / dual_index / retriever
    async def _llm_wrapper(prompt: str) -> str:
        return await hyper_vg.llm.cheap_model_func(prompt)

    hyper_vg.hypergraph_builder = VideoHypergraphBuilder(
        llm_func=_llm_wrapper,
        embedding_func=hyper_vg.embedding_func,
        config=hyper_vg.hyper_config,
        working_dir=hyper_vg.working_dir,
    )
    hyper_vg.dual_index = DualIndex(
        embedding_func=hyper_vg.embedding_func,
        config=hyper_vg.hyper_config,
    )
    hyper_vg.retriever = HierarchicalRetriever(
        hypergraph=hyper_vg.hypergraph_builder.hypergraph,
        dual_index=hyper_vg.dual_index,
        config=hyper_vg.hyper_config,
    )
    # 若当前 working_dir 已有 hypergraph.json（部分中断样本）可加载
    hyper_vg.hypergraph_builder.load(new_working_dir)


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(
        description="OVO-Bench HyperVideo 建图（HyperMem 风格: 流式帧 caption + 边界检测）"
    )
    parser.add_argument(
        "--data_path", type=str,
        default="${DATA_ROOT}/ovo-bench/data/ovo_bench_new.json",
    )
    parser.add_argument(
        "--video_path", type=str,
        default="${DATA_ROOT}/OVO-Bench/chunked_videos",
    )
    parser.add_argument(
        "--save_root", type=str,
        default="${GROVE_WORK}/all_results",
    )
    parser.add_argument(
        "--caption_model_name", type=str, default="qwen_api",
        help="HyperVideoGraph.load_caption_model 接受的模型名 (可选: qwen_api)",
    )
    parser.add_argument(
        "--qwen_api_model", type=str, default="qwen-vl-max",
        help="caption_model_name=qwen_api 时的 DashScope 模型名",
    )
    parser.add_argument(
        "--qwen_api_key", type=str,
        default="",
        help="DashScope API key",
    )
    parser.add_argument("--datasets_type", type=str, default="ovobench_forward_hyper")
    parser.add_argument("--cuda", type=str, default="0")
    parser.add_argument(
        "--interval_seconds", type=float, default=2.0,
        help="帧采样间隔（秒）",
    )
    parser.add_argument(
        "--window_frames", type=int, default=5,
        help="每次 VLM 调用处理的帧数（影响 caption 并发粒度）",
    )
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument(
        "--caption_mode", type=str, default="batch",
        choices=["batch", "per_frame"],
        help="caption 生成模式: batch=每 window 一次 VLM 调用 (默认); "
             "per_frame=每帧独立调用 (简化 prompt + 并发)",
    )
    parser.add_argument(
        "--per_frame_concurrency", type=int, default=5,
        help="caption_mode=per_frame 时的线程池并发度",
    )
    parser.add_argument(
        "--boundary_detection_mode", type=str, default="window",
        choices=["frame", "window", "window_binary"],
        help="边界检测模式: frame=逐帧 probe; window=window + split_at_frame; "
             "window_binary=window 2选1 (方案 A)",
    )
    parser.add_argument(
        '--only_ids', type=str, default=None,
        help="仅处理指定 id, 逗号分隔",
    )
    parser.add_argument(
        '--task_filter', type=str, default=None,
        help="只跑指定 task 类型, 逗号分隔. ovo_forward 默认 CRR,SSR,REC, 其他数据集默认无过滤",
    )
    parser.add_argument(
        "--dataset", type=str, default="streamingbench_sqa_json",
        choices=[
            "ovo_forward", "streamingbench_proactive", "estp", "egoschema",
            "streamingbench_sequential", "streamingbench_contextual", "proassist",
            # JSON-based (官方协议: 按 time 切 segment)
            "streamingbench_sqa_json", "streamingbench_proactive_json",
            "streamingbench_contextual_json",
        ],
        help="选择数据集 loader; 不同数据集 question / video_path 提取规则不同",
    )
    parser.add_argument(
        "--proactive_dir", type=str,
        default="${DATA_ROOT}/StreamingBench/Proactive_Output",
        help="streamingbench_proactive 模式下 sample_N 的根目录",
    )
    parser.add_argument(
        "--estp_video_dir", type=str,
        default="${DATA_ROOT}/ESTP-IT/ESTP-Bench/full_scale_2fps_max384",
        help="estp 模式下视频根目录",
    )
    parser.add_argument(
        "--egoschema_video_dir", type=str,
        default="${DATA_ROOT}/GST_EGOSCHEMA/videos",
        help="egoschema 视频根目录",
    )
    parser.add_argument(
        "--proassist_data", type=str,
        default="${DATA_ROOT}/ProAssist/processed_data/ego4d/prepared/dialog-klg_test_L0_I1.jsonl",
    )
    parser.add_argument(
        "--proassist_video_root", type=str,
        default="${DATA_ROOT}/ESTP-IT/ESTP-Bench/full_scale_2fps_max384",
    )
    parser.add_argument(
        "--streaming_seq_csv", type=str,
        default="${DATA_ROOT}/StreamingBench/StreamingBench/Sequential_Question_Answering.csv",
    )
    parser.add_argument(
        "--streaming_seq_video_root", type=str,
        default="${DATA_ROOT}/StreamingBench/Sequential_Question_Answering",
    )
    parser.add_argument(
        "--streaming_ctx_csv", type=str,
        default="${DATA_ROOT}/StreamingBench/StreamingBench/Contextual_Understanding.csv",
    )
    parser.add_argument(
        "--streaming_ctx_misleading_root", type=str,
        default="${DATA_ROOT}/StreamingBench/Misleading_Context_Understanding",
    )
    parser.add_argument(
        "--streaming_ctx_anomaly_root", type=str,
        default="${DATA_ROOT}/StreamingBench/Anomaly_Context_Understanding",
    )
    parser.add_argument(
        "--openai_api_key", type=str,
        default="",
    )
    parser.add_argument(
        "--google_api_key", type=str,
        default="AIzaSyCOzZCneNLi8Aoj4odDSHuZskan2Pa1fVE",
    )
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda
    os.environ["OPENAI_API_KEY"] = args.openai_api_key
    os.environ["GOOGLE_API_KEY"] = args.google_api_key

    # 加载数据 (根据 --dataset 选 loader)
    from hypervideo.forward_dataset_loaders import (
        load_ovo_forward,
        load_streamingbench_proactive,
        load_streamingbench_sequential,
        load_streamingbench_contextual,
        load_streamingbench_sqa_json,
        load_streamingbench_proactive_json,
        load_streamingbench_contextual_json,
        load_estp_bench,
        load_egoschema,
        load_proassist,
    )
    if args.dataset == "ovo_forward":
        all_data = load_ovo_forward(
            data_path=args.data_path,
            video_dir=args.video_path,
            task_filter=(args.task_filter.split(",") if args.task_filter else None),
        )
    elif args.dataset == "streamingbench_proactive":
        all_data = load_streamingbench_proactive(
            proactive_dir=args.proactive_dir,
        )
    elif args.dataset == "streamingbench_sequential":
        all_data = load_streamingbench_sequential(
            csv_path=args.streaming_seq_csv,
            video_root=args.streaming_seq_video_root,
        )
    elif args.dataset == "streamingbench_contextual":
        all_data = load_streamingbench_contextual(
            csv_path=args.streaming_ctx_csv,
            misleading_root=args.streaming_ctx_misleading_root,
            anomaly_root=args.streaming_ctx_anomaly_root,
        )
    elif args.dataset == "estp":
        all_data = load_estp_bench(
            data_path=args.data_path,
            video_dir=args.estp_video_dir,
        )
    elif args.dataset == "egoschema":
        all_data = load_egoschema(
            video_dir=args.egoschema_video_dir,
        )
    elif args.dataset == "proassist":
        all_data = load_proassist(
            data_path=args.proassist_data,
            video_root=args.proassist_video_root,
        )
    elif args.dataset == "streamingbench_sqa_json":
        all_data = load_streamingbench_sqa_json()
    elif args.dataset == "streamingbench_proactive_json":
        all_data = load_streamingbench_proactive_json()
    elif args.dataset == "streamingbench_contextual_json":
        all_data = load_streamingbench_contextual_json()
    else:
        raise ValueError(f"未知 dataset: {args.dataset}")

    logger.info(f"共加载 {len(all_data)} 条样本 (dataset={args.dataset})")

    if args.only_ids:
        wanted = {s.strip() for s in args.only_ids.split(',') if s.strip()}
        all_data = [x for x in all_data if str(x['id']) in wanted]
        logger.info(f"按 --only_ids 过滤后剩余 {len(all_data)} 条")

    if args.task_filter and args.dataset != "ovo_forward":
        # ovo_forward 已经在 loader 内做了 task_filter, 其它数据集再过一次
        wanted_tasks = {t.strip() for t in args.task_filter.split(',') if t.strip()}
        all_data = [x for x in all_data if (x.get('task') in wanted_tasks)]
        logger.info(f"按 --task_filter={wanted_tasks} 过滤后剩余 {len(all_data)} 条")

    # 过滤已完成
    unprocessed = []
    for item in all_data:
        hg_path = os.path.join(
            args.save_root,
            args.datasets_type,
            f"{item['id']}_{args.caption_model_name}",
            "hypergraph.json",
        )
        if not os.path.exists(hg_path):
            unprocessed.append(item)
    skipped = len(all_data) - len(unprocessed)
    if skipped > 0:
        logger.info(f"跳过已完成 {skipped} 条, 剩余 {len(unprocessed)} 条")
    if not unprocessed:
        logger.info("全部已处理完毕")
        return

    # 初始化 HyperVideoGraph + caption model（一次 load, 多样本复用）
    init_working_dir = os.path.join(
        args.save_root, args.datasets_type, f"_init_{args.caption_model_name}"
    )
    os.makedirs(init_working_dir, exist_ok=True)
    # V2 流式路径，与 egolife / holoassist 一致；并启用 OVO-Bench 专用 prompt:
    #   - caption_granularity="per_window": 每 window 一次 VLM, 内含 dense_caption + description
    #   - boundary_strategy="stream": 走 process_window_caption_v2, 边界检测是
    #     "对当前窗口二选一 (should_end true/false)" 而非"找具体哪一帧切分"
    #   - dataset_mode="ovobench": 边界/summary/topic_create/fact 各自走 OVOBENCH 专版 prompt
    #     (兼顾第一/第三人称视角, 例子用厨房/办公室/工具操作中性场景)
    hyper_cfg = HyperVideoConfig(
        dataset_mode="forward",
        caption_granularity="per_window",
        boundary_strategy="stream",
        caption_window_seconds=float(args.window_frames) * args.interval_seconds,
        caption_frame_interval_sec=args.interval_seconds,
        caption_mode=args.caption_mode,
    )
    logger.info(
        f"模式: caption_mode={args.caption_mode}, "
        f"caption_granularity=per_window, boundary_strategy=stream (V2)"
    )
    hyper_vg = HyperVideoGraph(
        working_dir=init_working_dir,
        llm=default_llm_config,
        hyper_config=hyper_cfg,
    )
    logger.info(f"加载 caption model: {args.caption_model_name}")
    if args.caption_model_name == "qwen_api":
        hyper_vg.load_caption_model(
            "qwen_api",
            api_model_name=args.qwen_api_model,
            api_key=args.qwen_api_key,
        )
    elif args.caption_model_name == "qwen_vllm":
        # 2026-07-17: DashScope key 失效后备——本地 vLLM caption(Qwen3.6-35B)。
        hyper_vg.load_caption_model(
            "qwen_vllm",
            vllm_base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8008/v1"),
            vllm_model_name=os.environ.get("VLLM_MODEL_NAME", "Qwen3.6-35B-A3B-FP8"),
        )
    else:
        hyper_vg.load_caption_model(args.caption_model_name)
    logger.info(f"HyperVideoGraph 初始化完成, stats={hyper_vg.hypergraph_builder.hypergraph.get_stats()}")

    # 遍历样本建图
    t_all = time.time()
    ok_count = 0
    for idx, video_data in enumerate(unprocessed):
        t0 = time.time()
        vid = video_data['id']
        logger.info(f"[{idx+1}/{len(unprocessed)}] id={vid} task={video_data.get('task', '?')}")
        try:
            did_work = process_one_video(video_data, hyper_vg, args)
            if did_work:
                ok_count += 1
        except Exception as e:
            logger.error(f"  样本 id={vid} 处理异常: {e}")
            continue
        dt = time.time() - t0
        logger.info(f"[{idx+1}/{len(unprocessed)}] id={vid} 耗时 {dt:.1f}s")

    total = time.time() - t_all
    logger.info(
        f"\n{'='*80}\n建图完成: 成功 {ok_count}/{len(unprocessed)}, "
        f"总耗时 {total:.1f}s ({total/60:.1f}min)\n{'='*80}"
    )


if __name__ == "__main__":
    main()
