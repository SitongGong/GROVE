"""OVO-Bench async build entry — Plan A (caption / builder producer-consumer).

This script is a strict drop-in replacement for ``ovobench_hyper_processing.py``
*for the per-window loop only*. All argument parsing, video loading, sample
filtering, ``HyperVideoGraph`` initialization, and per-sample working-dir
reset logic is reused unchanged (imported from the existing module). The
only difference: each video's window loop is run through the async pipeline
(``hypervideo.modules.async_pipeline.build_video_async``) instead of the
synchronous ``for w_idx in range(n_windows)`` loop.

Drop-in usage:
  python -m hypervideo.ovobench_async_processing \
      --data_path /path/to/ovo_bench_new.json \
      --save_root /path/to/save \
      --datasets_type ovobench_rt_async_pilot \
      --caption_model_name qwen_api \
      --only_ids "1384,1453,689,..."

Output is bit-identical (modulo non-determinism in LLM responses) to the sync
path. Per-video timing summary is logged at the end of each video.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# -- pre-parse --cuda before importing torch-using modules --
# if __name__ == "__main__":
#     _pre_parser = argparse.ArgumentParser(add_help=False)
#     _pre_parser.add_argument('--cuda', type=str, default='0')
#     _pre_args, _ = _pre_parser.parse_known_args()
#     os.environ["CUDA_VISIBLE_DEVICES"] = _pre_args.cuda

from videorag._utils import always_get_an_event_loop  # noqa: E402

from hypervideo.hyper_video_graph import HyperVideoGraph  # noqa: E402
from hypervideo.modules.async_pipeline import build_video_async, AsyncPipelineStats, LLMTimer  # noqa: E402
# Plan E (episode-level pipelining) —— 新增，不影响默认 plan A
from hypervideo.modules.async_pipeline.pipeline_v2 import (  # noqa: E402
    build_video_async_v2,
    AsyncPipelineV2Stats,
)
from hypervideo.modules.async_pipeline.builder_adapter_v2 import (  # noqa: E402
    make_segment_only_fn,
    make_build_episode_only_fn,
    make_flush_segmenter_fn,
    make_flush_builder_fn,
)
# Plan B (v3) —— 多 pending episode segmenter，三段真流水
from hypervideo.modules.async_pipeline.pipeline_v3 import (  # noqa: E402
    build_video_async_v3,
    AsyncPipelineV3Stats,
    upgrade_builder_segmenter_to_v3,
)

# Reuse the existing module's helpers verbatim — DO NOT duplicate logic.
from hypervideo.ovobench_hyper_processing import (  # noqa: E402
    _caption_window_batch,
    _caption_window_per_frame,
    _reset_hyper_vg_working_dir,
    _timestamp_num_to_seconds,
    _seconds_to_hms,
    default_llm_config,
    clear_gpu_memory,
)
from videorag.ovobench_prompt import OUTPUT_FORMAT  # noqa: E402
from videorag.video_processing import sample_frames_by_interval  # noqa: E402
from hypervideo.config import HyperVideoConfig  # noqa: E402
from hypervideo.prompts.frame_caption_prompt import (  # noqa: E402
    FRAME_CAPTION_WINDOW_OVOBENCH_PROMPT,
    FRAME_CAPTION_WINDOW_OVOBENCH_FAST_PROMPT,
    FRAME_CAPTION_WINDOW_OVOBENCH_RT_QAWARE_PROMPT,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =====================================================================
# Frame resize helper (reduce Qwen API upload + processing time)
# =====================================================================

def _resize_base64_frames(base64_frames: List[str], max_side: int, jpeg_quality: int = 85) -> List[str]:
    """Decode each base64 JPEG, resize so max(W, H) <= max_side, re-encode.
    Pure CPU. Skips images already smaller than max_side. ~10 ms/frame for 1080p."""
    import io, base64 as b64lib
    from PIL import Image
    out = []
    for s in base64_frames:
        try:
            img = Image.open(io.BytesIO(b64lib.b64decode(s)))
        except Exception:
            out.append(s)  # leave untouched on failure
            continue
        w, h = img.size
        if max(w, h) <= max_side:
            out.append(s)
            continue
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.save(buf, format='JPEG', quality=jpeg_quality)
        out.append(b64lib.b64encode(buf.getvalue()).decode())
    return out


# =====================================================================
# Per-video async build
# =====================================================================

async def _run_one_video_async(
    *,
    hyper_vg: HyperVideoGraph,
    video_path: str,
    question_with_option: str,
    interval_seconds: float,
    window_frames: int,
    max_new_tokens: int,
    day_num: int,
    caption_prompt_template: Optional[str],
    frame_captions_out_path: Optional[str],
    caption_mode: str,
    per_frame_concurrency: int,
    llm_timer: Optional[LLMTimer] = None,
    caption_max_image_side: int = 0,
    caption_jpeg_quality: int = 85,
    use_fast_prompt: bool = False,
    caption_concurrency: int = 1,
    pipeline_mode: str = "v1",
    clip_start_sec: Optional[float] = None,
    clip_end_sec: Optional[float] = None,
) -> AsyncPipelineStats:
    """Async equivalent of run_streaming_hyper_construction. Sequential parts
    (video sampling, end-of-video flush, save) are unchanged; only the
    per-window loop is parallelized via build_video_async."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    # 1. Video sampling (sync, runs once before pipeline) — identical to sync path.
    #    新增: clip_start_sec/clip_end_sec 用于 ESTP/ProAssist 等 clip 协议——
    #    只对 [clip_start, clip_end] 时间窗采帧, 时间轴不平移(fact.temporal 仍为绝对秒)。
    #    两者默认 None 时行为与旧版完全一致(整段读)。
    if clip_start_sec is not None or clip_end_sec is not None:
        logger.info(
            f"  [Sample] 视频={os.path.basename(video_path)}, interval={interval_seconds}s, "
            f"clip=[{clip_start_sec}, {clip_end_sec}]s"
        )
    else:
        logger.info(f"  [Sample] 视频={os.path.basename(video_path)}, interval={interval_seconds}s")
    base64_frames, _, time_ranges = sample_frames_by_interval(
        video_path,
        interval_seconds=interval_seconds,
        output_format='base64',
        time_span_info=None,
        min_seconds=clip_start_sec,
        max_seconds=clip_end_sec,
    )
    n_frames = len(base64_frames)
    logger.info(f"  [Sample] 共采样 {n_frames} 帧")
    if n_frames == 0:
        logger.warning("  没有可用帧, 跳过")
        return AsyncPipelineStats(n_windows=0)

    # Optionally resize sampled frames to reduce API upload + VLM time.
    # caption_max_image_side <= 0 means no resize (original behaviour).
    if caption_max_image_side and caption_max_image_side > 0:
        t_resize = time.time()
        orig_total_kb = sum(len(f) for f in base64_frames) / 1024 * 0.75
        base64_frames = _resize_base64_frames(
            base64_frames,
            max_side=caption_max_image_side,
            jpeg_quality=caption_jpeg_quality,
        )
        new_total_kb = sum(len(f) for f in base64_frames) / 1024 * 0.75
        logger.info(
            f"  [Resize] max_side={caption_max_image_side} "
            f"jpeg_q={caption_jpeg_quality}: "
            f"{orig_total_kb:.0f}KB -> {new_total_kb:.0f}KB "
            f"({100*new_total_kb/orig_total_kb:.0f}%), "
            f"耗时 {time.time()-t_resize:.1f}s"
        )

    # 2. Caption template (identical selection logic to sync path).
    if caption_mode == "batch":
        if caption_prompt_template is not None:
            caption_template = caption_prompt_template
        elif question_with_option:
            caption_template = FRAME_CAPTION_WINDOW_OVOBENCH_RT_QAWARE_PROMPT
        elif use_fast_prompt:
            # Same rules as OVOBENCH plain prompt, but per-frame budget 2-3 sentences
            # (vs 2-4) and trimmed redundant examples. All critical rules kept:
            # Forbidden vague nouns + Visibility + Placement + Count + Peripheral +
            # Anti-repetition + Objectivity.
            caption_template = FRAME_CAPTION_WINDOW_OVOBENCH_FAST_PROMPT
            logger.info("  [Prompt] using FAST variant (per-frame 2-3 sentences)")
        else:
            caption_template = FRAME_CAPTION_WINDOW_OVOBENCH_PROMPT
    else:
        caption_template = None

    all_frame_captions: List[dict] = []
    window_descriptions: List[dict] = []

    n_windows = (n_frames + window_frames - 1) // window_frames

    # ----------------------------------------------------------------
    # Caption stage (sync, runs inside executor)
    # ----------------------------------------------------------------
    def caption_window_fn(w_idx: int) -> Optional[dict]:
        s = w_idx * window_frames
        e = min(s + window_frames, n_frames)
        window_frames_b64 = base64_frames[s:e]
        window_ranges = time_ranges[s:e]
        win_start_sec = _timestamp_num_to_seconds(window_ranges[0]['start'])
        win_end_sec = _timestamp_num_to_seconds(window_ranges[-1]['end'])
        win_time_span = (
            f"{day_num}-{_seconds_to_hms(win_start_sec)}-{_seconds_to_hms(win_end_sec)}"
        )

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
                    questions_block=question_with_option or "(no active user question)",
                )
            except KeyError as ke:
                logger.warning(f"  [Caption] 模板缺占位符 {ke}, fallback 仅填 output_format")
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
            return None

        logger.info(
            f"  [Caption-{caption_mode}] window {w_idx+1}/{n_windows} "
            f"({win_time_span}) {len(window_frames_b64)} 帧, "
            f"{len(caption_dict['dense_caption'])} captions, 耗时 {dt:.1f}s"
        )

        # Collect bookkeeping (this is fine to mutate from the caption thread —
        # the builder thread only reads its own caption_payload, not these lists.
        # We save them once at end of video.)
        for fk, fv in caption_dict["dense_caption"].items():
            all_frame_captions.append({"time_span": fk, "caption": fv})
        window_descriptions.append({
            "time_span": win_time_span,
            "description": caption_dict["description"],
        })

        return {
            "caption_dict": caption_dict,
            "time_span": win_time_span,
            "day_num": day_num,
            "window_frames_b64": window_frames_b64,
        }

    # ----------------------------------------------------------------
    # Builder stage (async, calls process_window_caption_v2)
    # ----------------------------------------------------------------
    async def builder_call_fn(w_idx: int, payload: dict) -> None:
        await hyper_vg.hypergraph_builder.process_window_caption_v2(
            caption_dict=payload["caption_dict"],
            time_span=payload["time_span"],
            day_num=payload["day_num"],
        )

    # ----------------------------------------------------------------
    # Visual index stage (sync, cheap)
    # ----------------------------------------------------------------
    def visual_index_fn(w_idx: int, payload: dict) -> None:
        hyper_vg.hypergraph_builder.index_window_visual(
            payload["time_span"], payload["window_frames_b64"],
        )

    # ----------------------------------------------------------------
    # Flush + save
    # ----------------------------------------------------------------
    async def flush_fn() -> None:
        await hyper_vg.hypergraph_builder.flush()

    def save_fn() -> None:
        hyper_vg.save_hypergraph()

    # Patch LLMConfig functions for this video, so every best_model /
    # cheap_model / embedding call inside the builder is recorded into the
    # caller-supplied timer (which the caller resets per-video).
    if llm_timer is not None:
        ctx = llm_timer.patch(hyper_vg.llm)
    else:
        from contextlib import nullcontext
        ctx = nullcontext()

    with ctx:
        if pipeline_mode == "v3":
            # Plan B: 多 pending episode segmenter + episode_queue 容量调高
            upgrade_builder_segmenter_to_v3(hyper_vg.hypergraph_builder)
            segment_only_fn = make_segment_only_fn(hyper_vg.hypergraph_builder)
            build_episode_only_fn = make_build_episode_only_fn(hyper_vg.hypergraph_builder)
            flush_segmenter_fn = make_flush_segmenter_fn(hyper_vg.hypergraph_builder)
            flush_builder_fn = make_flush_builder_fn(hyper_vg.hypergraph_builder)
            stats = await build_video_async_v3(
                n_windows=n_windows,
                caption_window_fn=caption_window_fn,
                segment_only_fn=segment_only_fn,
                build_episode_only_fn=build_episode_only_fn,
                visual_index_fn=visual_index_fn,
                flush_segmenter_fn=flush_segmenter_fn,
                flush_builder_fn=flush_builder_fn,
                save_fn=save_fn,
                progress_log_every=10,
                caption_concurrency=caption_concurrency,
                episode_queue_size=8,
            )
        elif pipeline_mode == "v2":
            # Plan E: caption / segmenter / episode-build 三段流水
            segment_only_fn = make_segment_only_fn(hyper_vg.hypergraph_builder)
            build_episode_only_fn = make_build_episode_only_fn(hyper_vg.hypergraph_builder)
            flush_segmenter_fn = make_flush_segmenter_fn(hyper_vg.hypergraph_builder)
            flush_builder_fn = make_flush_builder_fn(hyper_vg.hypergraph_builder)
            stats = await build_video_async_v2(
                n_windows=n_windows,
                caption_window_fn=caption_window_fn,
                segment_only_fn=segment_only_fn,
                build_episode_only_fn=build_episode_only_fn,
                visual_index_fn=visual_index_fn,
                flush_segmenter_fn=flush_segmenter_fn,
                flush_builder_fn=flush_builder_fn,
                save_fn=save_fn,
                progress_log_every=10,
                caption_concurrency=caption_concurrency,
                episode_queue_size=1,
            )
        else:
            stats = await build_video_async(
                n_windows=n_windows,
                caption_window_fn=caption_window_fn,
                builder_call_fn=builder_call_fn,
                visual_index_fn=visual_index_fn,
                flush_fn=flush_fn,
                save_fn=save_fn,
                progress_log_every=10,
                queue_size=2,
                caption_concurrency=caption_concurrency,
            )

    # 5.1 Save frame_captions.json (identical to sync path).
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

    hg_stats = hyper_vg.hypergraph_builder.hypergraph.get_stats()
    logger.info(
        f"  [Done] 超图构建完成, stats={hg_stats}, "
        f"async_stats={stats.as_dict()}"
    )
    return stats


# =====================================================================
# Per-sample wrapper
# =====================================================================

def process_one_video_async(
    video_data: dict,
    hyper_vg: HyperVideoGraph,
    args,
    llm_timer: Optional[LLMTimer] = None,
) -> tuple:
    """Same contract as ovobench_hyper_processing.process_one_video, but uses
    the async per-window pipeline. If ``llm_timer`` is provided, it is reset
    at the start of this video and patched into hyper_vg.llm for the duration
    of the build; its ``.summary()`` is the LLM call breakdown for THIS video.

    Returns (did_work, async_stats_or_None).
    """
    video_id = video_data['id']
    working_dir = (
        f"{args.save_root}/{args.datasets_type}/{video_id}_{args.caption_model_name}"
    )
    hypergraph_path = os.path.join(working_dir, "hypergraph.json")

    if os.path.exists(hypergraph_path):
        logger.info(f"跳过 id={video_id}（hypergraph.json 已存在）")
        return False, None

    video_path = os.path.join(args.video_path, f"{video_id}.mp4")
    if not os.path.exists(video_path):
        logger.error(f"  视频不存在: {video_path}")
        return False, None

    os.makedirs(working_dir, exist_ok=True)
    _reset_hyper_vg_working_dir(hyper_vg, working_dir)

    question = video_data.get('question', '')
    options = video_data.get('options', []) or []
    q_with_opts = question + " Options: " + ", ".join(options)

    if getattr(args, "qaware", False):
        try:
            qb_entry = [{
                "qid": str(video_data.get('id', '')),
                "question": q_with_opts,
            }]
            hyper_vg.hypergraph_builder._config.forward_questions = qb_entry
            hyper_vg.hypergraph_builder._fact_extractor._forward_questions = qb_entry
        except Exception as e:
            logger.warning(f"  [qaware] 注入 forward_questions 失败: {e}")

    if llm_timer is not None:
        llm_timer.reset()

    loop = always_get_an_event_loop()
    try:
        async_stats = loop.run_until_complete(_run_one_video_async(
            hyper_vg=hyper_vg,
            video_path=video_path,
            question_with_option=q_with_opts if getattr(args, "qaware", False) else "",
            interval_seconds=args.interval_seconds,
            window_frames=args.window_frames,
            max_new_tokens=args.max_new_tokens,
            day_num=1,
            caption_prompt_template=None,
            frame_captions_out_path=os.path.join(working_dir, "frame_captions.json"),
            caption_mode=args.caption_mode,
            per_frame_concurrency=args.per_frame_concurrency,
            llm_timer=llm_timer,
            caption_max_image_side=getattr(args, "caption_max_image_side", 0),
            caption_jpeg_quality=getattr(args, "caption_jpeg_quality", 85),
            use_fast_prompt=getattr(args, "use_fast_prompt", False),
            caption_concurrency=getattr(args, "caption_concurrency", 1),
            pipeline_mode=getattr(args, "pipeline_mode", "v1"),
        ))
        return True, async_stats
    except Exception as e:
        logger.error(f"  建图失败 id={video_id}: {e}")
        return False, None
    finally:
        clear_gpu_memory()


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser()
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
        help="qwen_api (DashScope) / qwen_vllm (local or remote vLLM server)",
    )
    parser.add_argument("--qwen_api_model", type=str, default="qwen-vl-max")
    parser.add_argument(
        "--vllm_base_url", type=str,
        default=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
        help="vLLM OpenAI-compatible endpoint, e.g. http://A_MACHINE_IP:8000/v1. "
             "Used only when --caption_model_name=qwen_vllm. "
             "Can also be set via VLLM_BASE_URL env var.",
    )
    parser.add_argument(
        "--vllm_model_name", type=str,
        default=os.environ.get("VLLM_MODEL_NAME", "Qwen3-VL-8B-Instruct"),
        help="Must match --served-model-name on the vLLM server.",
    )
    parser.add_argument(
        "--qwen_api_key", type=str,
        default="",
    )
    parser.add_argument("--datasets_type", type=str, default="ovobench_async_pilot")
    parser.add_argument("--cuda", type=str, default="0")
    parser.add_argument("--interval_seconds", type=float, default=2.0)
    parser.add_argument("--window_frames", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--caption_mode", type=str, default="batch", choices=["batch", "per_frame"])
    parser.add_argument("--per_frame_concurrency", type=int, default=5)
    parser.add_argument("--only_ids", type=str, default=None,
                        help="仅处理指定 id, 逗号分隔")
    parser.add_argument("--qaware", action="store_true")
    parser.add_argument(
        "--caption_max_image_side", type=int, default=0,
        help="若 > 0, 把每帧缩放至 max(W,H) <= 该值后再喂给 Qwen API. "
             "OVO RT 视频原图常为 2560x1920 (5MP, 单帧 ~1MB), 建议 768 或 512. "
             "0 = 不缩放 (与同步路径完全一致).",
    )
    parser.add_argument(
        "--caption_jpeg_quality", type=int, default=85,
        help="缩放后重新编码 JPEG 的质量 (1-95). 默认 85.",
    )
    parser.add_argument(
        "--use_fast_prompt", action="store_true",
        help="使用 FRAME_CAPTION_WINDOW_OVOBENCH_FAST_PROMPT (每帧 2-3 句, "
             "保留所有关键规则). 默认 False, 用原 OVOBENCH prompt (每帧 2-4 句).",
    )
    parser.add_argument(
        "--caption_concurrency", type=int, default=1,
        help="同时在飞行的 caption API 调用数. 1 = 串行 (与之前一致). "
             "推荐先试 4, 看是否被 429 限流; 若不被限可上 8. "
             "DashScope 免费 30 RPM ≈ 上限 ~6-7 并发; 高级 600 RPM 可上 16+.",
    )
    parser.add_argument(
        "--pipeline_mode", type=str, default="v1", choices=["v1", "v2", "v3"],
        help="v1=plan A (caption ∥ [segmenter+episode_build]). "
             "v2=plan E (caption ∥ segmenter ∥ episode_build, episode_queue=1). "
             "v3=plan B (v2 + MultiPendingSegmenter, episode_queue=8): "
             "segmenter 不再被 builder 卡住, 真三段流水. "
             "v3 适合 episode 密集的视频，预期 1.3-1.5x 进一步加速。",
    )
    parser.add_argument(
        "--openai_api_key", type=str,
        default=os.environ.get("OPENAI_API_KEY", ""),
    )
    parser.add_argument(
        "--timing_out_path", type=str, default=None,
        help="如果设置, 输出每个 video 的耗时 + async 各 stage 耗时 JSON",
    )
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda
    if args.openai_api_key:
        os.environ["OPENAI_API_KEY"] = args.openai_api_key

    # Load data
    with open(args.data_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    logger.info(f"共加载 {len(all_data)} 条样本")

    if args.only_ids:
        wanted = {s.strip() for s in args.only_ids.split(',') if s.strip()}
        all_data = [x for x in all_data if str(x['id']) in wanted]
        logger.info(f"按 --only_ids 过滤后剩余 {len(all_data)} 条")

    # Skip-built filter
    unprocessed = []
    for item in all_data:
        hg_path = os.path.join(
            args.save_root, args.datasets_type,
            f"{item['id']}_{args.caption_model_name}", "hypergraph.json",
        )
        if not os.path.exists(hg_path):
            unprocessed.append(item)
    skipped = len(all_data) - len(unprocessed)
    if skipped > 0:
        logger.info(f"跳过已完成 {skipped} 条, 剩余 {len(unprocessed)} 条")
    if not unprocessed:
        logger.info("全部已处理完毕")
        return

    # Init hyper_vg (one-time, shared across videos; per-video reset via _reset)
    init_working_dir = os.path.join(
        args.save_root, args.datasets_type, f"_init_{args.caption_model_name}"
    )
    os.makedirs(init_working_dir, exist_ok=True)
    hyper_cfg = HyperVideoConfig(
        dataset_mode="ovobench",
        caption_granularity="per_window",
        boundary_strategy="stream",
        caption_window_seconds=float(args.window_frames) * args.interval_seconds,
        caption_frame_interval_sec=args.interval_seconds,
        caption_mode=args.caption_mode,
    )
    logger.info(
        f"模式: caption_mode={args.caption_mode}, "
        f"caption_granularity=per_window, boundary_strategy=stream (V2 async)"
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
        hyper_vg.load_caption_model(
            "qwen_vllm",
            vllm_base_url=args.vllm_base_url,
            vllm_model_name=args.vllm_model_name,
        )
        logger.info(f"  vllm_base_url={args.vllm_base_url} model={args.vllm_model_name}")
    else:
        hyper_vg.load_caption_model(args.caption_model_name)
    logger.info(
        f"HyperVideoGraph 初始化完成, "
        f"stats={hyper_vg.hypergraph_builder.hypergraph.get_stats()}"
    )

    # One LLMTimer shared across videos; reset per-video so each entry in
    # `timings[i]['llm_stats']` reflects ONLY that video.
    llm_timer = LLMTimer()

    # Drive over samples
    t_all = time.time()
    ok_count = 0
    timings: List[dict] = []
    for idx, video_data in enumerate(unprocessed):
        t0 = time.time()
        vid = video_data['id']
        logger.info(f"[{idx+1}/{len(unprocessed)}] id={vid} task={video_data.get('task', '?')}")
        try:
            did_work, async_stats = process_one_video_async(
                video_data, hyper_vg, args, llm_timer=llm_timer,
            )
            if did_work:
                ok_count += 1
        except Exception as e:
            logger.error(f"  样本 id={vid} 处理异常: {e}")
            timings.append({"id": vid, "error": str(e), "elapsed_s": time.time() - t0})
            continue
        elapsed = time.time() - t0
        per_video_llm = llm_timer.summary()
        logger.info(
            f"[{idx+1}/{len(unprocessed)}] id={vid} 耗时 {elapsed:.1f}s | "
            f"LLM: best={per_video_llm['best_model']['n_calls']}calls/{per_video_llm['best_model']['total_s']:.1f}s "
            f"cheap={per_video_llm['cheap_model']['n_calls']}calls/{per_video_llm['cheap_model']['total_s']:.1f}s "
            f"embed={per_video_llm['embedding']['n_calls']}calls/{per_video_llm['embedding']['total_s']:.1f}s"
        )
        timings.append({
            "id": vid,
            "elapsed_s": elapsed,
            "llm_stats": per_video_llm,
            "async_stats": async_stats.as_dict() if async_stats is not None else None,
        })

    total = time.time() - t_all
    logger.info(
        f"\n{'='*80}\n建图完成 (async): 成功 {ok_count}/{len(unprocessed)}, "
        f"总耗时 {total:.1f}s ({total/60:.1f}min)\n{'='*80}"
    )

    # Aggregate across all videos
    agg = _aggregate_timings(timings)
    logger.info(
        f"\nLLM aggregate over {len(timings)} videos:\n"
        f"  best_model:  {agg['llm']['best_model']['n_calls']} calls, total {agg['llm']['best_model']['total_s']:.1f}s, "
        f"avg {agg['llm']['best_model']['avg_s']:.2f}s/call\n"
        f"  cheap_model: {agg['llm']['cheap_model']['n_calls']} calls, total {agg['llm']['cheap_model']['total_s']:.1f}s\n"
        f"  embedding:   {agg['llm']['embedding']['n_calls']} calls, total {agg['llm']['embedding']['total_s']:.1f}s\n"
        f"Async wall-clock breakdown:\n"
        f"  caption_total      = {agg['async']['caption_seconds']:.1f}s\n"
        f"  builder_total      = {agg['async']['builder_seconds']:.1f}s\n"
        f"  visual_idx_total   = {agg['async']['visual_index_seconds']:.1f}s\n"
        f"  flush_total        = {agg['async']['flush_seconds']:.1f}s\n"
        f"  observed wall-time = {agg['async']['total_seconds']:.1f}s\n"
        f"  sync_equiv_est     = {agg['async']['sync_equiv_est_seconds']:.1f}s\n"
        f"  speedup_est        = {agg['async']['speedup_est']:.2f}x"
    )

    if args.timing_out_path:
        try:
            os.makedirs(os.path.dirname(args.timing_out_path) or ".", exist_ok=True)
            with open(args.timing_out_path, "w", encoding="utf-8") as f:
                json.dump({
                    "datasets_type": args.datasets_type,
                    "total_seconds": total,
                    "ok_count": ok_count,
                    "total_videos": len(unprocessed),
                    "aggregate": agg,
                    "per_video": timings,
                }, f, ensure_ascii=False, indent=2)
            logger.info(f"Timing summary -> {args.timing_out_path}")
        except Exception as e:
            logger.error(f"保存 timing 失败: {e}")


def _aggregate_timings(timings: List[dict]) -> dict:
    """Aggregate per-video LLM + async stats. Skips entries with errors."""
    llm_agg = {
        "best_model":  {"n_calls": 0, "total_s": 0.0, "avg_s": 0.0},
        "cheap_model": {"n_calls": 0, "total_s": 0.0, "avg_s": 0.0},
        "embedding":   {"n_calls": 0, "total_s": 0.0, "avg_s": 0.0},
    }
    async_agg = {
        "caption_seconds": 0.0,
        "builder_seconds": 0.0,
        "visual_index_seconds": 0.0,
        "flush_seconds": 0.0,
        "total_seconds": 0.0,
        "sync_equiv_est_seconds": 0.0,
        "speedup_est": 1.0,
    }
    for t in timings:
        ls = t.get("llm_stats") or {}
        for bucket in ("best_model", "cheap_model", "embedding"):
            b = ls.get(bucket, {})
            llm_agg[bucket]["n_calls"] += b.get("n_calls", 0)
            llm_agg[bucket]["total_s"] += b.get("total_s", 0.0)
        a = t.get("async_stats") or {}
        for k in ("caption_seconds", "builder_seconds",
                  "visual_index_seconds", "flush_seconds", "total_seconds"):
            async_agg[k] += float(a.get(k) or 0.0)

    # avg
    for bucket in llm_agg:
        nc = llm_agg[bucket]["n_calls"]
        llm_agg[bucket]["avg_s"] = (llm_agg[bucket]["total_s"] / nc) if nc else 0.0

    sync_equiv = (
        async_agg["caption_seconds"] + async_agg["builder_seconds"] +
        async_agg["visual_index_seconds"] + async_agg["flush_seconds"]
    )
    async_agg["sync_equiv_est_seconds"] = sync_equiv
    if async_agg["total_seconds"] > 0:
        async_agg["speedup_est"] = sync_equiv / async_agg["total_seconds"]
    return {"llm": llm_agg, "async": async_agg}


if __name__ == "__main__":
    main()
