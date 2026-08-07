"""Query-aware visual rerank stage (Pt2, v3 + LLM rewrite + threshold + VLM caption).

流程 (3 项改进, 参考 videorag/ego_op.py:1492-1600 的 retrieval pipeline):

  (1) LLM 重写 query for visual: question + options → 视觉短句 (visual-friendly)
  (2) 远程 encode_text(visual_query) → cosine(candidate visual_clip embs)
  (3) **cosine threshold 过滤** (default 0.25), 全部低于则跳过 visual block
  (4) 对保留下的 top-N clip, 重采原帧 + 调远程 VLM (Qwen3-VL) 重写 caption
      (caption 同时引用 keywords + original caption + frames 三方面)
  (5) 把重写后的 caption 拼进 stage2 prompt 作 visual evidence

依赖:
  - 远程 visual_encoder_server (backbone=imagebind 或 vlm2vec)
  - 远程 OpenAI-compatible VLM (vLLM Qwen3-VL 等), 走 chat.completions /v1
  - hypergraph 有 visual_clips + episode_window_hyperedges
  - 建图阶段 visual_index.npz
  - llm_cfg (cheap LLM) for query rewrite
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# Prompt 模板 (基于 videorag/ego_prompt_.query_rewrite_for_visual_retrieval +
# caption_reconstruction 简化)
# =============================================================================

_VISUAL_QUERY_REWRITE_PROMPT = """\
You are rewriting a question into a SHORT visual search query, used to find
matching video segments from an egocentric (first-person) daily-life video.

Rules:
- Output ONE English declarative sentence only (10-25 words).
- Use first-person ("I") when the question refers to the camera-wearer.
- Describe what should be VISUALLY present in the relevant clip:
  objects, locations, people's clothing color (NOT names), actions, states.
- If question has multiple-choice options, add them as possibilities using
  "(Maybe X, Y, or Z)".
- No commentary, no extra sentences.

Examples:
Q: "On Day 1, how many laptops on tables in the first room?"
→ A scene where I see multiple laptops on dining or work tables in a shared house.

Q: "What color pants was the girl who gave me fruit wearing?\\n1. Blue 2. Black 3. Red 4. White"
→ A scene where a young woman hands me a piece of fruit, focus on her pants color. (Maybe Blue, Black, Red, or White)

Q: "After ordering takeout, what did the protagonist do?"
→ A segment where I receive or unpack delivered takeout food and then do an activity next.

Now:
Question: {question}
{options_block}
Output:"""


_CAPTION_RECONSTRUCT_PROMPT = """\
You are looking at {n_frames} consecutive frames from a 30-second egocentric video segment.

A reference fine-grained caption was previously generated (it may contain useful object/people names and observed states, but it can also be incomplete or misleading):

Reference caption: {original_caption}

The current retrieval target is:
{query}

YOUR TASK: write ONE NEW short caption (3-5 sentences) describing the segment, FOCUSED on visual evidence that is RELEVANT to the retrieval target. Rules:
- First person ("I") if it's the camera-wearer.
- Describe what is actually visible in the frames; you may borrow correct details (entity / clothing / location) from the reference caption when consistent with frames, but do NOT copy it verbatim.
- If the target asks for a count, give an exact integer when ≤ 10.
- If the target asks for color/clothing/text, quote the value verbatim.
- If frames do NOT contain the target, state "The frames do not show <X>" instead of inventing.
- Output plain text. No JSON. No headers. No prefix like "Caption:".
"""


async def _rewrite_query_for_visual(
    question: str, options_block: str, llm_cfg,
) -> str:
    """LLM rewrite question (+ options) → short visual-friendly retrieval query."""
    if not llm_cfg:
        return question
    prompt = _VISUAL_QUERY_REWRITE_PROMPT.format(
        question=(question or "")[:400],
        options_block=options_block or "",
    )
    try:
        resp = await llm_cfg.cheap_model_func_raw(
            llm_cfg.cheap_model_name, prompt,
            system_prompt=None, history_messages=[],
        )
    except Exception as e:
        logger.warning(f"[visual-rerank] query rewrite LLM failed: {e}, fallback to original question")
        return question
    if not resp:
        return question
    out = resp.strip()
    # 取首段, 去 "Output:" 之类
    out = re.sub(r"^(Output|→)[:\s]*", "", out, flags=re.IGNORECASE)
    out = out.split("\n")[0].strip()
    return out or question


def _vlm_reconstruct_caption(
    frames_b64: List[str],
    visual_query: str,
    original_caption: str,
    vlm_base_url: str,
    vlm_model: str,
    api_key: str = "EMPTY",
    max_tokens: int = 400,
    timeout: float = 60.0,
) -> Optional[str]:
    """调远程 Qwen3-VL (OpenAI-compatible) 用 caption_reconstruction prompt 重写
    caption. 失败返回 None.
    """
    if not frames_b64:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        logger.error("[visual-rerank] openai sdk not installed")
        return None
    client = OpenAI(base_url=vlm_base_url, api_key=api_key, timeout=timeout)
    content: List[Dict[str, Any]] = [
        {"type": "text", "text": _CAPTION_RECONSTRUCT_PROMPT.format(
            n_frames=len(frames_b64),
            query=visual_query.strip(),
            original_caption=(original_caption or "")[:1500],
        )},
    ]
    for b in frames_b64:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
    try:
        resp = client.chat.completions.create(
            model=vlm_model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        text = (resp.choices[0].message.content or "").strip()
        return text or None
    except Exception as e:
        logger.warning(f"[visual-rerank] VLM caption rewrite failed: {e}")
        return None


async def query_aware_visual_rerank(
    *,
    query: str,
    candidate_episodes: List[dict],
    indexed: Any,                       # IndexedHypergraph
    visual_server_url: str,
    visual_index_npz: str,              # offline-built visual_index.npz
    top_n: int = 10,
    cosine_threshold: float = 0.25,
    # ---- new (per ego_op.py 1492-1600 pipeline) ----
    question: str = "",
    options_block: str = "",
    llm_cfg: Any = None,                # 用于 query rewrite (cheap LLM)
    rewrite_query: bool = True,
    rewrite_caption: bool = True,
    vlm_base_url: str = "http://10.0.0.3:8000/v1",
    vlm_model: str = "Qwen3-VL-8B-Instruct",
    video_root: str = "${DATA_ROOT}/EgoLife/egolife",
    user_id: str = "A1_JAKE",
) -> List[Dict[str, Any]]:
    """对 candidate_episodes 关联的 visual_clip 做 query-aware cosine rerank.

    Returns:
        list of dicts: {clip_id, episode_id, day, start_seconds, end_seconds,
                        frame_time_span, caption_text, cosine_score}
    返回按 cosine 降序, 长度 ≤ top_n. 失败返回 []。
    """
    hg = indexed.hyper_vg.hypergraph_builder.hypergraph

    # 1) 从候选 episodes 收集所有 visual_clip ids
    # 注意: ep dict 的 episode id 字段可能是 "id" (VideoEpisodeNode.id) 或 "episode_id"
    # (VideoEpisode.episode_id, _ep_to_dict 经 to_video_episode 转化后的版本)
    clip_ids: List[str] = []
    clip_meta: Dict[str, dict] = {}
    for ep in candidate_episodes:
        eid = ep.get("id") or ep.get("episode_id") or ""
        if not eid:
            continue
        ep_node = hg.episodes.get(eid)
        if ep_node is None:
            continue
        # 找该 episode 的 window_hyperedge
        wh_id = getattr(ep_node, "window_hyperedge_id", None) or getattr(
            ep_node, "episode_window_hyperedge_id", None
        )
        if not wh_id:
            for he_id, he in hg.episode_window_hyperedges.items():
                if getattr(he, "episode_id", "") == eid:
                    wh_id = he_id
                    break
        if not wh_id or wh_id not in hg.episode_window_hyperedges:
            continue
        he = hg.episode_window_hyperedges[wh_id]
        for cid in he.relation.keys():
            cnode = hg.visual_clips.get(cid)
            if cnode is None:
                continue
            clip_ids.append(cid)
            clip_meta[cid] = {
                "id": cid,
                "episode_id": eid,
                "day": getattr(cnode, "day", None),
                "start_seconds": float(getattr(cnode, "start_seconds", 0.0)),
                "end_seconds": float(getattr(cnode, "end_seconds", 0.0)),
                "frame_time_span": getattr(cnode, "frame_time_span", ""),
                "caption_text": getattr(cnode, "caption_text", ""),
            }
    if not clip_ids:
        logger.info("[visual-rerank] no visual_clips on candidate episodes")
        return []

    # 2) 加载 visual_index.npz, 取候选 clip embeddings
    if not visual_index_npz or not os.path.exists(visual_index_npz):
        logger.warning(f"[visual-rerank] visual_index.npz not found: {visual_index_npz}")
        return []
    try:
        from hypervideo.visual_indexing import load_visual_index
        embs, meta_list, _backbone, _dim = load_visual_index(visual_index_npz)
        id_to_idx: Dict[str, int] = {}
        for i, m in enumerate(meta_list):
            key = m.get("id") or m.get("clip_id")
            if key:
                id_to_idx[key] = i
    except Exception as e:
        logger.warning(f"[visual-rerank] npz load failed: {e}")
        return []

    cand_idx: List[int] = []
    cand_clip_ids: List[str] = []
    for cid in clip_ids:
        if cid in id_to_idx:
            cand_idx.append(id_to_idx[cid])
            cand_clip_ids.append(cid)
    if not cand_idx:
        logger.info(f"[visual-rerank] none of {len(clip_ids)} candidate clips in npz")
        return []

    sub_embs = embs[np.array(cand_idx)]
    sub_embs = sub_embs / (np.linalg.norm(sub_embs, axis=1, keepdims=True) + 1e-8)

    # 3) (NEW) LLM 重写 query for visual retrieval
    if rewrite_query and llm_cfg and question:
        visual_query = await _rewrite_query_for_visual(question, options_block, llm_cfg)
        logger.info(
            f"[visual-rerank] query rewrite: '{(question or '')[:60]}...' "
            f"→ '{visual_query[:80]}'"
        )
    else:
        visual_query = query

    # 4) 远程 encode_text(visual_query)
    from hypervideo.remote_visual_client import RemoteVisualEncoder
    encoder = RemoteVisualEncoder(visual_server_url)
    if encoder.dim and encoder.dim != _dim:
        logger.warning(
            f"[visual-rerank] dim mismatch: index dim={_dim} vs server dim={encoder.dim}; "
            f"results may be unreliable (backbone mismatch)"
        )
    try:
        q_vec = encoder.encode_text(visual_query)
    except Exception as e:
        logger.warning(f"[visual-rerank] encode_text failed: {e}")
        return []
    q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-8)

    # 5) cosine + threshold + top-N
    sims = sub_embs @ q_vec
    sorted_idx = np.argsort(-sims)
    # 先按降序取所有, 后过滤 threshold + 截 top_n
    kept: List[Tuple[int, float]] = []
    for idx in sorted_idx:
        score = float(sims[int(idx)])
        if score < cosine_threshold:
            break  # 已降序, 后面分数都更低
        kept.append((int(idx), score))
        if len(kept) >= top_n:
            break
    if not kept:
        top_few_scores = [round(float(sims[int(i)]), 3) for i in sorted_idx[:5]]
        logger.info(
            f"[visual-rerank] all {len(cand_clip_ids)} candidate scores below "
            f"threshold={cosine_threshold} (top-5 actual: {top_few_scores}); "
            f"skip visual block for this question"
        )
        return []

    logger.info(
        f"[visual-rerank] {len(cand_clip_ids)} candidates → {len(kept)} kept "
        f"(threshold={cosine_threshold}, scores {[round(s, 3) for _, s in kept]})"
    )

    # 6) (NEW) 对保留的 top-N clip 用 远程 VLM 重写 caption
    out: List[Dict[str, Any]] = []
    for rank_i, score in kept:
        cid = cand_clip_ids[rank_i]
        meta = clip_meta.get(cid)
        if meta is None:
            continue
        final_caption = meta.get("caption_text", "") or ""

        if rewrite_caption:
            day = meta.get("day")
            ws = int(round(meta.get("start_seconds", 0)))
            we = int(round(meta.get("end_seconds", 0)))
            # 找 clip 文件 + 重采 6 帧 (中心时刻, 跟 build 时一致)
            try:
                from hypervideo.visual_indexing import (
                    _find_clip_for_episode, _extract_frames_b64_at_timestamps,
                )
                clip_info = _find_clip_for_episode(video_root, user_id, day, ws)
            except Exception as e:
                logger.warning(f"[visual-rerank] clip lookup failed for {cid}: {e}")
                clip_info = None
            if clip_info is not None:
                clip_path, clip_start = clip_info
                duration = max(1.0, float(we - ws))
                n_frames = 6
                # 6 个均匀时刻 (跟 build_visual_index_aligned 用同样的"window 内 fc 中心"逻辑)
                mid_secs_abs = [ws + (i + 0.5) * duration / n_frames
                                for i in range(n_frames)]
                rel_secs = [t - clip_start for t in mid_secs_abs]
                tmp_dir = f"/tmp/vrr_{cid[:8]}"
                try:
                    b64s = _extract_frames_b64_at_timestamps(
                        clip_path, rel_secs, tmp_dir,
                    )
                except Exception as e:
                    logger.warning(f"[visual-rerank] extract frames failed for {cid}: {e}")
                    b64s = []
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                if b64s:
                    rewritten = _vlm_reconstruct_caption(
                        b64s, visual_query, meta.get("caption_text", ""),
                        vlm_base_url=vlm_base_url, vlm_model=vlm_model,
                    )
                    if rewritten:
                        final_caption = rewritten

        out.append({
            **meta,
            "cosine_score": score,
            "rewritten_caption": final_caption,
        })

    return out


def format_reranks_for_stage2(reranks: List[Dict[str, Any]],
                              max_chars_each: int = 400) -> str:
    """把 rerank 结果拼成 stage2 prompt 段. 优先使用 VLM 重写后的 caption,
    fallback 到原 caption_text."""
    if not reranks:
        return ""
    lines = ["", "------------------------------------------------------------",
             f"VISUAL RERANK EVIDENCE (top-{len(reranks)} visual clips re-captioned "
             "by VLM in light of the question, ranked by query↔video cosine):",
             "------------------------------------------------------------"]
    for i, r in enumerate(reranks):
        ts = r.get("frame_time_span", "")
        cos = r.get("cosine_score", 0.0)
        cap = r.get("rewritten_caption") or r.get("caption_text") or ""
        cap = cap[:max_chars_each]
        lines.append(f"  ({i+1}) [{ts}] cos={cos:.3f}\n      {cap}")
    return "\n".join(lines)
