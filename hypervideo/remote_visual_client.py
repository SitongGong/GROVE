"""远程 visual encoder HTTP client.

服务端是 hypervideo/visual_encoder_server.py (FastAPI, /encode_image*, /encode_text).
本模块提供:
  - RemoteVisualEncoder: 和本地 EncoderSiglip/EncoderClip 同接口的 client, 但只走 HTTP,
                        本地无需加载任何模型
  - RemoteVisualRetriever: 在已有 visual_index.npz (image embedding 已离线算好) 上做
                          query 检索, query 编码走远程, cosine 在本地算 (省一次网络往返)
  - rewrite_captions_via_remote_vlm: 给定 (frames_b64 + query), 远程 VLM (OpenAI-compatible
                                     /v1/chat/completions, e.g. vLLM Qwen3-VL) 重写 caption

部署方式 (在 GPU 机器):
  export ENCODER_BACKBONE=siglip
  export ENCODER_PORT=9090
  CUDA_VISIBLE_DEVICES=0 python -m hypervideo.visual_encoder_server

本机调用:
  from hypervideo.remote_visual_client import RemoteVisualEncoder
  enc = RemoteVisualEncoder("http://10.0.0.3:9090")
  emb = enc.encode_text("a girl in a red dress")  # -> np.ndarray (dim,)
"""
from __future__ import annotations

import base64
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

logger = logging.getLogger(__name__)


# =============================================================================
# RemoteVisualEncoder: 完全 HTTP 化的 encoder (本机零模型)
# =============================================================================

class RemoteVisualEncoder:
    """同接口替换 visual_encoder_server 里那几个 Encoder 类, 但完全走 HTTP."""

    def __init__(self, server_url: str, timeout: float = 60.0, retries: int = 3):
        # 去掉末尾 /
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.dim: Optional[int] = None
        self.backbone: Optional[str] = None
        # health probe (失败也不抛, 让调用方延迟感知)
        try:
            r = requests.get(f"{self.server_url}/health", timeout=10)
            if r.ok:
                info = r.json()
                self.backbone = info.get("backbone")
                self.dim = int(info.get("dim", 0))
                logger.info(
                    f"[remote-encoder] connected {self.server_url} "
                    f"backbone={self.backbone} dim={self.dim}"
                )
            else:
                logger.warning(f"[remote-encoder] /health returned {r.status_code}")
        except Exception as e:
            logger.warning(f"[remote-encoder] health probe failed: {e}")

    def _post(self, path: str, payload: dict) -> dict:
        last_err = None
        for attempt in range(self.retries):
            try:
                r = requests.post(
                    f"{self.server_url}{path}",
                    json=payload, timeout=self.timeout,
                )
                if r.ok:
                    return r.json()
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
            except Exception as e:
                last_err = str(e)
            wait = 1.0 * (2 ** attempt)
            logger.warning(f"[remote-encoder] {path} attempt {attempt+1} failed: {last_err}, retry in {wait}s")
            time.sleep(wait)
        raise RuntimeError(f"[remote-encoder] {path} failed after {self.retries} attempts: {last_err}")

    def encode_text(self, text: str) -> np.ndarray:
        out = self._post("/encode_text", {"text": text})
        emb = np.asarray(out["embedding"], dtype=np.float32)
        if self.dim is None:
            self.dim = int(out.get("dim", emb.shape[-1]))
        return emb

    def encode_image_b64(self, image_b64: str) -> np.ndarray:
        out = self._post("/encode_image", {"image_b64": image_b64})
        return np.asarray(out["embedding"], dtype=np.float32)

    def encode_image_b64_batch(self, image_b64_list: List[str]) -> np.ndarray:
        if not image_b64_list:
            return np.zeros((0, self.dim or 768), dtype=np.float32)
        out = self._post("/encode_image_batch", {"image_b64_list": image_b64_list})
        return np.asarray(out["embeddings"], dtype=np.float32)


# =============================================================================
# RemoteVisualRetriever: 用 visual_index.npz + 远程 query encoder
#
# 离线: visual_indexing.py 已经把所有 visual segments 编码并落盘到 .npz
# 查询: query → 远程 /encode_text → 与 .npz 的 image embedding 矩阵算 cosine → top-K
# =============================================================================

class RemoteVisualRetriever:
    """和 hypervideo.visual_retriever.VisualRetriever 同接口, 但 encoder 走远程.

    index_path: 由 hypervideo.visual_indexing 产生的 .npz, 至少含
                'embeddings' (N, D), 'meta' (json string list 或 object array)
    """

    def __init__(self, visual_index_path: str, server_url: str):
        from hypervideo.visual_indexing import load_visual_index
        self.embeddings, self.meta, self.backbone, self.dim = load_visual_index(visual_index_path)
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-8
        self.embeddings_norm = self.embeddings / norms
        # 按 day 分桶
        self.day_to_idx: Dict[int, List[int]] = {}
        for i, m in enumerate(self.meta):
            self.day_to_idx.setdefault(m.get("day"), []).append(i)
        self.encoder = RemoteVisualEncoder(server_url)
        if self.encoder.dim and self.encoder.dim != self.dim:
            logger.warning(
                f"[remote-vr] dim mismatch: index dim={self.dim} vs server dim={self.encoder.dim}; "
                f"results may be wrong (backbone mismatch?)"
            )
        logger.info(
            f"[remote-vr] {len(self.meta)} segments, backbone={self.backbone}, dim={self.dim}"
        )

    def search(
        self,
        query: str,
        days: Optional[List[int]] = None,
        top_k: int = 12,
    ) -> List[Tuple[int, float, dict]]:
        if days:
            cand = []
            for d in days:
                cand.extend(self.day_to_idx.get(d, []))
            if not cand:
                return []
        else:
            cand = list(range(len(self.meta)))
        try:
            q = self.encoder.encode_text(query)
        except Exception as e:
            logger.warning(f"[remote-vr] encode_text failed: {e}")
            return []
        q = q / (np.linalg.norm(q) + 1e-8)
        cand_arr = np.array(cand)
        sub_emb = self.embeddings_norm[cand_arr]
        sims = sub_emb @ q
        if top_k >= len(sims):
            order = np.argsort(-sims)
        else:
            top_idx = np.argpartition(-sims, top_k - 1)[:top_k]
            order = top_idx[np.argsort(-sims[top_idx])]
        out = []
        for local_i in order[:top_k]:
            global_i = cand[local_i]
            out.append((int(global_i), float(sims[local_i]), self.meta[global_i]))
        return out

    def get_episode_ids(self, search_results):
        seen, out = set(), []
        for _, _, m in search_results:
            eid = m.get("episode_id")
            if eid and eid not in seen:
                seen.add(eid)
                out.append(eid)
        return out


# =============================================================================
# 远程 VLM 重写 caption (query-aware)
#
# 调 OpenAI-compatible /v1/chat/completions, vLLM Qwen3-VL 已经支持.
# 输入: List[image_b64] + query, 输出: query-aware 重新写的 caption 文本
# =============================================================================

QUERY_AWARE_REWRITE_PROMPT = """\
You are looking at {n_frames} consecutive video frames from a first-person daily-life
video (EgoLife). The user has asked the following question, and the retrieval pipeline
already chose THESE FRAMES as visually most relevant. Your job is to look at the frames
and write a focused, factual description that specifically addresses what the question
is asking about — do NOT write a generic frame-by-frame caption.

QUESTION:
{query}

INSTRUCTIONS:
1. Read the frames carefully and look for visual evidence directly relevant to the
   question (objects, people's clothing/hair, counts, on-screen text, actions, time-of-day).
2. Write 3-5 sentences. Lead with the most question-relevant detail.
3. If the question asks for a count, give an exact integer when ≤10 visible.
4. If the question asks about color/clothing/text, quote the exact value verbatim.
5. If the frames do NOT actually contain the answer, say so explicitly:
   "The frames do not show <X>".
6. Do NOT invent details that are not visible. Hallucination is worse than abstention.
7. Output plain text, no JSON, no markdown headers.
"""


def rewrite_captions_via_remote_vlm(
    *,
    frames_b64: List[str],
    query: str,
    vlm_base_url: str,
    vlm_model: str,
    api_key: str = "EMPTY",
    max_tokens: int = 512,
    timeout: float = 90.0,
) -> Optional[str]:
    """给定一组连续帧 + query, 调远程 OpenAI-compatible VLM 重写 caption.

    返回纯文本 caption, 失败返回 None.
    """
    if not frames_b64:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        logger.error("[remote-rewrite] openai SDK not installed; pip install openai")
        return None

    client = OpenAI(base_url=vlm_base_url, api_key=api_key, timeout=timeout)

    # 构造 multimodal user message: 文本 prompt + 多张图
    content: List[Dict[str, Any]] = [
        {"type": "text",
         "text": QUERY_AWARE_REWRITE_PROMPT.format(
             n_frames=len(frames_b64), query=query.strip())},
    ]
    for b in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b}"},
        })

    try:
        resp = client.chat.completions.create(
            model=vlm_model,
            messages=[{"role": "user", "content": content}],
            max_tokens=max_tokens,
            temperature=0.0,
        )
    except Exception as e:
        logger.warning(f"[remote-rewrite] VLM call failed: {e}")
        return None

    try:
        text = resp.choices[0].message.content
    except Exception as e:
        logger.warning(f"[remote-rewrite] resp parse failed: {e}")
        return None
    return (text or "").strip() or None


# =============================================================================
# CLI smoke test
# =============================================================================

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=os.environ.get("VISUAL_SERVER_URL", "http://10.0.0.3:9090"))
    ap.add_argument("--text", default="a girl in a red dress holding a phone")
    args = ap.parse_args()
    enc = RemoteVisualEncoder(args.server)
    emb = enc.encode_text(args.text)
    print(f"backbone={enc.backbone} dim={enc.dim} emb_shape={emb.shape} norm={np.linalg.norm(emb):.3f}")
