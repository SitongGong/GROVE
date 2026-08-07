"""Visual embedding 索引: 5s 抽帧 + VLM2Vec V2.0 编码 + cosine 0.95 去重 + 并入 episode.

输入: 现有 hypergraph (含 episode.time_span/start_seconds/end_seconds/day) +
      原始视频目录 (EgoLife/egolife/<user>/DAY{N}/*.mp4)

输出: visual_index.npz
  - frame_embeddings: (M, D) float32 (M = 去重后 segments)
  - segment_meta: List[{day, start_sec, end_sec, rep_frame_idx, parent_episode_id?}]

设计:
  Step 1: 解析 hypergraph episode 列表, 推断每个 episode 对应的视频文件 (DAY 内有多个 30s clip)
  Step 2: 对每个 episode, 用 ffmpeg 每 5s 抽 1 帧 → PIL Image list
  Step 3: 用 VLM2Vec V2.0 encode_image 批量编码 → (n_frames, D)
  Step 4: 滑窗去重: 相邻 frame cosine > 0.95 -> 合并, 取第一帧 embedding 当代表
  Step 5: 把每个 visual segment 关联到 parent episode_id (按时间戳匹配)
  Step 6: 保存为 npz + json

参考 MAGIC-video/preprocess/egolife/visual/extract_visual_features.py.

CLI:
  python -m hypervideo.visual_indexing \\
    --hypergraph /path/to/hypergraph.json \\
    --video_root ${DATA_ROOT}/EgoLife/egolife \\
    --user_id A1_JAKE \\
    --output /path/to/visual_index.npz \\
    --frame_interval_sec 5 \\
    --dedup_cos_thresh 0.95 \\
    --max_days 1   # 只处理前 N 天 (调试用)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)


# =============================================================================
# Step 1: 把 hypergraph episode 映射到原视频 clip
# =============================================================================

def _parse_episode_time(time_span: str) -> Tuple[int, int, int, int, int]:
    """time_span = '1-11:09:42-11:09:59' -> (day, start_sec_in_day, end_sec_in_day,
    start_HHMMSS_int, end_HHMMSS_int)."""
    m = re.match(r'(\d+)-(\d+):(\d+):(\d+)-(\d+):(\d+):(\d+)', time_span)
    if not m:
        raise ValueError(f"bad time_span: {time_span}")
    day = int(m.group(1))
    sh, sm, ss = int(m.group(2)), int(m.group(3)), int(m.group(4))
    eh, em, es = int(m.group(5)), int(m.group(6)), int(m.group(7))
    start_sec = sh * 3600 + sm * 60 + ss
    end_sec = eh * 3600 + em * 60 + es
    start_HHMMSS = sh * 10000 + sm * 100 + ss
    end_HHMMSS = eh * 10000 + em * 100 + es
    return day, start_sec, end_sec, start_HHMMSS, end_HHMMSS


def _find_clip_for_episode(
    video_root: str, user_id: str, day: int, start_sec_in_day: int
) -> Optional[Tuple[str, int]]:
    """对给定 episode 起始秒, 找到包含它的 30s clip 文件 + 起始秒.

    clip 文件命名: DAY{N}_{USER}_HHMMSSFF.mp4 (FF = 帧号, 8位)
    e.g. DAY1_A1_JAKE_11094208.mp4 -> 11:09:42 (frame 08)
    每个 clip 30 秒.
    """
    day_dir = os.path.join(video_root, user_id, f"DAY{day}")
    if not os.path.isdir(day_dir):
        return None
    # 列出 clip 起始秒, 找到 <= start_sec 的最大那个
    candidates = []
    for fname in os.listdir(day_dir):
        m = re.match(rf'DAY{day}_{user_id}_(\d{{8}})\.mp4', fname)
        if not m:
            continue
        ts_str = m.group(1)  # 11094208 = 11:09:42:08
        hh = int(ts_str[0:2])
        mm = int(ts_str[2:4])
        ss = int(ts_str[4:6])
        # ff = int(ts_str[6:8])  # 帧号, 我们忽略
        clip_start_sec = hh * 3600 + mm * 60 + ss
        candidates.append((clip_start_sec, fname))
    candidates.sort()
    # 找 clip_start <= start_sec_in_day < clip_start + 30
    for clip_start, fname in reversed(candidates):
        if clip_start <= start_sec_in_day < clip_start + 30:
            return os.path.join(day_dir, fname), clip_start
    # 兜底: 没找到精确匹配, 取最近的
    if candidates and start_sec_in_day >= candidates[0][0]:
        # 找最大的 <= start_sec_in_day
        for clip_start, fname in reversed(candidates):
            if clip_start <= start_sec_in_day:
                return os.path.join(day_dir, fname), clip_start
    return None


# =============================================================================
# Step 2: 抽帧 (ffmpeg)
# =============================================================================

def _extract_frames_for_episode(
    clip_path: str,
    clip_start_sec: int,
    episode_start_sec: int,
    episode_end_sec: int,
    interval_sec: int,
    tmp_dir: str,
) -> List[str]:
    """从 clip 文件抽帧, 范围 [episode_start, episode_end], 每 interval_sec 一帧.

    返回抽取的 jpg 文件路径列表 (有序).
    """
    import subprocess
    os.makedirs(tmp_dir, exist_ok=True)
    # episode 起止在 clip 内的相对秒
    rel_start = max(0, episode_start_sec - clip_start_sec)
    rel_end = min(30, episode_end_sec - clip_start_sec)
    if rel_end <= rel_start:
        return []
    duration = rel_end - rel_start
    # ffmpeg -ss <rel_start> -i clip -t <duration> -vf fps=1/interval <out_%03d.jpg>
    out_pattern = os.path.join(tmp_dir, "frame_%03d.jpg")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", str(rel_start),
        "-i", clip_path,
        "-t", str(duration),
        "-vf", f"fps=1/{interval_sec}",
        "-q:v", "2",
        out_pattern,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except Exception as e:
        logger.warning(f"  ffmpeg failed for {clip_path}: {e}")
        return []
    # 收集
    frames = sorted([os.path.join(tmp_dir, f) for f in os.listdir(tmp_dir)
                     if f.startswith('frame_') and f.endswith('.jpg')])
    return frames


# =============================================================================
# Step 3 + 4: VLM2Vec 编码 + 去重
# =============================================================================

class RemoteVisualEncoder:
    """通过 HTTP 调用远程 GPU 机器上的 visual encoder server.

    用法:
      enc = RemoteVisualEncoder(server_url='http://10.0.0.3:9090')
      embs = enc.encode_images([path1, path2, ...])  -> (N, D)
      emb = enc.encode_text('a girl in red dress')   -> (D,)
    """

    def __init__(self, server_url: str, timeout: int = 60):
        import requests
        self.server_url = server_url.rstrip('/')
        self.timeout = timeout
        # 探测健康 + 获取 backbone/dim
        r = requests.get(f"{self.server_url}/health", timeout=10)
        r.raise_for_status()
        info = r.json()
        self.backbone = info['backbone']
        self.dim = info['dim']
        logger.info(f"remote encoder OK: {self.server_url} backbone={self.backbone} dim={self.dim}")

    def encode_images(self, image_paths, batch_size: int = 16):
        import numpy as np
        import requests, base64
        all_embs = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i+batch_size]
            b64_list = []
            for p in batch:
                with open(p, 'rb') as f:
                    b64_list.append(base64.b64encode(f.read()).decode())
            r = requests.post(
                f"{self.server_url}/encode_image_batch",
                json={"image_b64_list": b64_list},
                timeout=self.timeout,
            )
            r.raise_for_status()
            all_embs.append(np.array(r.json()['embeddings'], dtype=np.float32))
        return np.concatenate(all_embs, axis=0)

    def encode_text(self, query: str):
        import numpy as np
        import requests
        r = requests.post(
            f"{self.server_url}/encode_text",
            json={"text": query},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return np.array(r.json()['embedding'], dtype=np.float32)

    def encode_window(self, frame_b64_list: List[str], fps: float = 1.0,
                       nframes: int = 6):
        """6 帧 base64 列表 → 1 个 window-level embedding. 跟 mmlifelong_processing
        的 caption window 一致 (window_frames=6, interval=5s)."""
        import numpy as np, requests
        r = requests.post(
            f"{self.server_url}/encode_window",
            json={"frame_b64_list": frame_b64_list,
                  "fps": fps, "nframes": nframes},
            timeout=max(self.timeout, 120),  # 视频编码慢一点
        )
        r.raise_for_status()
        return np.array(r.json()['embedding'], dtype=np.float32)


class VLM2VecEncoder:
    """简单包装. 如果有 remote_url 优先用 HTTP, 否则尝试 VLM2Vec 本地,
    再 fallback 到 SigLIP / CLIP 本地.

    encode_images(paths) -> (N, D) np.ndarray.
    """

    def __init__(self, prefer_vlm2vec: bool = True, device: str = "cuda",
                 remote_url: str = None):
        self.device = device
        self.backbone = None
        self.dim = None
        # 1. 优先远程
        if remote_url:
            try:
                self._remote = RemoteVisualEncoder(remote_url)
                self.backbone = self._remote.backbone
                self.dim = self._remote.dim
                self._mode = "remote"
                return
            except Exception as e:
                logger.warning(f"remote encoder {remote_url} unavailable ({e}), trying local")
        self._mode = "local"
        # 2. 本地优先 VLM2Vec
        if prefer_vlm2vec:
            try:
                self._load_vlm2vec()
                return
            except Exception as e:
                logger.warning(f"VLM2Vec load failed ({e}), falling back to SigLIP")
        self._load_siglip()

    def _load_vlm2vec(self):
        # 加载 VLM2Vec V2.0 (复用 MAGIC 的 wrapper, 如果路径可达)
        sys.path.insert(0, '${DATA_ROOT}/MAGIC-video/src')
        from worldmm.embedding.vlm2vecv2 import VLM2VecV2EmbeddingModel  # type: ignore
        self.model = VLM2VecV2EmbeddingModel(
            model_name="VLM2Vec/VLM2Vec-V2.0",
            device=self.device,
        )
        self.backbone = "vlm2vec"
        self.dim = 3584
        logger.info("VLM2Vec V2.0 loaded.")

    def _load_siglip(self):
        from transformers import AutoModel, AutoProcessor
        import torch
        model_id = "google/siglip2-base-patch16-512"
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()
        self.torch = torch
        self.backbone = "siglip"
        self.dim = 768
        logger.info(f"SigLIP fallback loaded: {model_id}")

    def encode_images(self, image_paths: List[str], batch_size: int = 8) -> np.ndarray:
        if self._mode == "remote":
            return self._remote.encode_images(image_paths, batch_size=max(batch_size, 16))
        if self.backbone == "vlm2vec":
            from PIL import Image
            embs = []
            for i in range(0, len(image_paths), batch_size):
                batch = image_paths[i:i+batch_size]
                imgs = [Image.open(p).convert('RGB') for p in batch]
                # VLM2Vec encode_image 一次一张
                for img in imgs:
                    v = self.model.encode_image(img)  # (1, D)
                    embs.append(v[0] if hasattr(v, 'shape') and v.ndim == 2 else v)
            return np.stack(embs)
        else:
            # SigLIP
            import torch
            from PIL import Image
            embs = []
            for i in range(0, len(image_paths), batch_size):
                batch_paths = image_paths[i:i+batch_size]
                imgs = [Image.open(p).convert('RGB') for p in batch_paths]
                inputs = self.processor(images=imgs, return_tensors='pt').to(self.device)
                with torch.no_grad():
                    feats = self.model.get_image_features(**inputs)
                # get_image_features 返回纯 tensor; 但极少数 transformers 版本可能返回 dataclass
                if hasattr(feats, 'pooler_output'):
                    feats = feats.pooler_output
                elif hasattr(feats, 'image_embeds'):
                    feats = feats.image_embeds
                feats = feats / feats.norm(dim=-1, keepdim=True)
                embs.append(feats.cpu().numpy())
            return np.concatenate(embs, axis=0)

    def encode_window(self, frame_b64_list: List[str],
                       fps: float = 1.0, nframes: int = 6) -> np.ndarray:
        """6 帧 base64 → 1 个 window-level embedding. 仅 remote 模式支持
        (本地 VLM2Vec 也可以但要拼 mp4, 当前只走 remote)."""
        if self._mode == "remote":
            return self._remote.encode_window(frame_b64_list, fps=fps, nframes=nframes)
        raise NotImplementedError(
            "encode_window only supported in remote mode for now. "
            "Pass --remote_url <server>."
        )

    def encode_text(self, query: str) -> np.ndarray:
        if self._mode == "remote":
            return self._remote.encode_text(query)
        if self.backbone == "vlm2vec":
            v = self.model.encode_text(query)
            return v[0] if hasattr(v, 'shape') and v.ndim == 2 else v
        else:
            import torch
            inputs = self.processor(text=[query], return_tensors='pt',
                                    padding='max_length').to(self.device)
            with torch.no_grad():
                feats = self.model.get_text_features(**inputs)
            if hasattr(feats, 'pooler_output'):
                feats = feats.pooler_output
            elif hasattr(feats, 'text_embeds'):
                feats = feats.text_embeds
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats.cpu().numpy()[0]


def _dedup_consecutive(
    embeddings: np.ndarray,
    cos_thresh: float = 0.95,
) -> List[int]:
    """对 (N, D) embeddings 按顺序去重: 若相邻 i 与 i-1 cosine > thresh, 跳过 i.

    返回保留的 index 列表.
    Note: 这是"代表帧合并", 不是聚类. 同场景多帧 -> 第 1 帧代表整段.
    """
    if len(embeddings) == 0:
        return []
    # 归一化
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    e_norm = embeddings / norms
    keep = [0]
    last_kept_emb = e_norm[0]
    for i in range(1, len(embeddings)):
        sim = float(np.dot(last_kept_emb, e_norm[i]))
        if sim < cos_thresh:
            keep.append(i)
            last_kept_emb = e_norm[i]
    return keep


# =============================================================================
# Step 5: 主流程
# =============================================================================

def build_visual_index(
    hypergraph_path: str,
    video_root: str,
    user_id: str,
    output_path: str,
    frame_interval_sec: int = 5,
    dedup_cos_thresh: float = 0.95,
    max_days: int = 0,
    tmp_root: str = "/tmp/visual_indexing_frames",
    device: str = "cuda",
    write_to_hypergraph: bool = False,
    hypergraph_out_path: Optional[str] = None,
    remote_encoder_url: Optional[str] = None,
):
    """离线后处理: 对 hypergraph 中每个 episode, 按 5s 窗口抽帧 + encode + 去重.

    Args:
        write_to_hypergraph: 若 True, 把 VisualClipNode + EpisodeWindowHyperedge 写入
                             hypergraph_out_path 的新 hypergraph.json
                             (visual embedding 仍存 .npz, hypergraph 只存 id+metadata)
        hypergraph_out_path: 新 hypergraph 路径; None 时不写入, 仅生成 npz
    """
    import uuid
    with open(hypergraph_path) as f:
        hg_dict = json.load(f)
    episodes = hg_dict['episodes']
    logger.info(f"loaded {len(episodes)} episodes from {hypergraph_path}")

    # 按 day 过滤
    eps_filtered = []
    for eid, e in episodes.items():
        day = e.get('day')
        if not isinstance(day, int):
            continue
        if max_days > 0 and day > max_days:
            continue
        eps_filtered.append((eid, e))
    eps_filtered.sort(key=lambda kv: kv[1].get('start_seconds', 0))
    logger.info(f"filtered to {len(eps_filtered)} episodes (max_days={max_days or 'ALL'})")

    encoder = VLM2VecEncoder(
        prefer_vlm2vec=True, device=device, remote_url=remote_encoder_url,
    )
    logger.info(f"encoder={encoder.backbone} dim={encoder.dim} "
                f"(remote={'yes' if remote_encoder_url else 'no'})")

    all_embeddings: List[np.ndarray] = []
    all_meta: List[dict] = []
    # 新增: 收集 visual_clips + episode_window_hyperedges 待写回 hypergraph
    new_visual_clips: Dict[str, dict] = {}
    new_window_hyperedges: Dict[str, dict] = {}
    t0 = time.time()

    for idx, (eid, e) in enumerate(eps_filtered):
        try:
            day, ep_start_sec, ep_end_sec, _, _ = _parse_episode_time(e['time_span'])
        except Exception as ex:
            logger.warning(f"skip episode {eid}: parse time_span error {ex}")
            continue

        # ★ 关键改动: 用 frame_captions 的窗口边界, 不是 episode 边界
        # 每个 frame_caption 是一个 5s 窗口, visual embedding 应该对齐到它
        fc_list = e.get('frame_captions') or []
        if isinstance(fc_list, str):
            try:
                fc_list = json.loads(fc_list)
            except Exception:
                fc_list = []
        if not fc_list:
            logger.warning(f"  ep {eid}: no frame_captions, skip")
            continue

        # 找视频 clip
        clip = _find_clip_for_episode(video_root, user_id, day, ep_start_sec)
        if clip is None:
            logger.warning(f"skip episode {eid}: no clip found for day{day} sec={ep_start_sec}")
            continue
        clip_path, clip_start = clip

        # 抽帧 (覆盖整个 episode 范围)
        tmp_dir = os.path.join(tmp_root, eid[:8])
        frames = _extract_frames_for_episode(
            clip_path, clip_start, ep_start_sec, ep_end_sec,
            frame_interval_sec, tmp_dir,
        )
        if not frames:
            continue

        # 编码
        try:
            embs = encoder.encode_images(frames, batch_size=8)
        except Exception as ex:
            logger.warning(f"encode failed for {eid}: {ex}")
            continue

        # 去重 (相邻 cosine > thresh 视为同场景)
        keep_idx = _dedup_consecutive(embs, dedup_cos_thresh)

        # 把保留的帧, 按它们的时间位置匹配到 frame_caption 窗口
        # frame i 对应秒 = ep_start_sec + i * interval_sec
        episode_visual_clip_ids: List[str] = []
        for k_local, k in enumerate(keep_idx):
            seg_start = ep_start_sec + k * frame_interval_sec
            if k_local + 1 < len(keep_idx):
                seg_end = ep_start_sec + keep_idx[k_local + 1] * frame_interval_sec
            else:
                seg_end = ep_end_sec
            # 找该秒在哪个 frame_caption 窗口
            matched_caption = ""
            matched_ts = ""
            for fc in fc_list:
                fts = fc.get('frame_time_span', '')
                ftm = re.match(r'DAY\d+-(\d+):(\d+):(\d+)-(\d+):(\d+):(\d+)', fts)
                if ftm:
                    fs = int(ftm.group(1))*3600+int(ftm.group(2))*60+int(ftm.group(3))
                    fe = int(ftm.group(4))*3600+int(ftm.group(5))*60+int(ftm.group(6))
                    if fs <= seg_start < fe:
                        matched_caption = fc.get('caption', '')
                        matched_ts = fts
                        break
            clip_uuid = str(uuid.uuid4())
            all_embeddings.append(embs[k])
            all_meta.append({
                'visual_clip_id': clip_uuid,
                'episode_id': eid,
                'day': day,
                'start_sec_in_day': seg_start,
                'end_sec_in_day': seg_end,
                'frame_time_span': matched_ts,
            })
            episode_visual_clip_ids.append(clip_uuid)
            if write_to_hypergraph:
                new_visual_clips[clip_uuid] = {
                    'id': clip_uuid,
                    'day': day,
                    'start_seconds': float(seg_start),
                    'end_seconds': float(seg_end),
                    'frame_time_span': matched_ts,
                    'caption_text': matched_caption,
                    'parent_episode_id': eid,
                    'visual_embedding_dim': int(encoder.dim),
                }
        if write_to_hypergraph and episode_visual_clip_ids:
            wh_id = f"wh_{uuid.uuid4().hex[:12]}"
            new_window_hyperedges[wh_id] = {
                'id': wh_id,
                'episode_id': eid,
                'relation': {cid: f"window_{i}" for i, cid in enumerate(episode_visual_clip_ids)},
                'weights': None,
            }
            # 双向: 更新 episode.window_hyperedge_id
            if eid in episodes:
                episodes[eid]['window_hyperedge_id'] = wh_id

        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

        if (idx + 1) % 50 == 0:
            logger.info(f"  progress {idx+1}/{len(eps_filtered)} "
                        f"({100*(idx+1)/len(eps_filtered):.0f}%), "
                        f"segments={len(all_meta)}, elapsed={time.time()-t0:.0f}s")

    if not all_embeddings:
        logger.error("No embeddings produced!")
        return
    # 保存 npz (始终)
    arr = np.stack(all_embeddings).astype(np.float32)
    np.savez_compressed(
        output_path,
        embeddings=arr,
        meta=np.array([json.dumps(m) for m in all_meta], dtype=object),
        backbone=np.array([encoder.backbone]),
        dim=np.array([encoder.dim]),
    )
    logger.info(f"npz saved: {len(all_meta)} segments -> {output_path}")

    # 保存 hypergraph (可选)
    if write_to_hypergraph and hypergraph_out_path:
        hg_dict.setdefault('visual_clips', {})
        hg_dict['visual_clips'].update(new_visual_clips)
        hg_dict.setdefault('episode_window_hyperedges', {})
        hg_dict['episode_window_hyperedges'].update(new_window_hyperedges)
        # episodes 字段已 in-place 更新 (window_hyperedge_id)
        with open(hypergraph_out_path, 'w') as f:
            json.dump(hg_dict, f, ensure_ascii=False, indent=2)
        logger.info(f"hypergraph updated: +{len(new_visual_clips)} visual_clips, "
                    f"+{len(new_window_hyperedges)} window_hyperedges -> {hypergraph_out_path}")
    logger.info(f"DONE in {time.time()-t0:.0f}s")


def _extract_frames_b64_at_timestamps(
    clip_path: str, ts_seconds: List[float], tmp_dir: str = None,
) -> List[str]:
    """对 clip 在指定的多个秒数 (相对 clip 起始) 各抽 1 帧, 返回 base64 list.

    用 moviepy 一次打开 VideoFileClip, 按 ts 取帧, 转 JPEG bytes → base64.
    比 ffmpeg subprocess 每帧一次重启更快, 也不依赖系统 ffmpeg 命令.
    (moviepy 内部用 imageio-ffmpeg, conda env 里已经有)
    """
    import base64
    import io
    from PIL import Image
    try:
        from moviepy.editor import VideoFileClip
    except Exception as e:
        logger.warning(f"moviepy import failed: {e}")
        return []

    out_b64s: List[str] = []
    try:
        clip = VideoFileClip(clip_path)
    except Exception as e:
        logger.warning(f"  open clip failed {clip_path}: {e}")
        return []
    try:
        dur = float(clip.duration or 0)
        for t in ts_seconds:
            # clip 边界保护 (太靠近 dur 末尾 get_frame 可能挂)
            t_safe = max(0.0, min(t, max(0.0, dur - 0.05)))
            try:
                frame = clip.get_frame(t_safe)
            except Exception as e:
                logger.warning(f"  get_frame @t={t_safe:.2f}s failed: {e}")
                continue
            # frame: ndarray (H,W,3) uint8
            img = Image.fromarray(frame)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            out_b64s.append(base64.b64encode(buf.getvalue()).decode())
    finally:
        try: clip.close()
        except: pass
    return out_b64s


def _extract_frames_b64_in_range(
    clip_path: str, rel_start: float, rel_end: float, n_frames: int,
    tmp_dir: str,
) -> List[str]:
    """在 clip 的 [rel_start, rel_end] 秒范围内均匀抽 n_frames 帧, 返回 base64 list."""
    import subprocess, base64
    os.makedirs(tmp_dir, exist_ok=True)
    duration = rel_end - rel_start
    if duration <= 0:
        return []
    # 用 -frames:v N 强制取 N 帧, 内部按 fps 均匀
    fps = max(n_frames / duration, 0.1)
    out_pattern = os.path.join(tmp_dir, "f_%03d.jpg")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{rel_start:.3f}",
        "-i", clip_path,
        "-t", f"{duration:.3f}",
        "-vf", f"fps={fps}",
        "-frames:v", str(n_frames),
        "-q:v", "3",
        out_pattern,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except Exception as e:
        logger.warning(f"  ffmpeg in-range failed for {clip_path} [{rel_start},{rel_end}]: {e}")
        return []
    paths = sorted([os.path.join(tmp_dir, f) for f in os.listdir(tmp_dir)
                    if f.startswith('f_') and f.endswith('.jpg')])
    paths = paths[:n_frames]
    out = []
    for p in paths:
        with open(p, 'rb') as f:
            out.append(base64.b64encode(f.read()).decode())
    # cleanup
    for p in paths:
        try: os.remove(p)
        except: pass
    return out


def build_visual_index_clip_level(
    *,
    hypergraph_path: str,
    video_root: str,
    user_id: str,
    output_path: str,
    days: List[int],
    remote_url: str,
    interval_seconds: float = 5.0,
    window_frames: int = 6,
    write_to_hypergraph: bool = False,
    hypergraph_out_path: Optional[str] = None,
):
    """Clip-level visual indexing, 跟 mmlifelong_processing.caption_clip_fn 完全对齐:

    对每个 EgoLife clip 文件:
      1. sample_frames_by_interval(interval_seconds=5) → 全部 base64 帧 + time_ranges
      2. 按 window_frames=6 切 window (= 30s/window)
      3. 每 window 调远程 /encode_window → 1 个 embedding
      4. 把 window 通过 (day, win_start_sec) 关联到 hypergraph 中相应 episode

    跟旧版 frame-level 抽帧 + 去重的 build_visual_index 区别:
      - clip-level 遍历 (跟 mmlifelong 的 v3 pipeline 一致)
      - 1 window = 1 embedding (而非 5s/帧 多 embedding)
      - 不去重 (每个 window 都保留)
      - 必须用 remote_url (本地不实现 encode_window)
    """
    import uuid
    from collections import defaultdict
    from videorag.video_processing import (
        sample_frames_by_interval, _timestamp_num_to_seconds,
    )
    from hypervideo.mmlifelong_processing import (
        _list_egolife_clips_for_day, _parse_egolife_clip_start_seconds,
    )
    from hypervideo.ovobench_hyper_processing import _seconds_to_hms

    # 1) 加载 hypergraph + episode 时间索引
    with open(hypergraph_path) as f:
        hg_dict = json.load(f)
    episodes = hg_dict['episodes']
    ep_by_day: Dict[int, List[dict]] = defaultdict(list)
    for eid, e in episodes.items():
        d = e.get('day')
        if not isinstance(d, int):
            continue
        ep_by_day[d].append({
            'id': eid,
            'start': float(e.get('start_seconds', 0.0)),
            'end': float(e.get('end_seconds', 0.0)),
        })
    for d in ep_by_day:
        ep_by_day[d].sort(key=lambda x: x['start'])
    logger.info(f"loaded {len(episodes)} episodes across days {sorted(ep_by_day.keys())}")

    # 2) 列 clip metas (跟 mmlifelong_processing.get_sub_videos_for_dataset week 分支一致)
    clip_metas: List[Tuple[str, str, int, int]] = []
    for d in days:
        for cp in _list_egolife_clips_for_day(video_root, user_id, d):
            cs = _parse_egolife_clip_start_seconds(cp)
            sub_id = os.path.splitext(os.path.basename(cp))[0]
            clip_metas.append((sub_id, cp, d, cs))
    logger.info(f"found {len(clip_metas)} clips for days={days}")
    if not clip_metas:
        raise FileNotFoundError(f"no clips under {video_root}/{user_id}/DAY{days}")

    # 3) 远程 encoder
    encoder = VLM2VecEncoder(
        prefer_vlm2vec=True, remote_url=remote_url,
    )
    if encoder._mode != "remote":
        raise RuntimeError("clip-level indexing requires remote_url to a running encoder server")
    logger.info(f"encoder remote: backbone={encoder.backbone} dim={encoder.dim}")

    # 4) 主循环
    all_embeddings: List[np.ndarray] = []
    all_meta: List[dict] = []
    new_visual_clips: Dict[str, dict] = {}
    new_window_hyperedges: Dict[str, dict] = {}
    ep_to_clip_ids: Dict[str, List[str]] = defaultdict(list)
    t0 = time.time()
    n_windows_total = 0

    for clip_idx, (sub_id, cp, day, clip_start_sec) in enumerate(clip_metas):
        if not os.path.exists(cp):
            logger.warning(f"clip missing: {cp}")
            continue
        try:
            frames_b64, _, time_ranges = sample_frames_by_interval(
                cp, interval_seconds=interval_seconds,
                output_format='base64', time_span_info=None,
            )
        except Exception as e:
            logger.warning(f"sample_frames failed for {sub_id}: {e}")
            continue
        n_frames = len(frames_b64)
        if n_frames == 0:
            continue
        n_w = (n_frames + window_frames - 1) // window_frames

        for w_idx in range(n_w):
            s = w_idx * window_frames
            e = min(s + window_frames, n_frames)
            wfb64 = frames_b64[s:e]
            wranges = time_ranges[s:e]
            # 相对秒 -> DAY 绝对秒 (加 clip_start_sec)
            ws = _timestamp_num_to_seconds(wranges[0]['start']) + clip_start_sec
            we = _timestamp_num_to_seconds(wranges[-1]['end']) + clip_start_sec
            win_ts = f"{day}-{_seconds_to_hms(ws)}-{_seconds_to_hms(we)}"

            # 找属于哪个 episode (ws 落在哪个 ep 的 [start, end) 内)
            matched_eid = ""
            for ep in ep_by_day.get(day, []):
                if ep['start'] <= ws < ep['end']:
                    matched_eid = ep['id']
                    break

            # 调远程 /encode_window
            try:
                emb = encoder.encode_window(wfb64, fps=1.0, nframes=len(wfb64))
            except Exception as ex:
                logger.warning(f"encode_window failed: {sub_id} w{w_idx} {ws}-{we}s: {ex}")
                continue

            clip_uuid = f"vc_{uuid.uuid4().hex[:12]}"
            all_embeddings.append(emb.astype(np.float32))
            all_meta.append({
                'id': clip_uuid,
                'episode_id': matched_eid,
                'day': day,
                'start_sec_in_day': float(ws),
                'end_sec_in_day': float(we),
                'frame_time_span': win_ts,
                'n_input_frames': int(len(wfb64)),
            })
            n_windows_total += 1
            if write_to_hypergraph:
                new_visual_clips[clip_uuid] = {
                    'id': clip_uuid, 'day': day,
                    'start_seconds': float(ws), 'end_seconds': float(we),
                    'frame_time_span': win_ts,
                    'caption_text': '',  # 后续可注入对应 frame_caption
                    'parent_episode_id': matched_eid,
                    'visual_embedding_dim': int(encoder.dim),
                }
                if matched_eid:
                    ep_to_clip_ids[matched_eid].append(clip_uuid)

        if (clip_idx + 1) % 20 == 0:
            logger.info(
                f"  progress {clip_idx+1}/{len(clip_metas)} clips, "
                f"{n_windows_total} windows, elapsed {time.time()-t0:.0f}s"
            )

    if not all_embeddings:
        logger.error("No embeddings produced!")
        return

    # 5) 保存 npz
    arr = np.stack(all_embeddings)
    np.savez_compressed(
        output_path,
        embeddings=arr,
        meta=np.array([json.dumps(m) for m in all_meta], dtype=object),
        backbone=np.array([encoder.backbone]),
        dim=np.array([encoder.dim]),
    )
    logger.info(f"npz saved: {n_windows_total} windows ({arr.shape}) -> {output_path}")

    # 6) 写回 hypergraph (episode_window_hyperedges)
    if write_to_hypergraph and hypergraph_out_path:
        for eid, cids in ep_to_clip_ids.items():
            wh_id = f"wh_{uuid.uuid4().hex[:12]}"
            new_window_hyperedges[wh_id] = {
                'id': wh_id, 'episode_id': eid,
                'relation': {cid: f"window_{i}" for i, cid in enumerate(cids)},
                'weights': None,
            }
            if eid in episodes:
                episodes[eid]['window_hyperedge_id'] = wh_id
        hg_dict.setdefault('visual_clips', {}).update(new_visual_clips)
        hg_dict.setdefault('episode_window_hyperedges', {}).update(new_window_hyperedges)
        with open(hypergraph_out_path, 'w') as f:
            json.dump(hg_dict, f, ensure_ascii=False, indent=2)
        logger.info(
            f"hypergraph updated: +{len(new_visual_clips)} visual_clips, "
            f"+{len(new_window_hyperedges)} window_hyperedges -> {hypergraph_out_path}"
        )

    logger.info(f"DONE in {time.time()-t0:.0f}s")


def build_visual_index_aligned_to_frame_captions(
    *,
    hypergraph_path: str,
    video_root: str,
    user_id: str,
    output_path: str,
    days: List[int],
    remote_url: str,
    frames_per_caption: int = 6,
    write_to_hypergraph: bool = False,
    hypergraph_out_path: Optional[str] = None,
    tmp_root: str = "/tmp/visual_idx_aligned",
    max_episodes: int = 0,  # >0 时只跑前 N 个 episode (debug)
    reuse_from: Optional[str] = None,  # 已有 npz 路径, 同 window_time_span 复用 embedding
):
    """**Window-对齐版**: 每个 visual embedding 对应一个 window_time_span (30s/window).

    流程: 对每 episode:
      1. 把 frame_captions 按 window_time_span 分组 (一个 window 通常含 6 个 fc, 5s 各 1 帧)
      2. 该 window 的多个 fc 各自 frame_time_span 是 5s 范围
      3. 对每个 fc 在 EgoLife clip 内抽 1 帧 (中心位置) → window 总共 6 帧
      4. 调远程 /encode_window → 1 个 embedding 对应该 window_time_span
      5. visual_clip 节点 = {id, day, start/end=win_ts 范围, window_time_span,
                            frame_captions=[fc.frame_time_span list], parent_episode_id}

    输出:
      - .npz 一对一对应 (episode, window_time_span)
      - 若 write_to_hypergraph: 写回 visual_clips + episode_window_hyperedges
    """
    import re as _re
    import uuid
    import shutil
    from collections import defaultdict, OrderedDict

    with open(hypergraph_path) as f:
        hg_dict = json.load(f)
    episodes = hg_dict['episodes']

    # filter eps by day
    eps_filtered = []
    for eid, e in episodes.items():
        d = e.get('day')
        if isinstance(d, int) and d in days:
            eps_filtered.append((eid, e))
    eps_filtered.sort(key=lambda kv: kv[1].get('start_seconds', 0))
    if max_episodes > 0:
        eps_filtered = eps_filtered[:max_episodes]
    logger.info(f"filtered {len(eps_filtered)} episodes (days={days}, max_ep={max_episodes or 'ALL'})")

    encoder = VLM2VecEncoder(prefer_vlm2vec=True, remote_url=remote_url)
    if encoder._mode != "remote":
        raise RuntimeError("aligned mode requires --remote_url to a running encoder server")
    logger.info(f"encoder remote: backbone={encoder.backbone} dim={encoder.dim}")

    # frame_time_span: "DAYn-HH:MM:SS-HH:MM:SS"
    _FC_TS_PATTERN = _re.compile(r'DAY(\d+)-(\d+):(\d+):(\d+)-(\d+):(\d+):(\d+)')
    # window_time_span: "n-HH:MM:SS-HH:MM:SS" (没有 DAY 前缀)
    _WIN_TS_PATTERN = _re.compile(r'(\d+)-(\d+):(\d+):(\d+)-(\d+):(\d+):(\d+)')

    def _parse_fc_ts(ts: str):
        m = _FC_TS_PATTERN.match(ts or '')
        if not m: return None
        d = int(m.group(1))
        s = int(m.group(2))*3600 + int(m.group(3))*60 + int(m.group(4))
        e = int(m.group(5))*3600 + int(m.group(6))*60 + int(m.group(7))
        return d, s, e

    def _parse_win_ts(ts: str):
        m = _WIN_TS_PATTERN.match(ts or '')
        if not m: return None
        d = int(m.group(1))
        s = int(m.group(2))*3600 + int(m.group(3))*60 + int(m.group(4))
        e = int(m.group(5))*3600 + int(m.group(6))*60 + int(m.group(7))
        return d, s, e

    # ---- (NEW) cache reuse: 加载已有 npz, 同 window_time_span 直接复用 embedding ----
    cache_wts_to_emb: Dict[str, np.ndarray] = {}
    if reuse_from and os.path.exists(reuse_from):
        try:
            _embs_old, _meta_old, _bb_old, _dim_old = load_visual_index(reuse_from)
            if _dim_old != encoder.dim:
                logger.warning(
                    f"reuse_from dim={_dim_old} mismatches encoder dim={encoder.dim}, "
                    f"ignoring cache (backbone change)"
                )
            else:
                for i, m in enumerate(_meta_old):
                    wts = m.get('window_time_span', '')
                    if wts and wts not in cache_wts_to_emb:
                        cache_wts_to_emb[wts] = _embs_old[i].astype(np.float32)
                logger.info(
                    f"reuse_from cache loaded: {len(cache_wts_to_emb)} unique wts "
                    f"(from {reuse_from})"
                )
        except Exception as e:
            logger.warning(f"reuse_from load failed: {e}, ignoring")

    all_embs: List[np.ndarray] = []
    all_meta: List[dict] = []
    new_visual_clips: Dict[str, dict] = {}
    ep_to_clip_ids: Dict[str, List[str]] = defaultdict(list)
    t0 = time.time()
    n_win_total = 0
    n_win_cached = 0
    n_win_failed = 0

    for ep_i, (eid, e) in enumerate(eps_filtered):
        fc_list = e.get('frame_captions') or []
        if isinstance(fc_list, str):
            try: fc_list = json.loads(fc_list)
            except: fc_list = []
        if not fc_list:
            continue

        # 按 window_time_span 分组 (保序)
        windows: "OrderedDict[str, List[dict]]" = OrderedDict()
        for fc in fc_list:
            wts = fc.get('window_time_span', '')
            if not wts:
                continue
            windows.setdefault(wts, []).append(fc)
        if not windows:
            continue

        ep_tmp = os.path.join(tmp_root, eid[:8])

        for wts, fcs_in_win in windows.items():
            n_win_total += 1
            win_parsed = _parse_win_ts(wts)
            if win_parsed is None:
                n_win_failed += 1
                continue
            d, win_start, win_end = win_parsed

            # ---- (NEW) Cache hit: 同 window_time_span 已有 embedding, 直接复用 ----
            cached_emb = cache_wts_to_emb.get(wts)
            if cached_emb is not None:
                emb = cached_emb
                n_win_cached += 1
                # 仍要伪造 n_input_frames 给 meta, 但不抽帧不调远程
                fake_n_frames = len(fcs_in_win)
            else:
                # 找 clip 文件 (用 window 起始秒)
                clip = _find_clip_for_episode(video_root, user_id, d, win_start)
                if clip is None:
                    n_win_failed += 1
                    continue
                clip_path, clip_start = clip

                # 对该 window 内每个 fc 在 clip 中抽 1 帧 (fc 中心时刻)
                mid_secs = []
                for fc in fcs_in_win:
                    fc_parsed = _parse_fc_ts(fc.get('frame_time_span', ''))
                    if fc_parsed is None:
                        continue
                    _, fs, fe = fc_parsed
                    mid = (fs + fe) / 2.0
                    rel = mid - clip_start
                    if 0 <= rel <= 35:
                        mid_secs.append(rel)
                if not mid_secs:
                    n_win_failed += 1
                    continue

                # 抽帧 (每个 mid 时刻 1 帧)
                b64s = _extract_frames_b64_at_timestamps(
                    clip_path, mid_secs, ep_tmp,
                )
                if not b64s:
                    n_win_failed += 1
                    continue

                # 调远程 /encode_window
                try:
                    emb = encoder.encode_window(b64s, fps=1.0, nframes=len(b64s))
                except Exception as ex:
                    logger.warning(f"  encode_window failed @{wts}: {ex}")
                    n_win_failed += 1
                    continue
                fake_n_frames = len(b64s)

            clip_uuid = f"vc_{uuid.uuid4().hex[:12]}"
            all_embs.append(emb.astype(np.float32))
            # 完整 window caption: 6 个 5s 单帧逐帧 caption + 30s 总 description
            # (之前只存 window_description, 丢失了 6 帧逐帧细节)
            _cap_lines = []
            for _fc in fcs_in_win:
                _fts = _fc.get('frame_time_span', '')
                _cap = _fc.get('caption', '')
                if _cap:
                    _cap_lines.append(f"{_fts}: {_cap}")
            _wdesc = (fcs_in_win[0].get('window_description', '') if fcs_in_win else '')
            if _wdesc:
                _cap_lines.append(f"description: {_wdesc}")
            _full_caption = "\n".join(_cap_lines)
            all_meta.append({
                'id': clip_uuid,
                'episode_id': eid,
                'day': d,
                'start_sec_in_day': float(win_start),
                'end_sec_in_day': float(win_end),
                'window_time_span': wts,
                'frame_time_spans': [fc.get('frame_time_span', '') for fc in fcs_in_win],
                'window_description': (fcs_in_win[0].get('window_description', '') or '')[:500],
                'n_input_frames': fake_n_frames,
            })
            if write_to_hypergraph:
                new_visual_clips[clip_uuid] = {
                    'id': clip_uuid, 'day': d,
                    'start_seconds': float(win_start),
                    'end_seconds': float(win_end),
                    'frame_time_span': wts,  # 用 window_time_span 填进 frame_time_span 字段 (兼容现有 visual_clip schema)
                    'caption_text': _full_caption,  # 6 帧逐帧 + 30s description
                    'parent_episode_id': eid,
                    'visual_embedding_dim': int(encoder.dim),
                }
                ep_to_clip_ids[eid].append(clip_uuid)

        shutil.rmtree(ep_tmp, ignore_errors=True)

        if (ep_i + 1) % 20 == 0:
            logger.info(
                f"  progress {ep_i+1}/{len(eps_filtered)} eps, "
                f"{len(all_meta)} ok / {n_win_failed} fail / {n_win_total} tried, "
                f"elapsed {time.time()-t0:.0f}s"
            )

    if not all_embs:
        logger.error("No embeddings produced!")
        return

    arr = np.stack(all_embs)
    np.savez_compressed(
        output_path,
        embeddings=arr,
        meta=np.array([json.dumps(m) for m in all_meta], dtype=object),
        backbone=np.array([encoder.backbone]),
        dim=np.array([encoder.dim]),
    )
    logger.info(f"npz saved: {len(all_meta)} clips ({arr.shape}) -> {output_path}")

    if write_to_hypergraph and hypergraph_out_path:
        new_window_hyperedges = {}
        for eid, cids in ep_to_clip_ids.items():
            wh_id = f"wh_{uuid.uuid4().hex[:12]}"
            new_window_hyperedges[wh_id] = {
                'id': wh_id, 'episode_id': eid,
                'relation': {cid: f"window_{i}" for i, cid in enumerate(cids)},
                'weights': None,
            }
            if eid in episodes:
                episodes[eid]['window_hyperedge_id'] = wh_id
        hg_dict.setdefault('visual_clips', {}).update(new_visual_clips)
        hg_dict.setdefault('episode_window_hyperedges', {}).update(new_window_hyperedges)
        with open(hypergraph_out_path, 'w') as f:
            json.dump(hg_dict, f, ensure_ascii=False, indent=2)
        logger.info(
            f"hypergraph updated: +{len(new_visual_clips)} visual_clips, "
            f"+{len(new_window_hyperedges)} window_hyperedges -> {hypergraph_out_path}"
        )

    logger.info(f"DONE in {time.time()-t0:.0f}s. windows_total={n_win_total} ok={len(all_meta)} fail={n_win_failed}")


def load_visual_index(path: str) -> Tuple[np.ndarray, List[dict], str, int]:
    """读取 visual_index.npz -> (embeddings, meta_list, backbone, dim)."""
    data = np.load(path, allow_pickle=True)
    embeddings = data['embeddings']
    meta = [json.loads(s) for s in data['meta']]
    backbone = str(data['backbone'][0]) if 'backbone' in data else 'unknown'
    dim = int(data['dim'][0]) if 'dim' in data else embeddings.shape[1]
    return embeddings, meta, backbone, dim


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hypergraph', required=True)
    ap.add_argument('--video_root', default='${DATA_ROOT}/EgoLife/egolife')
    ap.add_argument('--user_id', default='A1_JAKE')
    ap.add_argument('--output', required=True,
        help='visual_index.npz 路径 (始终生成)')
    ap.add_argument('--frame_interval_sec', type=int, default=5)
    ap.add_argument('--dedup_cos_thresh', type=float, default=0.95)
    ap.add_argument('--max_days', type=int, default=0,
        help='>0 时只处理前 N 天 (调试用)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--write_to_hypergraph', action='store_true',
        help='把 VisualClipNode + EpisodeWindowHyperedge 写回 hypergraph')
    ap.add_argument('--hypergraph_out', type=str, default=None,
        help='输出 hypergraph 路径 (默认覆盖原 hypergraph 但不安全, 建议指定)')
    ap.add_argument('--remote_url', type=str, default=None,
        help='远程 visual_encoder_server URL (e.g. http://10.0.0.3:9090). '
             '设置后走远程 HTTP, 本机无需 GPU. 不设则尝试本地加载 encoder.')
    ap.add_argument('--clip_level', action='store_true',
        help='clip-level window 采样 (跟 mmlifelong_processing 整段 clip 一致): '
             '每个 clip 文件 sample_frames_by_interval → 6 帧/window → '
             '调 /encode_window → 1 embedding/window. 必须配 --remote_url.')
    ap.add_argument('--aligned', action='store_true',
        help='[推荐] 严格对齐到 hypergraph.episode.frame_captions: '
             '每个 frame_caption (5s) → 抽 frames_per_caption 帧 → 调 /encode_window → '
             '1 embedding 对应该 frame_caption. 必须配 --remote_url.')
    ap.add_argument('--days', type=str, default='1,2',
        help='clip-level/aligned 模式用: 要处理的天数 (逗号分隔)')
    ap.add_argument('--window_frames', type=int, default=6,
        help='clip-level 模式 window 内帧数 / aligned 模式每 fc 抽多少帧')
    ap.add_argument('--max_episodes', type=int, default=0,
        help='aligned 模式: >0 时只跑前 N 个 episode (debug)')
    ap.add_argument('--reuse_from', type=str, default=None,
        help='aligned 模式: 已有 npz 路径; 同 window_time_span 直接复用 embedding 不重编')
    args = ap.parse_args()

    if args.aligned:
        if not args.remote_url:
            raise SystemExit("--aligned 必须配 --remote_url")
        days = [int(d.strip()) for d in args.days.split(',') if d.strip()]
        build_visual_index_aligned_to_frame_captions(
            hypergraph_path=args.hypergraph,
            video_root=args.video_root,
            user_id=args.user_id,
            output_path=args.output,
            days=days,
            remote_url=args.remote_url,
            frames_per_caption=args.window_frames,
            write_to_hypergraph=args.write_to_hypergraph,
            hypergraph_out_path=args.hypergraph_out or args.hypergraph,
            max_episodes=args.max_episodes,
            reuse_from=args.reuse_from,
        )
        return

    if args.clip_level:
        if not args.remote_url:
            raise SystemExit("--clip_level 必须配 --remote_url")
        days = [int(d.strip()) for d in args.days.split(',') if d.strip()]
        build_visual_index_clip_level(
            hypergraph_path=args.hypergraph,
            video_root=args.video_root,
            user_id=args.user_id,
            output_path=args.output,
            days=days,
            remote_url=args.remote_url,
            interval_seconds=float(args.frame_interval_sec),
            window_frames=args.window_frames,
            write_to_hypergraph=args.write_to_hypergraph,
            hypergraph_out_path=args.hypergraph_out or args.hypergraph,
        )
        return

    build_visual_index(
        hypergraph_path=args.hypergraph,
        video_root=args.video_root,
        user_id=args.user_id,
        output_path=args.output,
        frame_interval_sec=args.frame_interval_sec,
        dedup_cos_thresh=args.dedup_cos_thresh,
        max_days=args.max_days,
        device=args.device,
        write_to_hypergraph=args.write_to_hypergraph,
        hypergraph_out_path=args.hypergraph_out or args.hypergraph,
        remote_encoder_url=args.remote_url,
    )


if __name__ == '__main__':
    main()
