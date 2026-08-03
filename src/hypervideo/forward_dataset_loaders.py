"""三个 forward / proactive 数据集的 loader.

把每个数据集的原始格式都转成统一结构的 list[dict], 字段:
    {
        "id": str,                # 唯一 id
        "task": str,              # CRR / SSR / REC / Proactive Output / estp
        "video_path": str,        # 绝对视频路径
        "video": str,             # 兼容字段, 原始路径 (相对或绝对)
        "question": str,          # 主问题文本
        # 任务相关字段
        "options": list[str] | None,
        "tutorial": str | None,
        "all_steps": list[str] | None,
        "activity": str | None,
        "ground_truth_output": str | None,
        # 评估时刻
        "test_info": list[dict],  # [{"realtime": float, ...}, ...]
        # 原始数据保留 (调试用)
        "_raw": dict,
    }

build_forward_questions() 在 forward_hyper_processing.py 里基于这个统一字段结构
转出 [{qid, question}, viewpoint] 给 fact / caption prompt 用。
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import subprocess
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ======================================================================
# 通用 helper: time 字段解析 + 视频切片
# ======================================================================

_TIME_RE = re.compile(r"\[?\s*(\d+:\d+:\d+(?:\.\d+)?)\s*[-–~]\s*(\d+:\d+:\d+(?:\.\d+)?)\s*\]?")


def parse_time_range(s: str) -> Tuple[float, float]:
    """解析 '[0:00:00 - 0:01:00]' / '[0:00:00-0:01:00]' / '[H:MM:SS-H:MM:SS]'.

    Returns (start_sec, end_sec). 容错: 没匹配上时返回 (0.0, 0.0).
    """
    if not s:
        return 0.0, 0.0
    m = _TIME_RE.search(s)
    if not m:
        return 0.0, 0.0
    return _hms_to_sec(m.group(1)), _hms_to_sec(m.group(2))


def cut_video_segment(
    src_video: str,
    start_sec: float,
    end_sec: float,
    out_path: str,
    overwrite: bool = False,
) -> str:
    """把 src_video[start_sec, end_sec] 切到 out_path.

    优先用 moviepy (OVO-Bench 官方 chunk_videos.py 同款), 不依赖系统 ffmpeg.
    存在已切好的 out_path 直接复用 (overwrite=False).
    """
    if os.path.isfile(out_path) and not overwrite:
        return out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    duration = max(0.0, float(end_sec) - float(start_sec))
    if duration <= 0:
        raise ValueError(f"无效切片区间: [{start_sec}, {end_sec}]")

    from moviepy.editor import VideoFileClip
    video = VideoFileClip(src_video)
    try:
        actual_end = min(end_sec, video.duration)
        if actual_end <= start_sec:
            video.close()
            raise ValueError(
                f"切片越界: src duration={video.duration:.1f}s, range=[{start_sec},{end_sec}]"
            )
        clip = video.subclip(start_sec, actual_end)
        # 默认参数即可 (libx264 + aac), moviepy 会调用 imageio_ffmpeg
        clip.write_videofile(
            out_path,
            codec="libx264",
            audio_codec="aac",
            verbose=False,
            logger=None,
            preset="veryfast",
        )
    finally:
        video.close()
    return out_path


def map_streamingbench_video(json_video_path: str, disk_root: str) -> Optional[str]:
    """把 JSON 里的 './videos/sample_17_proactive.mp4' 映射到 disk 上的
    'StreamingBench-/Proactive_Output/sample_17/video.mp4' 这种结构.

    json_video_path 形如 './videos/sample_<N>_<Suffix>.mp4'
    disk_root 形如 '${DATA_ROOT}/StreamingBench-/Proactive_Output'
    返回 disk 视频绝对路径; 不存在时返回 None.
    """
    base = os.path.basename(json_video_path)
    m = re.match(r"sample_(\d+)_.*\.mp4", base)
    if not m:
        return None
    candidate = os.path.join(disk_root, f"sample_{m.group(1)}", "video.mp4")
    return candidate if os.path.isfile(candidate) else None


def _hms_to_sec(s: str) -> float:
    """'HH:MM:SS' -> sec; tolerates '0:00:00' and 'M:SS' etc."""
    if not s:
        return 0.0
    parts = s.strip().replace("[", "").replace("]", "").split(":")
    parts = [p.strip() for p in parts]
    try:
        if len(parts) == 3:
            h, m, sec = parts
            return int(h) * 3600 + int(m) * 60 + float(sec)
        if len(parts) == 2:
            m, sec = parts
            return int(m) * 60 + float(sec)
        return float(parts[0])
    except Exception:
        return 0.0


# ======================================================================
# 1. OVO Forward Loader (CRR/SSR/REC)
# ======================================================================

def load_ovo_forward(
    data_path: str = "${DATA_ROOT}/ovo-bench/data/ovo_bench_new.json",
    video_dir: str = "${DATA_ROOT}/OVO-Bench/chunked_videos",
    task_filter: Optional[List[str]] = None,
) -> List[dict]:
    """OVO Forward 子集. task_filter 默认 ["CRR","SSR","REC"].

    OVO 官方协议:
      - backward: chunked_videos/{id}.mp4 (单视频)
      - forward:  chunked_videos/{id}_{i}.mp4  每个 test_info[i] 一个 chunk,
                  视频内容截止到 test_info[i].realtime

    建图策略: 用最后一个 chunk ({id}_{N-1}.mp4) 建图, 它覆盖所有 test_info
    时刻的内容. 推理时每个 test_info[i] 时刻只看截止 realtime[i] 的 hypergraph
    状态 (不需要再切视频).

    备用 src 视频路径: src_videos/{rel_video} (如果 chunked 缺失).
    """
    if task_filter is None:
        task_filter = ["CRR", "SSR", "REC"]
    with open(data_path, "r", encoding="utf-8") as f:
        all_data = json.load(f)
    out = []
    src_dir = os.path.join(os.path.dirname(video_dir.rstrip("/")), "src_videos")
    for d in all_data:
        if d.get("task") not in task_filter:
            continue
        vid = d["id"]
        rel_video = d.get("video", "")
        test_info = d.get("test_info", []) or []

        # 找最后一个 chunk (覆盖所有 test_info 时刻)
        # 按 realtime 升序排序, 取最大 i
        ti_sorted = sorted(enumerate(test_info), key=lambda x: x[1].get("realtime", 0))
        last_chunk_idx = ti_sorted[-1][0] if ti_sorted else 0
        chunk_path = os.path.join(video_dir, f"{vid}_{last_chunk_idx}.mp4")
        all_chunk_paths = [
            os.path.join(video_dir, f"{vid}_{i}.mp4")
            for i in range(len(test_info))
        ]
        # 兜底 src
        if not os.path.exists(chunk_path):
            src_p = os.path.join(src_dir, rel_video)
            chunk_path = src_p if os.path.exists(src_p) else chunk_path

        item = {
            "id": str(vid),
            "task": d["task"],
            "video_path": chunk_path,                 # 建图用 (最长 chunk)
            "all_chunk_paths": all_chunk_paths,       # per-test_info 视频列表 (推理可选)
            "video": rel_video,                       # src 相对路径
            "question": d.get("question", ""),
            "options": d.get("options"),
            "tutorial": d.get("tutorial"),
            "all_steps": d.get("all_steps"),
            "start_time": d.get("start_time"),
            "end_time": d.get("end_time"),
            "activity": d.get("activity"),
            "ground_truth_output": None,
            "test_info": test_info,
            "_raw": d,
        }
        out.append(item)
    logger.info(f"OVO Forward loaded: {len(out)} 条 (filter={task_filter})")
    return out


# ======================================================================
# 2. StreamingBench Proactive Output Loader
# ======================================================================

def load_streamingbench_proactive(
    proactive_dir: str = "${DATA_ROOT}/StreamingBench/Proactive_Output",
    test_grid_seconds: float = 5.0,
) -> List[dict]:
    """StreamingBench Proactive Output 加载器.

    每个 sample_N/ 含 video.mp4 + questions.json. questions.json 里每个 entry
    是 {"time": "[H:MM:SS - H:MM:SS]", "questions": [...]}.

    我们的 test_info 由我们自己生成: 从 question.time_stamp (ask_time) 开始,
    每 test_grid_seconds 秒推一次, 直到 video 末尾或 GT 时间 + 60s 之后.
    """
    out = []
    for sample_dir in sorted(os.listdir(proactive_dir)):
        sd = os.path.join(proactive_dir, sample_dir)
        if not os.path.isdir(sd):
            continue
        qjson = os.path.join(sd, "questions.json")
        vpath = os.path.join(sd, "video.mp4")
        if not os.path.exists(qjson) or not os.path.exists(vpath):
            continue
        try:
            data = json.load(open(qjson, "r", encoding="utf-8"))
        except Exception as e:
            logger.warning(f"  跳过 {sample_dir}: questions.json 加载失败 {e}")
            continue

        for blk in data:
            for q in blk.get("questions", []):
                ask_t = _hms_to_sec(q.get("time_stamp", "0:00:00"))
                gt_t = _hms_to_sec(q.get("ground_truth_time_stamp", "0:00:00"))
                # 2026-07-17 对齐官方(StreamingBenchProactive.py): 轮询上界=gt+4s(官方评测循环
                # 停止条件), 步进=1s, 且 GT 时刻绝不写入 test_info(旧版曾带
                # ground_truth_time_sec 隐患字段, 已删)。
                test_info = []
                t = ask_t
                upper = gt_t + 4.0
                while t <= upper:
                    test_info.append({"realtime": float(t)})
                    t += 1.0
                qid = q.get("question_id", f"{sample_dir}_{len(out)}")
                item = {
                    "id": qid,
                    "task": q.get("task_type", "Proactive Output"),  # "Proactive Output" 或 "Active Output"
                    "video_path": vpath,
                    "video": os.path.relpath(vpath, proactive_dir),
                    "question": q.get("question", ""),
                    "options": None,
                    "tutorial": None,
                    "all_steps": None,
                    "activity": None,
                    "ground_truth_output": q.get("ground_truth_output", ""),
                    "ground_truth_time_sec": gt_t,
                    "ask_time_sec": ask_t,
                    "test_info": test_info,
                    "_raw": q,
                }
                out.append(item)
    logger.info(f"StreamingBench Proactive loaded: {len(out)} questions across {len(set(it['video_path'] for it in out))} videos")
    return out


def load_streamingbench_proactive_csv(
    csv_path: str = "${DATA_ROOT}/StreamingBench/StreamingBench/Proactive_Output.csv",
    video_dir: str = "${DATA_ROOT}/StreamingBench",
    test_grid_seconds: float = 5.0,
) -> List[dict]:
    """另一种 StreamingBench Proactive 入口: 整体 CSV.
    question_id 形如 'Proactive Output_sample_1_1', 视频路径需推断:
    多数情况是 {video_dir}/{N}_{M}_360p.mp4 (从 sample_id 推 N=video_categories index).
    这里只能保留 question_id, 视频路径由 caller 注入或留空跑不通.
    """
    out = []
    if not os.path.isfile(csv_path):
        return out
    with open(csv_path, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            ask_t = _hms_to_sec(row.get("time_stamp", "0:00:00"))
            gt_t = _hms_to_sec(row.get("ground_truth_time_stamp", "0:00:00"))
            # 2026-07-17 对齐官方: 上界=gt+4s, 步进1s, test_info 不带 GT 时刻(评分用 item 级字段)
            test_info = []
            t = ask_t
            upper = gt_t + 4.0
            while t <= upper:
                test_info.append({"realtime": float(t)})
                t += 1.0
            item = {
                "id": row["question_id"],
                "task": row.get("task_type", "Proactive Output"),
                "video_path": "",  # 需 caller 注入
                "video": "",
                "question": row.get("question", ""),
                "options": None,
                "ground_truth_output": row.get("ground_truth_output", ""),
                "ground_truth_time_sec": gt_t,
                "ask_time_sec": ask_t,
                "test_info": test_info,
                "_raw": dict(row),
            }
            out.append(item)
    logger.info(f"StreamingBench CSV loaded: {len(out)} 条")
    return out


# ======================================================================
# 3. ESTP-Bench Loader
# ======================================================================

def load_estp_bench(
    data_path: str = "${DATA_ROOT}/ESTP-IT/ESTP-Bench/estp_dataset/estp_bench_sq.json",
    video_dir: str = "${DATA_ROOT}/ESTP-IT/ESTP-Bench/full_scale_2fps_max384",
) -> List[dict]:
    """ESTP-Bench 加载器 (clip-level 聚合, 仿 eyewo_processing_batch.py 风格).

    原始结构: {top_uuid: {video_uuid: [QA list]}}.
    disk 视频按 top_uuid 命名: full_scale_2fps_max384/{top_uuid}.mp4

    聚合策略 (与 eyewo_processing_batch 一致):
      - 同 (top_uuid, video_uuid, clip_start, clip_end) 下所有 QA 合并为一个 sample
      - clip_name = f"{video_uuid}_{idx}" (idx 在 video_uuid 内递增)
      - user_query_list = 该 clip 下所有 question 文本
      - task_type = 该 clip 下所有 Task Type 的去重列表
      - test_info = 所有 QA 的 assistant entry 合并按时间排序

    1012 个 QA 用 clip_start_time/clip_end_time; 200 个用 start_time/end_time.
    """
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # 第一步: 按 (top_uuid, video_uuid, clip_start, clip_end) 聚合
    # 用 (clip_start, clip_end) 作为 clip 唯一性标识 (一个 video 多个 clip 时有用)
    grouped: Dict[Tuple[str, str, float, float], List[dict]] = {}
    for top_uuid, vid_dict in raw.items():
        for video_uuid, qa_list in vid_dict.items():
            for qa in qa_list:
                clip_start = qa.get("clip_start_time", qa.get("start_time"))
                clip_end = qa.get("clip_end_time", qa.get("end_time"))
                if clip_start is None or clip_end is None:
                    continue
                key = (top_uuid, video_uuid, float(clip_start), float(clip_end))
                grouped.setdefault(key, []).append(qa)

    # 第二步: 按 video_uuid 内的 clip 顺序生成 idx
    video_uuid_clip_idx: Dict[str, int] = {}
    out = []
    for (top_uuid, video_uuid, clip_start, clip_end), qa_list in grouped.items():
        idx = video_uuid_clip_idx.get(video_uuid, 0)
        video_uuid_clip_idx[video_uuid] = idx + 1

        clip_name = f"{video_uuid}_{idx}"
        sample_id = f"{top_uuid[:8]}_{clip_name}"

        # 合并 questions / task_types, 但保留每个 QA 自己的 conversation (turn ↔ question 对应)
        user_query_list = []
        task_type_set = set()
        merged_test_info = []
        qa_blocks = []  # [{qa_id, question, task_type, turns: [{realtime, end_time, gt}]}]
        for qa in qa_list:
            qa_question = qa.get("question", "")
            user_query_list.append(qa_question)
            tt = qa.get("Task Type")
            if tt:
                task_type_set.add(tt)
            qa_turns = []
            for entry in qa.get("conversation", []):
                if entry.get("role") != "assistant":
                    continue
                turn = {
                    "realtime": float(entry.get("start_time", 0)),
                    "end_time": float(entry.get("end_time", 0)),
                    "ground_truth_content": entry.get("content", ""),
                    "qid": qa.get("qa_id"),
                    "qa_question": qa_question,        # 这个 turn 对应的具体 question
                    "qa_task_type": tt,
                }
                merged_test_info.append(turn)
                qa_turns.append(turn)
            qa_blocks.append({
                "qa_id": qa.get("qa_id"),
                "question": qa_question,
                "task_type": tt,
                "turns": sorted(qa_turns, key=lambda x: x["realtime"]),
            })
        merged_test_info.sort(key=lambda x: x["realtime"])

        ti_max = max([ti["realtime"] for ti in merged_test_info], default=0)
        cut_end_sec = float(max(clip_end, ti_max)) + 5.0

        # question 字段 = user_query_list 拼成文本 (供 caption/fact 注入)
        question_text = "\n".join(
            f"[Q{i+1}] {q}" for i, q in enumerate(user_query_list)
        )

        item = {
            "id": sample_id,
            "task": "estp",
            "video_path": os.path.join(video_dir, f"{top_uuid}.mp4"),
            "video": f"{top_uuid}.mp4",
            "top_uuid": top_uuid,
            "video_uuid": video_uuid,
            "clip_idx": idx,
            "clip_name": clip_name,
            "question": question_text,
            "user_query_list": user_query_list,
            "task_type_list": sorted(task_type_set),
            "qa_blocks": qa_blocks,        # 每个 QA 独立保留 turn ↔ question 对应
            "options": None,
            "tutorial": None,
            "all_steps": None,
            "activity": None,
            "ground_truth_output": None,
            "clip_start_time": clip_start,
            "clip_end_time": clip_end,
            "cut_end_sec": cut_end_sec,
            "test_info": merged_test_info,
            "_raw": qa_list,
        }
        out.append(item)
    logger.info(
        f"ESTP-Bench loaded: {len(out)} clip-level samples, "
        f"{sum(len(it['user_query_list']) for it in out)} total questions"
    )
    return out


# ======================================================================
# 4. EgoSchema Subset Loader
# ======================================================================

def load_egoschema(
    questions_path: str = "${DATA_ROOT}/EgoSchema/questions.json",
    answers_path: str = "${DATA_ROOT}/EgoSchema/subset_answers.json",
    video_dir: str = "${DATA_ROOT}/GST_EGOSCHEMA/videos",
    only_subset: bool = True,
) -> List[dict]:
    """EgoSchema 加载器.

    数据源:
      - questions.json: 5031 条 {q_uid, question, option 0..4, google_drive_id}
      - subset_answers.json: 500 条 {q_uid: correct_option_int}

    only_subset=True: 只取 subset (500); False: 全量 5031.

    每条 sample 一个完整 3min 视频, 单 question 多选一. 第一人称.

    test_info 设计: EgoSchema 是 offline MCQ, 不需要多时刻测试. 我们设单一
    test_info[0] = {"realtime": video 末尾} 让推理脚本统一调度.
    """
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    if isinstance(questions, list):
        q_by_uid = {q["q_uid"]: q for q in questions}
    else:
        q_by_uid = questions

    with open(answers_path, "r", encoding="utf-8") as f:
        answers = json.load(f)

    target_uids = set(answers.keys()) if only_subset else set(q_by_uid.keys())

    out = []
    for q_uid in sorted(target_uids):
        if q_uid not in q_by_uid:
            continue
        q = q_by_uid[q_uid]
        video_path = os.path.join(video_dir, f"{q_uid}.mp4")
        gt_letter_idx = answers.get(q_uid)  # 0-4
        opts = []
        for i in range(5):
            v = q.get(f"option {i}", "")
            if v:
                opts.append(v)
        # 视频固定 3min = 180s, test_info 单点 (推理时取 hypergraph 完整状态)
        item = {
            "id": q_uid,
            "task": "egoschema",
            "video_path": video_path,
            "video": f"{q_uid}.mp4",
            "question": q.get("question", ""),
            "options": opts,
            "gt_option_idx": gt_letter_idx,
            "gt_option_letter": chr(ord("A") + gt_letter_idx) if gt_letter_idx is not None else None,
            "gt_option_text": opts[gt_letter_idx] if gt_letter_idx is not None and gt_letter_idx < len(opts) else None,
            "test_info": [{"realtime": 180.0}],
            "_raw": q,
        }
        out.append(item)
    logger.info(f"EgoSchema loaded: {len(out)} 条 (only_subset={only_subset})")
    return out


# ======================================================================
# 5. ProAssist Loader (dialog-klg, ego4d, 第一人称, 任务步骤指导对话)
# ======================================================================

def load_proassist(
    data_path: str = "${DATA_ROOT}/ProAssist/processed_data/ego4d/prepared/dialog-klg_test_L0_I1.jsonl",
    video_root: str = "${DATA_ROOT}/ESTP-IT/ESTP-Bench/full_scale_2fps_max384",
    fps_default: int = 2,
    skip_missing_videos: bool = True,
) -> List[dict]:
    """ProAssist (Ego4D) 加载器.

    每行 jsonl 是一个 sample:
      {dataset, video_uid, clip_idx, frames_file, conversation: [...], fps, ...}

    conversation 中 role ∈ {system, frames, user, assistant}.
      - system: 含 "Task knowledge: <goal>\n1. step\n2. ..." (knowledge 注入)
      - user:   提问 / 用户主动说话
      - assistant: 模型应输出的内容 (GT)
      - frames: 占位, content 为 ""

    每个 turn 都带 'time' 字段(秒)? 实测没有显式 time 而是隐式 frame index.
    采用 fps + turn 在 conversation 中的 frame 索引推算时刻:
      conversation 是 (frames, role-msg) 交替排列, frames 块表示这段时间过去了 K 帧,
      累计 K_total 后得到时刻 t = K_total / fps.

    我们提取所有 assistant turn 作为 test_info[i] (实时输出时刻),
    GT = assistant content. user turn 作为 question_block 注入 (帮助 caption/fact 关注).

    第一人称 (ego4d) -> viewpoint=first_person.

    task_goal 和 knowledge 从首个 system "Task knowledge: ..." 中解析.
    """
    out = []
    if not os.path.isfile(data_path):
        logger.warning(f"ProAssist data file not found: {data_path}")
        return out

    def _extract_task_kg(conv: List[dict]) -> Tuple[str, str, str]:
        """从 conversation 抽 (title, task_goal, steps_text). 仿
        proassist_video_processing_parallel.streaming_processing 风格.
        """
        title = ""
        task_goal = ""
        steps = ""
        for t in conv:
            if t.get("role") == "user" and not title:
                title = str(t.get("content", "") or "")
        for t in conv:
            if t.get("role") != "system":
                continue
            c = str(t.get("content", "") or "")
            if "Task knowledge" in c:
                _, _, rest = c.partition("Task knowledge:")
                rest = rest.strip()
                lines = rest.split("\n", 1)
                task_goal = lines[0].strip()
                steps = lines[1].strip() if len(lines) > 1 else ""
                break
        return title, task_goal, steps

    # 第一步: 收集所有 line, 按 video_uid 分组. 每个 line 计算
    # completeness_score = (有 user 提的 title) + (有 Task knowledge)
    by_uid: Dict[str, List[dict]] = {}
    with open(data_path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except Exception:
                continue
            video_uid = s.get("video_uid")
            if not video_uid:
                continue
            conv = s.get("conversation", []) or []
            title, task_goal, steps_text = _extract_task_kg(conv)
            score = (1 if title else 0) + (1 if task_goal else 0)
            by_uid.setdefault(video_uid, []).append({
                "raw": s,
                "line_idx": line_idx,
                "title": title,
                "task_goal": task_goal,
                "steps_text": steps_text,
                "score": score,
            })

    # 第二步: 同 video_uid 选 completeness 最高的 line (仿
    # proassist_video_processing_parallel.load_dataset_indices)
    for video_uid, candidates in by_uid.items():
        candidates.sort(key=lambda x: -x["score"])
        best = candidates[0]
        s = best["raw"]
        title = best["title"]
        task_goal = best["task_goal"]
        steps_text = best["steps_text"]

        clip_idx = s.get("clip_idx", 0)
        fps = float(s.get("fps") or fps_default)
        video_path = os.path.join(video_root, f"{video_uid}.mp4")
        conv = s.get("conversation", []) or []

        # 直接用 turn.time 字段 (jsonl 已经记录绝对秒)
        user_msgs = []
        test_info = []
        for t in conv:
            role = t.get("role")
            content = str(t.get("content", "") or "")
            if role == "user":
                user_msgs.append({
                    "t": float(t.get("time", 0) or 0),
                    "content": content,
                })
            elif role == "assistant":
                test_info.append({
                    "realtime": float(t.get("time", 0) or 0),
                    "ground_truth_content": content,
                })

        # question 字段: title + task_knowledge (与原 streaming_processing 一致)
        # 这里组装供 fact/caption 注入
        question_parts = []
        if title:
            question_parts.append(f"User goal/title: {title}")
        if task_goal:
            question_parts.append(f"Task: {task_goal}")
        if steps_text:
            question_parts.append(f"Steps:\n{steps_text}")
        question_text = "\n".join(question_parts) or "Provide proactive task guidance."

        # 一个 video_uid 一张超图: id 不带 line_idx 后缀
        sample_id = video_uid
        if skip_missing_videos and not os.path.isfile(video_path):
            logger.debug(f"  ProAssist 跳过 (视频缺失): {video_path}")
            continue
        # 早停: 最后一个 assistant turn + 5s 缓冲 (无 turn 则用 user_msg 时刻)
        ti_max = max([ti["realtime"] for ti in test_info], default=0.0)
        um_max = max([u["t"] for u in user_msgs], default=0.0)
        cut_end_sec = max(ti_max, um_max) + 5.0
        item = {
            "id": sample_id,
            "task": "proassist",
            "video_path": video_path,
            "video": f"{video_uid}.mp4",
            "question": question_text,
            "options": None,
            "title": title,
            "task_goal": task_goal,
            "task_knowledge": steps_text,
            "user_messages": user_msgs,
            "test_info": test_info,
            "fps": fps,
            "viewpoint": "first_person",
            "cut_end_sec": cut_end_sec,
            "_raw": s,
        }
        out.append(item)
    logger.info(
        f"ProAssist loaded: {len(out)} unique videos (deduped by video_uid, "
        f"{sum(len(x['test_info']) for x in out)} total assistant turns)"
    )
    return out


# ======================================================================
# 6. StreamingBench Sequential QA Loader (第三人称 MCQ)
# ======================================================================

def _streamingbench_video_for(qid: str, sub_dir: str) -> str:
    """qid 形如 'Sequential_Question_Answering_sample_3_2', 取出 sample_N → sub_dir/sample_N/video.mp4."""
    import re
    m = re.search(r"sample_(\d+)", qid)
    if not m:
        return ""
    return os.path.join(sub_dir, f"sample_{m.group(1)}", "video.mp4")


def load_streamingbench_sequential(
    csv_path: str = "${DATA_ROOT}/StreamingBench/StreamingBench/Sequential_Question_Answering.csv",
    video_root: str = "${DATA_ROOT}/StreamingBench/Sequential_Question_Answering",
) -> List[dict]:
    """StreamingBench Sequential_QA 加载器 (4 选 1, 第三人称, 同一 sample 视频内多轮提问)."""
    out = []
    if not os.path.isfile(csv_path):
        logger.warning(f"Sequential QA CSV not found: {csv_path}")
        return out

    # 同一 sample 内 question 共享视频, 我们按 sample 聚合, 每个 sample 一个 dataset entry
    # 但 hyper_processing 现框架是 1 sample = 1 video = 1 hypergraph, 多 question 注入 question_block
    grouped: Dict[str, List[dict]] = {}
    import re
    with open(csv_path, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            qid = row["question_id"]
            m = re.search(r"sample_(\d+)", qid)
            sample_key = f"sample_{m.group(1)}" if m else qid
            grouped.setdefault(sample_key, []).append(row)

    for sample_key, rows in grouped.items():
        vpath = os.path.join(video_root, sample_key, "video.mp4")
        if not os.path.isfile(vpath):
            logger.warning(f"  视频缺失 {vpath}")
            continue
        # multi-question per sample
        # parse options safely (csv 字段是 python list literal)
        questions_list = []
        for row in rows:
            opts_str = row.get("options", "") or ""
            try:
                opts = eval(opts_str) if opts_str.startswith("[") else []
            except Exception:
                opts = []
            questions_list.append({
                "qid": row["question_id"],
                "question": row.get("question", ""),
                "options": opts,
                "answer": row.get("answer", ""),  # A/B/C/D
                "time_stamp": row.get("time_stamp", ""),
                "temporal_clue_type": row.get("temporal_clue_type", ""),
            })
        # main question 字段 = 所有问题 + 选项拼接 (注入到 caption/fact)
        merged_q = []
        for i, q in enumerate(questions_list):
            opts_str = " | ".join(f"({chr(65+j)}) {o}" for j, o in enumerate(q["options"]))
            merged_q.append(f"[Q{i+1} @ {q['time_stamp']}] {q['question']} Options: {opts_str}")
        question_text = "\n".join(merged_q)
        item = {
            "id": sample_key,
            "task": "streamingbench_sequential",
            "video_path": vpath,
            "video": f"{sample_key}/video.mp4",
            "question": question_text,
            "options": None,  # MCQ 多问, 详见 questions_list
            "questions_list": questions_list,
            "test_info": [{"realtime": 1e9}],  # offline; 推理时按 question 自己的 time_stamp 截取
            "viewpoint": "third_person",
            "_raw": rows,
        }
        out.append(item)
    logger.info(f"StreamingBench Sequential loaded: {len(out)} samples ({sum(len(x['questions_list']) for x in out)} questions)")
    return out


# ======================================================================
# 7. StreamingBench Contextual_Understanding (Misleading + Anomaly)
# ======================================================================

def load_streamingbench_contextual(
    csv_path: str = "${DATA_ROOT}/StreamingBench/StreamingBench/Contextual_Understanding.csv",
    misleading_root: str = "${DATA_ROOT}/StreamingBench/Misleading_Context_Understanding",
    anomaly_root: str = "${DATA_ROOT}/StreamingBench/Anomaly_Context_Understanding",
) -> List[dict]:
    """StreamingBench Contextual_Understanding 加载器 (Misleading + Anomaly).

    一行=一个问题. 视频按 task_type 路由到 misleading_root 或 anomaly_root.
    多个问题可能共享同一 sample 视频. 同 Sequential 一样按 (task_type, sample) 聚合.
    """
    out = []
    if not os.path.isfile(csv_path):
        logger.warning(f"Contextual CSV not found: {csv_path}")
        return out
    import re
    grouped: Dict[Tuple[str, str], List[dict]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            qid = row.get("question_id", "")
            tt = row.get("task_type", "")
            m = re.search(r"sample_(\d+)", qid)
            sample_key = f"sample_{m.group(1)}" if m else qid
            grouped.setdefault((tt, sample_key), []).append(row)

    for (task_type, sample_key), rows in grouped.items():
        if "Misleading" in task_type:
            root = misleading_root
            sub = "misleading"
        elif "Anomaly" in task_type:
            root = anomaly_root
            sub = "anomaly"
        else:
            logger.warning(f"  未知 task_type {task_type}, skip")
            continue
        vpath = os.path.join(root, sample_key, "video.mp4")
        if not os.path.isfile(vpath):
            logger.warning(f"  视频缺失 {vpath}")
            continue
        questions_list = []
        for row in rows:
            opts_str = row.get("options", "") or ""
            try:
                opts = eval(opts_str) if opts_str.startswith("[") else []
            except Exception:
                opts = []
            questions_list.append({
                "qid": row["question_id"],
                "question": row.get("question", ""),
                "options": opts,
                "answer": row.get("answer", ""),
                "time_stamp": row.get("time_stamp", ""),
                "task_type": task_type,
            })
        merged_q = []
        for i, q in enumerate(questions_list):
            opts_str = " | ".join(q["options"])  # contextual 选项已自带 A/B/C/D 前缀
            merged_q.append(f"[Q{i+1} @ {q['time_stamp']}] {q['question']} Options: {opts_str}")
        question_text = "\n".join(merged_q)
        item = {
            "id": f"{sub}_{sample_key}",
            "task": "streamingbench_contextual",
            "task_type_detail": task_type,  # Misleading Context Recognition / Anomaly Context Understanding
            "video_path": vpath,
            "video": f"{sub}/{sample_key}/video.mp4",
            "question": question_text,
            "options": None,
            "questions_list": questions_list,
            "test_info": [{"realtime": 1e9}],
            "viewpoint": "third_person",
            "_raw": rows,
        }
        out.append(item)
    logger.info(f"StreamingBench Contextual loaded: {len(out)} samples ({sum(len(x['questions_list']) for x in out)} questions)")
    return out


# ======================================================================
# JSON-based loaders (官方 StreamingBench 协议 + OVO-Bench 风格切片)
# ======================================================================
#
# 协议要点 (确认了官方 src/benchmark/{StreamingBench,SQA,Proactive}.py 的代码):
#   - JSON 里 question.time_stamp 是【全片绝对秒】, 不是相对 segment 的偏移
#   - JSON 里 segment.time 字段【评测代码完全不读】, 只是元数据
#   - 官方 SQA / 通用 / MCU/ACU: split_video(video_path, 0, time_stamp), 即 [0, ts]
#   - 官方 Proactive: split_video(video_path, ts, current), 即 [ts, current], 1s grid
#
# 我们的策略 (对齐 OVO-Bench Forward 范式):
#   - 同一 sample_N 视频里多个 question 共享一张 hypergraph
#   - 切片 [0, max_ts] 一次  (不同 q 切到 max_ts 之内自动可见)
#       SQA: max_ts = max(q.time_stamp_sec)
#       PO:  max_ts = max(q.gt_time_stamp_sec) + 4   (覆盖 grid 1s 上限)
#       Ctx: max_ts = max(q.time_stamp_sec)
#   - 建图阶段把所有 question + options 注入 caption / fact prompt
#   - 推理阶段每个 question 按自己的 time_stamp_sec 截断 hypergraph (绝不泄漏未来)


def _flatten_segments(json_data) -> List[dict]:
    """把 SQA 的 list[group=list[seg]] 或 list[seg] 都铺平成 list[seg]."""
    flat = []
    for elem in json_data:
        if isinstance(elem, list):
            flat.extend(elem)
        elif isinstance(elem, dict):
            flat.append(elem)
    return flat


def _aggregate_questions_per_video(
    flat_segments: List[dict],
    video_path_pattern: str,
    json_data_label: str = "",
) -> Dict[str, List[Tuple[dict, dict]]]:
    """把 list[segment] 按 video_path (sample_N) 聚合所有 question.

    Args:
        flat_segments: 铺平后的 segment 列表
        video_path_pattern: 用来从 segment.video_path 提取 sample_N 的正则,
            必须有一个命名组 'n' 或单个捕获组.

    Returns:
        Dict[sample_n, List[(seg, q)]]
    """
    by_sample: Dict[str, List[Tuple[dict, dict]]] = {}
    pat = re.compile(video_path_pattern)
    for seg in flat_segments:
        vp_json = seg.get("video_path", "")
        m = pat.match(vp_json)
        if not m:
            continue
        try:
            sample_n = m.group("n")
        except IndexError:
            sample_n = m.group(1)
        for q in seg.get("questions", []):
            by_sample.setdefault(sample_n, []).append((seg, q))
    return by_sample



def _build_video_aggregated_item(
    sample_n: str,
    seg_q_list: List[Tuple[dict, dict]],
    task_label: str,
    src_video: str,
    cache_root: str,
    sub_tag: Optional[str] = None,
    extra_q_fields: Optional[List[str]] = None,
    extra_pad_seconds: float = 0.0,
    viewpoint: str = "third_person",
) -> Optional[dict]:
    """同 sample_N 下所有 question 聚合成一个建图样本.

    采用方案 A (建图阶段早停, 不物理切视频):
      - video_path 指向原视频
      - cut_end_sec 字段告诉 run_streaming_hyper_construction 只采样 [0, cut_end_sec] 内的帧
      - 等价于截到 max_ts 建图, 但省掉了 ffmpeg 重编码
    """
    if not seg_q_list:
        return None
    qs_list = []
    for q_idx, (seg, q) in enumerate(seg_q_list):
        ts_sec = _hms_to_sec(q.get("time_stamp", "0:00:00"))
        item_q = {
            "qid": f"sample_{sample_n}_q{q_idx}",
            "question": q.get("question", ""),
            "options": q.get("options", []) or [],
            "answer": q.get("answer", ""),
            "time_stamp": q.get("time_stamp", ""),
            "time_stamp_sec": ts_sec,    # 全片绝对秒
            "task_type": q.get("task_type", ""),
            "required_ability": q.get("required_ability", ""),
            "video_categories": seg.get("video_categories", ""),
        }
        if extra_q_fields:
            for k in extra_q_fields:
                if k in q:
                    item_q[k] = q[k]
                    if k.endswith("_time_stamp"):
                        item_q[f"{k}_sec"] = _hms_to_sec(q[k])
        qs_list.append(item_q)

    # 采样上限: max_ts (+ extra_pad)
    if extra_q_fields and any("ground_truth_time_stamp" in k for k in extra_q_fields):
        # PO: 用 gt_time_stamp_sec 做上限 (+4s 覆盖 grid)
        max_ts = max(q.get("ground_truth_time_stamp_sec", q["time_stamp_sec"]) for q in qs_list)
    else:
        max_ts = max(q["time_stamp_sec"] for q in qs_list)
    cut_end = max_ts + extra_pad_seconds

    # 建图阶段送进 VLM 的合并 question_block
    qblock_lines = []
    for i, q in enumerate(qs_list):
        opts = q.get("options", []) or []
        opts_str = ""
        if opts:
            # contextual options 已带 'A. ' 前缀, 否则补 (A)/(B)/..
            if isinstance(opts[0], str) and opts[0][:2] in ("A.", "B.", "C.", "D."):
                opts_str = " | ".join(opts)
            else:
                opts_str = " | ".join(f"({chr(65+j)}) {o}" for j, o in enumerate(opts))
        gt_out = q.get("ground_truth_output", "")
        line = f"[Q{i+1} @ {q['time_stamp']}] {q['question']}"
        if opts_str:
            line += f"  Options: {opts_str}"
        if gt_out:
            line += f"  Trigger output: \"{gt_out}\""
        qblock_lines.append(line)
    question_block = "\n".join(qblock_lines)

    sample_id = f"{sub_tag}_sample_{sample_n}" if sub_tag else f"sample_{sample_n}"
    return {
        "id": sample_id,
        "task": task_label,
        "video_path": src_video,                # 方案 A: 直接用原视频, 建图阶段按 cut_end_sec 早停
        "video": os.path.basename(src_video),
        "cut_end_sec": cut_end,
        "question": question_block,    # caption / fact prompt 用
        "options": None,
        "questions_list": qs_list,
        "test_info": [{"realtime": 1e9}],   # offline; 推理脚本按 q.time_stamp_sec 自截断
        "viewpoint": viewpoint,
        "sample_n": sample_n,
        "sub_type": sub_tag,
        "_raw": [s for s, _ in seg_q_list],
    }


def load_streamingbench_sqa_json(
    json_path: str = "${DATA_ROOT}/StreamingBench/src/data/questions_sqa.json",
    disk_root: str = "${DATA_ROOT}/StreamingBench-/Sequential_Question_Answering",
    cache_root: str = "${DATA_ROOT}/StreamingBench-/_segments_cache/sqa",
) -> List[dict]:
    """SQA 加载: 同 sample_N 所有 question 聚合, 切到 max(time_stamp).

    SQA 一个视频 5 个 question (group 内时间从早到晚), 共享一张超图.
    推理时按各 question 自己的 time_stamp_sec 截断 hypergraph + 拼 oracle history.
    """
    if not os.path.isfile(json_path):
        logger.warning(f"SQA JSON 不存在: {json_path}")
        return []
    raw = json.load(open(json_path, "r", encoding="utf-8"))
    flat = _flatten_segments(raw)
    by_sample = _aggregate_questions_per_video(
        flat, r"\./videos/sample_(?P<n>\d+)_sqa\.mp4", "SQA"
    )

    out = []
    for sample_n, seg_q_list in by_sample.items():
        src_disk = os.path.join(disk_root, f"sample_{sample_n}", "video.mp4")
        if not os.path.isfile(src_disk):
            logger.debug(f"  SQA sample_{sample_n} disk 视频缺失")
            continue
        item = _build_video_aggregated_item(
            sample_n=sample_n,
            seg_q_list=seg_q_list,
            task_label="streamingbench_sqa",
            src_video=src_disk,
            cache_root=cache_root,
            sub_tag=None,
            viewpoint="third_person",
        )
        if item is not None:
            out.append(item)
    logger.info(
        f"SQA JSON loaded: {len(out)} samples, "
        f"{sum(len(it['questions_list']) for it in out)} questions"
    )
    return out


def load_streamingbench_proactive_json(
    json_path: str = "${DATA_ROOT}/StreamingBench/src/data/questions_proactive.json",
    disk_root: str = "${DATA_ROOT}/StreamingBench-/Proactive_Output",
    cache_root: str = "${DATA_ROOT}/StreamingBench-/_segments_cache/proactive",
    test_grid_seconds: float = 1.0,
) -> List[dict]:
    """Proactive Output 加载: 同 sample_N 所有 trigger question 聚合, 切到 max(gt_ts) + 4s.

    test_info = 每个 question 按 1s grid 在 [ts+1, gt_ts+4] 滚动检测的列表
    (与官方 StreamingBenchProactive.py 完全对齐, GT_output 注入到 query "Is it the right time...?").
    """
    if not os.path.isfile(json_path):
        logger.warning(f"Proactive JSON 不存在: {json_path}")
        return []
    raw = json.load(open(json_path, "r", encoding="utf-8"))
    flat = _flatten_segments(raw)
    by_sample = _aggregate_questions_per_video(
        flat, r"\./videos/sample_(?P<n>\d+)_proactive\.mp4", "PO"
    )

    out = []
    for sample_n, seg_q_list in by_sample.items():
        src_disk = os.path.join(disk_root, f"sample_{sample_n}", "video.mp4")
        if not os.path.isfile(src_disk):
            continue
        item = _build_video_aggregated_item(
            sample_n=sample_n,
            seg_q_list=seg_q_list,
            task_label="streamingbench_proactive",
            src_video=src_disk,
            cache_root=cache_root,
            sub_tag=None,
            extra_q_fields=["ground_truth_time_stamp", "ground_truth_output"],
            extra_pad_seconds=4.0,
            viewpoint="third_person",
        )
        if item is None:
            continue

        # 重写 test_info: 每 q 滚动 grid (绝对时间)
        ti = []
        for q in item["questions_list"]:
            ask_t = q["time_stamp_sec"]
            gt_t = q.get("ground_truth_time_stamp_sec", ask_t + 1)
            t = ask_t + 1.0
            upper = gt_t + 4.0
            while t <= upper + 1e-6:
                ti.append({
                    "realtime": float(t),
                    "qid": q["qid"],
                    "ask_time_sec": ask_t,
                    "ground_truth_time_sec": gt_t,
                    "ground_truth_output": q.get("ground_truth_output", ""),
                })
                t += test_grid_seconds
        item["test_info"] = ti
        out.append(item)
    logger.info(
        f"Proactive JSON loaded: {len(out)} samples, "
        f"{sum(len(it['questions_list']) for it in out)} questions, "
        f"{sum(len(it['test_info']) for it in out)} grid points"
    )
    return out


def load_streamingbench_contextual_json(
    json_path: str = "${DATA_ROOT}/StreamingBench/src/data/questions_omni.json",
    misleading_disk_root: str = "${DATA_ROOT}/StreamingBench-/Misleading_Context_Understanding",
    anomaly_disk_root: str = "${DATA_ROOT}/StreamingBench-/Anomaly_Context_Understanding",
    cache_root: str = "${DATA_ROOT}/StreamingBench-/_segments_cache/contextual",
    include_subtypes: Tuple[str, ...] = (
        "Misleading Context Understanding",
        "Anomaly Context Understanding",
    ),
) -> List[dict]:
    """Contextual (MCU + ACU) 加载: 同 sample_N 所有 question 聚合, 切到 max(time_stamp).

    sub_tag = mcu / acu, 用 video_path 文件名前缀区分.
    """
    if not os.path.isfile(json_path):
        logger.warning(f"Omni JSON 不存在: {json_path}")
        return []
    raw = json.load(open(json_path, "r", encoding="utf-8"))
    flat = _flatten_segments(raw)

    # 先按 (sub_tag, sample_n) 聚合
    by_sample: Dict[Tuple[str, str], List[Tuple[dict, dict]]] = {}
    for seg in flat:
        qs = seg.get("questions", [])
        if not qs:
            continue
        tt = qs[0].get("task_type", "")
        if tt not in include_subtypes:
            continue
        sub_tag = "mcu" if "Misleading" in tt else "acu"
        vp = seg.get("video_path", "")
        m = re.search(r"sample_(\d+)_", os.path.basename(vp))
        if not m:
            continue
        sample_n = m.group(1)
        for q in qs:
            by_sample.setdefault((sub_tag, sample_n), []).append((seg, q))

    out = []
    for (sub_tag, sample_n), seg_q_list in by_sample.items():
        disk_root = misleading_disk_root if sub_tag == "mcu" else anomaly_disk_root
        src_disk = os.path.join(disk_root, f"sample_{sample_n}", "video.mp4")
        if not os.path.isfile(src_disk):
            continue
        item = _build_video_aggregated_item(
            sample_n=sample_n,
            seg_q_list=seg_q_list,
            task_label=f"streamingbench_contextual_{sub_tag}",
            src_video=src_disk,
            cache_root=os.path.join(cache_root, sub_tag),
            sub_tag=sub_tag,
            viewpoint="third_person",
        )
        if item is not None:
            out.append(item)
    logger.info(
        f"Contextual JSON loaded: {len(out)} samples (MCU+ACU), "
        f"{sum(len(it['questions_list']) for it in out)} questions"
    )
    return out


# ======================================================================
# 统一入口
# ======================================================================

def load_dataset(name: str, **kwargs) -> List[dict]:
    """
    Args:
        name: "ovo_forward" | "streamingbench_proactive" | "streamingbench_proactive_csv"
              | "streamingbench_sequential" | "streamingbench_contextual"
              | "streamingbench_sqa_json" | "streamingbench_proactive_json"
              | "streamingbench_contextual_json"
              | "estp" | "egoschema" | "proassist"
        kwargs: 透传到对应 loader
    """
    name = name.lower().strip()
    if name in ("ovo_forward", "ovo", "ovobench_forward"):
        return load_ovo_forward(**kwargs)
    if name in ("streamingbench_proactive", "streaming_proactive", "streamingbench"):
        return load_streamingbench_proactive(**kwargs)
    if name == "streamingbench_proactive_csv":
        return load_streamingbench_proactive_csv(**kwargs)
    if name in ("streamingbench_sequential", "streaming_sequential", "sequential_qa"):
        return load_streamingbench_sequential(**kwargs)
    if name in ("streamingbench_contextual", "streaming_contextual", "contextual"):
        return load_streamingbench_contextual(**kwargs)
    # JSON-based (官方协议: 按 time 切 segment) ---
    if name in ("streamingbench_sqa_json", "sqa_json"):
        return load_streamingbench_sqa_json(**kwargs)
    if name in ("streamingbench_proactive_json", "proactive_json"):
        return load_streamingbench_proactive_json(**kwargs)
    if name in ("streamingbench_contextual_json", "contextual_json"):
        return load_streamingbench_contextual_json(**kwargs)
    # ---
    if name in ("estp", "estp_bench"):
        return load_estp_bench(**kwargs)
    if name in ("egoschema", "ego_schema"):
        return load_egoschema(**kwargs)
    if name in ("proassist", "pro_assist"):
        return load_proassist(**kwargs)
    raise ValueError(f"未知数据集: {name}")
