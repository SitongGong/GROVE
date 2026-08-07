"""EgoLife 参与者时间线工具

EgoLife 把每天拍的视频切成 ~30s 的 mp4,文件名编码绝对起点时间:
    DAY{d}_{PID}_{HHMMSSff}.mp4
其中 `ff` 是 1/100 秒。相邻文件不一定时间连续 —— 中途用户可能停止录制然后
下午/晚上再开始,所以必须显式检测 session_gap,episode segmenter 会在 gap 处
强制插边界,proactive monitor 会在 gap 处插入 session_gap 事件。

关键类:
    VideoSegment           一个 mp4 文件 + 其在 day 时间轴上的 (start,end) 秒数
    SessionGap             prev/next 之间超过阈值的时间断裂
    ParticipantTimeline    扫描参与者目录 -> 时间表 + gap 列表 + 绝对时间格式化

这个模块只负责"时间本身",不涉及抽帧 / VLM 调用 —— 那是 video_processor / builder 的事情。
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)


_FNAME_RE = re.compile(r"^DAY(\d+)_([A-Z0-9_]+)_(\d{2})(\d{2})(\d{2})(\d{2})\.mp4$", re.IGNORECASE)


def parse_egolife_filename(fname: str) -> Optional[Dict]:
    """'DAYn_PID_HHMMSSff.mp4' -> {day, participant_id, start_sec_in_day, ...}。"""
    m = _FNAME_RE.match(os.path.basename(fname))
    if not m:
        return None
    day = int(m.group(1))
    pid = m.group(2)
    hh, mm, ss, ff = int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6))
    start_sec = hh * 3600 + mm * 60 + ss + ff / 100.0
    return {
        "day": day,
        "participant_id": pid,
        "start_sec": start_sec,
        "hh": hh, "mm": mm, "ss": ss, "ff_centisec": ff,
    }


def abs_time_str(day: int, total_sec_in_day: float) -> str:
    """(day, 秒 in day) -> 'DAYd-HH:MM:SS' 字符串(下取整秒)。"""
    secs = max(0, int(total_sec_in_day))
    h = secs // 3600
    m = (secs % 3600) // 60
    s = secs % 60
    return f"DAY{max(1, day)}-{h:02d}:{m:02d}:{s:02d}"


def _read_video_duration(video_path: str) -> float:
    """cv2 读实测时长(秒)。失败返回 30.0 作兜底假设(EgoLife 标准段)。"""
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if fps > 0 and n > 0:
            return n / fps
    except Exception as e:
        logger.warning(f"[egolife_timeline] failed to probe duration of {video_path}: {e}")
    return 30.0


@dataclass
class VideoSegment:
    """单个 mp4 在参与者时间轴上的位置。"""
    file_path: str
    day: int
    participant_id: str
    start_sec_in_day: float       # 按文件名起点
    duration_sec: float           # 实测
    end_sec_in_day: float = 0.0   # 自动计算

    def __post_init__(self):
        if self.end_sec_in_day == 0.0:
            self.end_sec_in_day = self.start_sec_in_day + self.duration_sec

    @property
    def abs_start_str(self) -> str:
        return abs_time_str(self.day, self.start_sec_in_day)

    @property
    def abs_end_str(self) -> str:
        return abs_time_str(self.day, self.end_sec_in_day)


@dataclass
class SessionGap:
    """相邻两段之间的时间断裂(超过阈值)。"""
    prev_segment_index: int         # timeline.segments 中的下标
    next_segment_index: int
    prev_end_sec_in_day: float
    next_start_sec_in_day: float
    prev_day: int
    next_day: int
    gap_duration_sec: float

    def to_dict(self) -> Dict:
        return {
            "prev_segment_index": self.prev_segment_index,
            "next_segment_index": self.next_segment_index,
            "prev_end": abs_time_str(self.prev_day, self.prev_end_sec_in_day),
            "next_start": abs_time_str(self.next_day, self.next_start_sec_in_day),
            "gap_duration_sec": self.gap_duration_sec,
        }


@dataclass
class ParticipantTimeline:
    """一个参与者的所有视频段 + gap 列表,按时间升序。"""
    participant_id: str
    root_dir: str                   # 如 ${DATA_ROOT}/EgoLife/egolife/A1_JAKE
    segments: List[VideoSegment] = field(default_factory=list)
    gaps: List[SessionGap] = field(default_factory=list)
    gap_threshold_sec: float = 60.0

    # ---- 构建 ----

    @classmethod
    def scan(cls, root_dir: str, gap_threshold_sec: float = 60.0,
             probe_duration: bool = True) -> "ParticipantTimeline":
        """扫描 {root_dir}/DAY*/*.mp4,返回完整时间线。

        Args:
            root_dir: 参与者根目录,例如 ${DATA_ROOT}/EgoLife/egolife/A1_JAKE
            gap_threshold_sec: 相邻段间隔超过此值 → 视为 session_gap
            probe_duration: 为 True 时用 cv2 读每段实测时长(慢一点,但准确)。
                            为 False 时按 30s 假设(快,适合只需要列表预览)。
        """
        pid = os.path.basename(root_dir.rstrip("/"))
        timeline = cls(
            participant_id=pid, root_dir=root_dir,
            gap_threshold_sec=gap_threshold_sec,
        )

        # 收集所有 mp4
        all_files = []
        if not os.path.isdir(root_dir):
            logger.error(f"[egolife_timeline] not a directory: {root_dir}")
            return timeline

        for day_dir in sorted(os.listdir(root_dir)):
            if not day_dir.upper().startswith("DAY"):
                continue
            d_path = os.path.join(root_dir, day_dir)
            if not os.path.isdir(d_path):
                continue
            for fn in sorted(os.listdir(d_path)):
                if not fn.lower().endswith(".mp4"):
                    continue
                info = parse_egolife_filename(fn)
                if info is None:
                    logger.warning(f"[egolife_timeline] skip non-standard filename: {fn}")
                    continue
                all_files.append((info, os.path.join(d_path, fn)))

        # 按 (day, start_sec) 排序
        all_files.sort(key=lambda x: (x[0]["day"], x[0]["start_sec"]))

        # 构建 VideoSegment
        for info, path in all_files:
            dur = _read_video_duration(path) if probe_duration else 30.0
            timeline.segments.append(VideoSegment(
                file_path=path,
                day=info["day"],
                participant_id=info["participant_id"],
                start_sec_in_day=info["start_sec"],
                duration_sec=dur,
            ))

        # 检测 gap
        for i in range(1, len(timeline.segments)):
            prev = timeline.segments[i - 1]
            cur = timeline.segments[i]
            # 跨天默认不算 gap(天与天之间本来就断)——我们把跨天强制视为 gap,
            # 因为主动服务规则跨天语义不应连续(sit_start 累计应该清零)。
            if prev.day != cur.day:
                gap = (cur.start_sec_in_day + (cur.day - prev.day) * 86400) \
                      - prev.end_sec_in_day
                timeline.gaps.append(SessionGap(
                    prev_segment_index=i - 1,
                    next_segment_index=i,
                    prev_end_sec_in_day=prev.end_sec_in_day,
                    next_start_sec_in_day=cur.start_sec_in_day,
                    prev_day=prev.day, next_day=cur.day,
                    gap_duration_sec=gap,
                ))
                continue
            gap = cur.start_sec_in_day - prev.end_sec_in_day
            if gap > gap_threshold_sec:
                timeline.gaps.append(SessionGap(
                    prev_segment_index=i - 1,
                    next_segment_index=i,
                    prev_end_sec_in_day=prev.end_sec_in_day,
                    next_start_sec_in_day=cur.start_sec_in_day,
                    prev_day=prev.day, next_day=cur.day,
                    gap_duration_sec=gap,
                ))

        logger.info(
            f"[egolife_timeline] {pid}: {len(timeline.segments)} segments, "
            f"{len(timeline.gaps)} gaps > {gap_threshold_sec}s"
        )
        return timeline

    # ---- 查询 ----

    def segment_count(self) -> int:
        return len(self.segments)

    def total_duration_sec(self) -> float:
        return sum(s.duration_sec for s in self.segments)

    def gap_before(self, segment_index: int) -> Optional[SessionGap]:
        """返回在 segment `segment_index` 之前的 gap(如果有)。"""
        for g in self.gaps:
            if g.next_segment_index == segment_index:
                return g
        return None

    def iter_segments_with_gaps(self) -> Iterator[Tuple[VideoSegment, Optional[SessionGap]]]:
        """按序产出 (segment, gap_before_this_segment_or_None)。"""
        for idx, seg in enumerate(self.segments):
            yield seg, self.gap_before(idx)

    # ---- 序列化 ----

    def to_dict(self) -> Dict:
        return {
            "participant_id": self.participant_id,
            "root_dir": self.root_dir,
            "gap_threshold_sec": self.gap_threshold_sec,
            "num_segments": len(self.segments),
            "num_gaps": len(self.gaps),
            "total_duration_sec": self.total_duration_sec(),
            "segments": [
                {
                    "file_path": s.file_path,
                    "day": s.day,
                    "start_sec_in_day": s.start_sec_in_day,
                    "duration_sec": s.duration_sec,
                    "abs_start": s.abs_start_str,
                    "abs_end": s.abs_end_str,
                }
                for s in self.segments
            ],
            "gaps": [g.to_dict() for g in self.gaps],
        }


# ============================================================
# 快速 CLI 测试: 打印一个 participant 的时间线概览
# ============================================================

if __name__ == "__main__":
    import argparse
    import json as _json

    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True,
                   help="参与者根目录,如 ${DATA_ROOT}/EgoLife/egolife/A1_JAKE")
    p.add_argument("--gap", type=float, default=60.0, help="gap 阈值秒(默认 60)")
    p.add_argument("--no_probe", action="store_true", help="不读实测时长(假设每段 30s)")
    p.add_argument("--out", default=None, help="可选 JSON 输出路径")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
    tl = ParticipantTimeline.scan(
        args.root, gap_threshold_sec=args.gap,
        probe_duration=not args.no_probe,
    )
    print(f"participant={tl.participant_id}  segments={tl.segment_count()}  "
          f"gaps={len(tl.gaps)}  total={tl.total_duration_sec():.1f}s")
    print("\n-- gaps --")
    for g in tl.gaps:
        print(f"  after seg#{g.prev_segment_index} "
              f"({abs_time_str(g.prev_day, g.prev_end_sec_in_day)}) → "
              f"seg#{g.next_segment_index} "
              f"({abs_time_str(g.next_day, g.next_start_sec_in_day)}): "
              f"gap={g.gap_duration_sec:.1f}s")

    if args.out:
        with open(args.out, "w") as f:
            _json.dump(tl.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"\nsaved -> {args.out}")
