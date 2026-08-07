"""图 vs GT 对照检查 (2026-07-05, 用户要求: "从建的图直接判断效果, 和GT对照").

不跑答题, 直接把 GT 的线索时间段映射到图的时间轴, 检查该时间段内:
  - 通道B (structured_perception.jsonl) 的实体/事件/OCR 是否覆盖答案所需信息
  - fact 节点内容是否覆盖
支持部分建成的图 (build 跑一半也能查已覆盖的题)。

模式:
  week / day : MM-Lifelong Counting(默认)等题型逐题对照
    python -m hypervideo.graph_gt_check --mode week \
      --working_dir .../mmlifelong_week_v3/shared_hyper \
      --gt ${DATA_ROOT}/MM-Lifelong/week/test.json \
      --egolife_user_dir ${DATA_ROOT}/EgoLife/egolife/A1_JAKE
  egoserve   : EgoServe EgoLife 子集三机制对照 (habit=累计事件 /
               routine=跨天重复topic / memory_link=不连续episode同topic)
    python -m hypervideo.graph_gt_check --mode egoserve \
      --working_dir .../mmlifelong_week_v3/shared_hyper \
      --gt_dir ${DATA_ROOT}/EgoServe_release/EgoLife/A1_JAKE
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hypervideo.modules.structured_perception import load_structured_log  # noqa: E402


# ----------------------------------------------------------------------
# 时间工具: 图内绝对秒 = day*86400 + 当日秒
# ----------------------------------------------------------------------

def _hms_to_sec(hms: str) -> float:
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _span_to_abs(time_span: str) -> Tuple[float, float]:
    """'{day}-HH:MM:SS-HH:MM:SS' -> (abs_start, abs_end)"""
    p = time_span.split("-")
    d = int(p[0])
    return d * 86400 + _hms_to_sec(p[1]), d * 86400 + _hms_to_sec(p[2])


def _temporal_to_abs(temporal: str) -> Optional[float]:
    """fact.temporal 'DAY1-11:09:42' (或含区间) -> abs sec (取起点)"""
    m = re.search(r"DAY(\d+)[- ](\d{2}:\d{2}:\d{2})", temporal or "")
    if not m:
        return None
    return int(m.group(1)) * 86400 + _hms_to_sec(m.group(2))


class EgolifeClipMapper:
    """week GT 的 clue 是 'dayN 视频内累计秒'。EgoLife 每天由 ~30s clip 顺序拼接,
    用 clip 文件名 (DAYn_user_HHMMSSFF) 把 视频内秒 -> 当日 wall-clock 秒。"""

    def __init__(self, user_dir: str):
        self._per_day: Dict[int, List[float]] = {}
        for day_dir in sorted(glob.glob(os.path.join(user_dir, "DAY*"))):
            m = re.search(r"DAY(\d+)$", day_dir)
            if not m:
                continue
            d = int(m.group(1))
            starts = []
            for f in sorted(glob.glob(os.path.join(day_dir, "*.mp4"))):
                ts = os.path.splitext(os.path.basename(f))[0].rsplit("_", 1)[-1]
                if len(ts) >= 6 and ts.isdigit():
                    starts.append(
                        int(ts[0:2]) * 3600 + int(ts[2:4]) * 60 + int(ts[4:6]))
            self._per_day[d] = starts

    def to_wall(self, day: int, video_sec: float) -> Optional[float]:
        starts = self._per_day.get(day)
        if not starts:
            return None
        idx = min(int(video_sec // 30), len(starts) - 1)
        return starts[idx] + (video_sec - idx * 30)

    def to_abs(self, day: int, video_sec: float) -> Optional[float]:
        w = self.to_wall(day, video_sec)
        return None if w is None else day * 86400 + w


# ----------------------------------------------------------------------
# 图数据装载
# ----------------------------------------------------------------------

def load_graph(working_dir: str, sp_version: str = "v1") -> dict:
    hg_path = os.path.join(working_dir, "hypergraph.json")
    hg = json.load(open(hg_path)) if os.path.exists(hg_path) else {}
    if sp_version == "v2":
        from hypervideo.modules.structured_perception_v2 import load_structured_log_v2
        sp = []
        for r in load_structured_log_v2(working_dir):
            # v2 -> v1 形状: OCR dict 带秒 -> "[HH:MM:SS] text" 字符串
            ocr = []
            for x in r.get("on_screen_text") or []:
                if isinstance(x, dict):
                    t = float(x.get("t", 0)) % 86400
                    ocr.append(f"[{int(t)//3600:02d}:{int(t)%3600//60:02d}:{int(t)%60:02d}] {x.get('text','')}")
                else:
                    ocr.append(str(x))
            sp.append({"time_span": r["time_span"], "day_num": r.get("day_num"),
                       "entities": r.get("entities") or [],
                       "atomic_events": r.get("atomic_events") or [],
                       "on_screen_text": ocr})
    else:
        sp = load_structured_log(working_dir)
    for r in sp:
        r["_abs"] = _span_to_abs(r["time_span"])
    facts = list((hg.get("facts") or {}).values())
    for f in facts:
        f["_abs"] = _temporal_to_abs(f.get("temporal") or "")
    episodes = list((hg.get("episodes") or {}).values())
    for e in episodes:
        try:
            e["_abs"] = (float(e["start_seconds"]), float(e["end_seconds"]))
        except Exception:
            e["_abs"] = None
    return {"hg": hg, "sp": sp, "facts": facts, "episodes": episodes}


def graph_built_until(g: dict) -> float:
    """图当前建到的绝对秒 (SP 与 episode 取大), 用于判断题目是否已可查。"""
    mx = 0.0
    for r in g["sp"]:
        mx = max(mx, r["_abs"][1])
    for e in g["episodes"]:
        if e.get("_abs"):
            mx = max(mx, e["_abs"][1])
    return mx


def slice_graph(g: dict, lo: float, hi: float) -> dict:
    sp = [r for r in g["sp"] if r["_abs"][0] < hi and r["_abs"][1] > lo]      # 取和线索时间有交集的窗口
    facts = [f for f in g["facts"]
             if f.get("_abs") is not None and lo <= f["_abs"] <= hi]
    return {"sp": sp, "facts": facts}


def _fmt_abs(t: float) -> str:
    d = int(t // 86400)
    r = int(t % 86400)
    return f"D{d}-{r//3600:02d}:{r%3600//60:02d}:{r%60:02d}"


# ----------------------------------------------------------------------
# 模式 1: MM-Lifelong week/day 逐题对照
# ----------------------------------------------------------------------

def run_mmlifelong(args):
    g = load_graph(args.working_dir)
    built = graph_built_until(g)
    gt = json.load(open(args.gt))
    if args.qtype:
        gt = [q for q in gt if q.get("question_type") == args.qtype]
    mapper = None
    if args.mode == "week":
        mapper = EgolifeClipMapper(args.egolife_user_dir)

    print(f"图建到: {_fmt_abs(built)} | SP窗口 {len(g['sp'])} | "
          f"facts {len(g['facts'])} | episodes {len(g['episodes'])}")
    n_cover = n_skip = 0
    for q in gt:
        # clue -> 图绝对秒区间列表
        spans: List[Tuple[float, float]] = []
        if args.mode == "day":
            # day: clue 即连续视频秒, 图内 day_num=1 -> abs = 86400 + sec
            for iv in q.get("clue_intervals") or []:
                spans.append((86400 + iv[0], 86400 + iv[1]))
        else:
            for c in q.get("clue_intervals") or []:
                m = re.search(r"day(\d+)", str(c.get("video_id", "")), re.I)
                if not m:
                    continue
                d = int(m.group(1))
                for iv in c.get("intervals") or []:
                    a = mapper.to_abs(d, iv[0])
                    b = mapper.to_abs(d, iv[1])
                    if a is not None and b is not None:
                        spans.append((a, b))
        if not spans:
            continue
        if max(b for _, b in spans) > built:
            n_skip += 1
            continue
        n_cover += 1
        print(f"\n{'═'*90}\n[{q['index']}] ({q.get('question_type')}) "
              f"{q['question']}\n  GT = {q['answer']}")
        for lo, hi in spans:
            lo2, hi2 = lo - args.margin, hi + args.margin
            sl = slice_graph(g, lo2, hi2)
            print(f"  ── 线索段 {_fmt_abs(lo)}~{_fmt_abs(hi)} "
                  f"(±{args.margin}s): SP {len(sl['sp'])}窗 fact {len(sl['facts'])}条")
            for r in sl["sp"]:
                ents = "; ".join(
                    f"{e.get('count')}x {e.get('name')}@{e.get('location')}"
                    for e in r["entities"][:args.top])
                evs = "; ".join(
                    f"{e.get('subject')}-{e.get('action')}-{e.get('object')}"
                    for e in r["atomic_events"][:args.top])
                print(f"    [SP {r['time_span']}]")
                if evs:
                    print(f"      事件: {evs}")
                if ents:
                    print(f"      实体: {ents}")
                if r["on_screen_text"]:
                    print(f"      OCR : {r['on_screen_text'][:args.top]}")
            for f in sl["facts"][:args.top]:
                print(f"    [fact {f.get('temporal')}] {str(f.get('content'))[:500]}")
    print(f"\n{'═'*90}\n可查 {n_cover} 题 / 未建到 {n_skip} 题 / 共 {len(gt)} 题"
          f" (图进度 {_fmt_abs(built)})")


# ----------------------------------------------------------------------
# 模式 1b: LLM 裁决 (--llm_judge): 只凭图内容答题, 与 GT 程序化比对
# 判决: CORRECT(数/序正确) / WRONG(记录了但数错) / INSUFFICIENT(没记到)
# 目的: 验证"检索完美时图内容能否答对" —— 机制正确性的直接度量,
#       区分感知层丢失(INSUFFICIENT)和计数/聚合错误(WRONG)。
# ----------------------------------------------------------------------

_JUDGE_PROMPT = """You are auditing a video memory system. Below is EVERYTHING the system \
recorded for the relevant time segments of a video (structured entity inventories with counts, \
atomic action events, verbatim on-screen text, and natural-language fact notes; all timestamped, \
listed in chronological order). The original video is NOT available to you.

Answer the question using ONLY these records. Counting rules:
- The SAME time segment may be described by several overlapping records (a structured window and \
several fact notes); do NOT double-count an object/action that is clearly the same instance.
- Different time segments are separate: sum action occurrences across segments.
- For "how many X" about objects: use the recorded exact counts; if several records of the same \
window disagree, prefer the most specific/largest complete enumeration.
- For order questions: use the timestamps.

Question: {question}

=== RECORDED MEMORY (chronological) ===
{evidence}
=== END ===

Return STRICT JSON only:
{{"answerable": true/false, "answer": "<number or short phrase, or empty if unanswerable>",
  "basis": "<one sentence: which records support it>"}}
If the records do not contain the needed information, set answerable=false."""


def _build_evidence(g: dict, spans: List[Tuple[float, float]], margin: float,
                    max_chars: int = 9000) -> str:
    """把全部线索段的图记录拼成带时间戳的编年文本 (SP实体/事件/OCR + facts)。"""
    parts: List[str] = []
    for i, (lo, hi) in enumerate(spans):
        sl = slice_graph(g, lo - margin, hi + margin)
        parts.append(f"\n--- Segment {i+1}: {_fmt_abs(lo)} ~ {_fmt_abs(hi)} ---")
        for r in sl["sp"]:
            parts.append(f"[window {r['time_span']}]")
            evs = [f"{e.get('subject')} {e.get('action')} {e.get('object')}"
                   f" ({e.get('detail','')})"
                   for e in r["atomic_events"] if isinstance(e, dict)]
            if evs:
                parts.append("  events: " + "; ".join(evs))
            ents = [f"{e.get('count')}x {e.get('name')}"
                    f" [{e.get('attributes','')}] @{e.get('location','')}"
                    for e in r["entities"] if isinstance(e, dict)]
            if ents:
                parts.append("  entities: " + "; ".join(ents))
            if r["on_screen_text"]:
                parts.append("  on_screen_text: " + " | ".join(
                    str(x) for x in r["on_screen_text"]))
        for f in sl["facts"]:
            parts.append(f"[fact {f.get('temporal')}] {f.get('content')}")
    text = "\n".join(parts)
    return text[:max_chars]


def _nums(s: str) -> List[str]:
    _WORD2NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                 "five": "5", "six": "6", "seven": "7", "eight": "8",
                 "nine": "9", "ten": "10", "once": "1", "twice": "2",
                 "thrice": "3"}
    s2 = " " + s.lower() + " "
    for w, d in _WORD2NUM.items():
        s2 = re.sub(rf"\b{w}\b", d, s2)
    return re.findall(r"\d+(?:\.\d+)?", s2)


def _answers_match(gt: str, pred: str) -> Optional[bool]:
    """数字/序列比对; 非数字题退化为双向包含; 无法判定返回 None (人工看)。"""
    gt_n, pr_n = _nums(gt), _nums(pred)
    if gt_n:
        if not pr_n:
            return False
        return gt_n == pr_n
    a = re.sub(r"[^a-z0-9一-鿿]", "", gt.lower())
    b = re.sub(r"[^a-z0-9一-鿿]", "", pred.lower())
    if not a or not b:
        return None
    if a in b or b in a:
        return True
    return None


def run_mmlifelong_judge(args):
    """--llm_judge: 逐题构造证据 -> LLM 只凭证据答题 -> 与 GT 比对出三态判决。"""
    from openai import OpenAI
    from hypervideo.modules.structured_perception import _parse_json_object
    try:
        from dotenv import load_dotenv
        load_dotenv("${GROVE_ENV_FILE}")
    except ImportError:
        pass
    client = OpenAI()
    g = load_graph(args.working_dir, sp_version=getattr(args, "sp_version", "v1"))
    built = graph_built_until(g)
    gt = json.load(open(args.gt))
    if args.qtype:
        gt = [q for q in gt if q.get("question_type") == args.qtype]
    mapper = None
    if args.mode == "week":
        mapper = EgolifeClipMapper(args.egolife_user_dir)

    print(f"图建到: {_fmt_abs(built)} | judge={args.judge_model} | "
          f"margin=±{args.margin}s | 题型={args.qtype or '全部'}")
    verdicts = {"CORRECT": [], "WRONG": [], "INSUFFICIENT": [], "MANUAL": []}
    n_skip = 0
    for q in gt:
        spans: List[Tuple[float, float]] = []
        if args.mode == "day":
            for iv in q.get("clue_intervals") or []:
                spans.append((86400 + iv[0], 86400 + iv[1]))
        elif args.mode == "month":
            # month: GT clue_interval 的 video_id = 建图DAY+1; 图fact _abs = DAY*86400 + video内秒
            for c in q.get("clue_interval") or []:
                day = int(c["video_id"]) - 1
                for iv in c.get("intervals") or []:
                    spans.append((day * 86400 + iv[0], day * 86400 + iv[1]))
        else:
            for c in q.get("clue_intervals") or []:
                m = re.search(r"day(\d+)", str(c.get("video_id", "")), re.I)
                if not m:
                    continue
                d = int(m.group(1))
                for iv in c.get("intervals") or []:
                    a = mapper.to_abs(d, iv[0])
                    b = mapper.to_abs(d, iv[1])
                    if a is not None and b is not None:
                        spans.append((a, b))
        if not spans:
            continue
        if max(b for _, b in spans) > built:
            n_skip += 1
            continue
        evidence = _build_evidence(g, spans, args.margin)
        prompt = _JUDGE_PROMPT.format(question=q["question"], evidence=evidence)
        try:
            kw = {}
            if not args.judge_model.startswith("gpt-5"):
                kw["temperature"] = 0   # gpt-5 系只接受默认 temperature
            resp = client.chat.completions.create(
                model=args.judge_model,
                messages=[{"role": "user", "content": prompt}], **kw)
            d = _parse_json_object(resp.choices[0].message.content or "") or {}
        except Exception as e:
            print(f"  [{q['index']}] judge调用失败: {e}")
            continue
        pred = str(d.get("answer", "")).strip()
        if not d.get("answerable") or not pred:
            v = "INSUFFICIENT"
        else:
            m = _answers_match(str(q["answer"]), pred)
            v = "CORRECT" if m else ("WRONG" if m is False else "MANUAL")
        verdicts[v].append(q["index"])
        print(f"[{q['index']}] {v:12s} GT={str(q['answer'])[:20]:20s} "
              f"pred={pred[:24]:24s} | {q['question'][:62]}")
        if args.show_basis:
            print(f"    basis: {str(d.get('basis'))[:130]}")
    n_all = sum(len(v) for v in verdicts.values())
    print(f"\n{'═'*90}")
    for k, v in verdicts.items():
        print(f"{k:12s}: {len(v):3d}  {v}")
    if n_all:
        print(f"感知层可答对率 CORRECT/(全部已判) = "
              f"{len(verdicts['CORRECT'])}/{n_all} = "
              f"{len(verdicts['CORRECT'])/n_all*100:.0f}%   (未建到跳过 {n_skip} 题)")


# ----------------------------------------------------------------------
# 模式 2: EgoServe EgoLife 三机制对照
# ----------------------------------------------------------------------

def _parse_gt_window(tw: str) -> Optional[Tuple[int, float, float]]:
    """'DAY1 13:10:00-13:10:02' -> (1, sec_start, sec_end)"""
    m = re.match(r"DAY(\d+)\s+(\d{2}:\d{2}:\d{2})-(\d{2}:\d{2}:\d{2})", tw or "")
    if not m:
        return None
    return int(m.group(1)), _hms_to_sec(m.group(2)), _hms_to_sec(m.group(3))


def run_egoserve(args):
    g = load_graph(args.working_dir)
    built = graph_built_until(g)
    hg = g["hg"]
    print(f"图建到: {_fmt_abs(built)} | facts {len(g['facts'])} | "
          f"episodes {len(g['episodes'])} | topics {len(hg.get('topics') or {})} | "
          f"accum {len(hg.get('accumulative_events') or [])}")

    ep_by_id = {e.get("id"): e for e in g["episodes"]}

    # accumulative events 附 day (经 episode; time_sec 是当日秒)
    accum = []
    for ev in hg.get("accumulative_events") or []:
        ep = ep_by_id.get(ev.get("episode_id"))
        day = int(ep.get("day", 0)) if ep else 0
        accum.append({**ev, "_abs": day * 86400 + float(ev.get("time_sec", 0))})

    # 通道B 原子事件展开 (drink/sit/phone 的第二计数来源)
    sp_events = []
    for r in g["sp"]:
        for e in r["atomic_events"]:
            sp_events.append({**e, "_abs": r["_abs"][0], "time_span": r["time_span"]})

    lt_path = os.path.join(args.gt_dir, "long_term.json")
    lt = json.load(open(lt_path)) if os.path.exists(lt_path) else []

    # ---- habit_coaching: 累计阈值对照 ----
    print(f"\n{'═'*90}\n■ habit_coaching (GT 触发点 vs 图内累计事件)")
    for e in [x for x in lt if x.get("sub_type") == "habit_coaching"]:
        w = _parse_gt_window(e.get("current_time_window", ""))
        if not w:
            continue
        day, s, _ = w
        t_abs = day * 86400 + s
        if t_abs > built:
            continue
        key = e.get("habit_key", "")
        lookback = t_abs - args.habit_lookback * 60
        drinks_g = [a for a in accum if a["event_type"].startswith("drink")
                    and lookback <= a["_abs"] <= t_abs]
        drinks_sp = [x for x in sp_events if "drink" in str(x.get("action", ""))
                     and lookback <= x["_abs"] <= t_abs]
        sits = [a for a in accum if "sit" in a["event_type"]
                and lookback <= a["_abs"] <= t_abs]
        phones = [x for x in sp_events if "phone" in str(x.get("action", ""))
                  and lookback <= x["_abs"] <= t_abs]
        print(f"\n  [{e.get('trigger_id')}] DAY{day} "
              f"{e.get('current_time_window','').split(' ',1)[-1]}  {key[:70]}")
        print(f"    trigger_reason: {str(e.get('trigger_reason'))[:110]}")
        print(f"    图内前{args.habit_lookback:.0f}min: drink(累计层)={len(drinks_g)} "
              f"drink(SP)={len(drinks_sp)} sit={len(sits)} phone(SP)={len(phones)}")

    # ---- routine_optimization / memory_link: 跨天重复 & 不连续 topic ----
    print(f"\n{'═'*90}\n■ topic 跨天归并现状 (routine/memory_link 的机制底座)")
    topics = hg.get("topics") or {}
    t2eps: Dict[str, set] = defaultdict(set)
    for tid, t in topics.items():
        for eid in t.get("episode_ids") or []:
            t2eps[tid].add(eid)
    for f in g["facts"]:
        if f.get("topic_id") and f.get("episode_ids"):
            for eid in f["episode_ids"]:
                t2eps[f["topic_id"]].add(eid)
    n_multi = 0
    for tid, t in topics.items():
        days = sorted({int(ep_by_id[e].get("day", 0))
                       for e in t2eps.get(tid, ()) if e in ep_by_id})
        n_ep = len(t2eps.get(tid, ()))
        if len(days) >= 2:
            n_multi += 1
            print(f"  [跨天] {str(t.get('title'))[:60]} | days={days} eps={n_ep}")
    print(f"  跨天 topic {n_multi}/{len(topics)}")
    ro_keys = sorted({x.get("routine_key", "")[:60] for x in lt
                      if x.get("sub_type") == "routine_optimization"})
    if ro_keys:
        print(f"\n  GT routine_key ({len(ro_keys)}种) 供对照:")
        for k in ro_keys:
            print(f"    - {k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="day", choices=["week", "day", "egoserve", "month"])
    ap.add_argument("--working_dir", default="${GROVE_WORK}/all_results/mmlifelong_day_v3/shared_hyper")
    ap.add_argument("--gt", default="${DATA_ROOT}/MM-Lifelong/day/test.json", help="week/day: MM-Lifelong test.json")
    ap.add_argument("--gt_dir", default="", help="egoserve: EgoServe_release/EgoLife/<user>")
    ap.add_argument("--egolife_user_dir",
                    default="${DATA_ROOT}/EgoLife/egolife/A1_JAKE",
                    help="week: clip 文件名映射视频秒->wall-clock")
    ap.add_argument("--qtype", default="Counting", help="题型过滤, 空=全部")
    ap.add_argument("--margin", type=float, default=5.0)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--habit_lookback", type=float, default=150.0,
                    help="habit 对照回看分钟数")
    ap.add_argument("--llm_judge", action="store_true",
                    help="LLM只凭图内容答题并与GT比对 (CORRECT/WRONG/INSUFFICIENT)")
    ap.add_argument("--judge_model", default="gpt-5-mini")
    ap.add_argument("--show_basis", action="store_true",
                    help="打印judge引用的证据摘要")
    ap.add_argument("--sp_version", default="v1", choices=["v1","v2"],
                    help="通道B版本: v2=时间戳三元组+流式去重 (structured_perception_v2.jsonl)")
    args = ap.parse_args()
    if args.mode == "egoserve":
        run_egoserve(args)
    elif args.llm_judge:
        run_mmlifelong_judge(args)
    else:
        run_mmlifelong(args)


if __name__ == "__main__":
    main()
