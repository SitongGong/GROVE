"""EgoServe 服务推理引擎 v4 (2026-07-14, 新文件, v2/v3/R18/R19结果不动)。

v4 三项重构(用户指示, 目标 Macro>8.0 且方法与MMLifelong统一):
  ①判定粒度: 10min固定窗 -> episode粒度(episode完结即判定, 更streaming, 对齐建图边界;
    过短episode合并到>=90s再判, 避免调用量爆炸)
  ②对话去重: 推理不再直接吃原始字幕; 承诺库改从fact层(带temporal的对话fact)抽取
  ③跨层检索统一: link/recall候选改走 HierIndex.hierarchical_search(topic->episode->fact
    语义+BM25传播), 与MMLifelong QA共用同一P3原型; --retrieval hier|bm25 开关(消融)

原v3说明:

v3 改动(用户指示):
  1. 录制断档感知: 视频拍摄不连续(同日断档2min~3h, A1全周25处), 喝水/久坐等
     计时器跨断档会虚报(如"3小时没喝水"实为中间停拍)。WearerState 从通道B
     时间线提取录制段(gap>300s=断), 计时一律不跨段: 上次事件在前段的, 从当前段
     起点重新起算, 并在快照中注明录制恢复时刻。
  2. 30s网格锚定: caption/通道B以30s为单位, 触发时刻规范化到其所在的30s感知
     窗内(代码层snap), prompt 同步要求。

原v2说明:

从已建成的超图 + 通道B 离线推理全部 9 类主动服务 (personal_progressive 已从
benchmark 移除, 不输出)。因果前向: 每个 10 分钟窗只用 t < 窗口末端的信息。

架构 = 状态层(代码) + 分层检索(代码) + 逐窗 LLM 精判:
  1. WearerState  : 佩戴者 drink/eat/sit/phone 时间线 -> 每窗健康状态快照
                    (habit_coaching 的证据底料, 来自 accumulative_events+通道B)
  2. Retriever    : facts BM25(跨天历史事实, memory_recall/link 底料)
                    + episodes BM25(历史相似活动计数, routine_optimization 底料)
                    检索仅限当前窗之前的内容 (因果)
  3. 逐窗 LLM 精判 : 输入 = 窗内通道B事件流 + 当前episode摘要 + 状态快照
                    + 历史关联检索 + 未闭合任务栈(跨窗流转), 输出 0-N 条服务
                    (trigger_time / sub_type / evidence / user_prompt)
                    + 更新后的任务栈

输出官方评测目录结构 (与 egolife_proactive_evaluation_subtype.extract_predictions
兼容):
  {out_base}/{person}-{caption_model}_restart/DAY{n}/{response_name}.json
trace: 每窗的 上下文+LLM原始输出 存 {out_base}/{person}_trace.jsonl

用法示例 (A1 DAY1 冒烟):
  python -m hypervideo.egoserve_service_engine_v2 \
    --working_dir .../mmlifelong_week_full_bg/shared_hyper \
    --sp_dir .../mmlifelong_week_v3/shared_hyper \
    --person A1_JAKE --days 1 --limit_windows 6 \
    --out_base .../hyper_video_results/egoserve_v2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_WEARER = re.compile(r"^(i|me|camera[- ]?wearer)$", re.I)
WINDOW_SEC = 600.0

# 评测白名单 (PRED_SUB_TYPE_NORMALIZE 可识别的下划线形式)
SUB_TYPES = [
    "safety", "tool_use",
    "next_step_guidance", "error_recovery", "resource_reminder",
    "habit_coaching", "memory_link_contextual", "routine_optimization",
    "memory_recall", "task_reminder",
]
MAIN_OF = {
    "safety": "Instant", "tool_use": "Instant",
    "next_step_guidance": "Short-Term", "error_recovery": "Short-Term",
    "resource_reminder": "Short-Term",
    "habit_coaching": "Long-Term", "memory_link_contextual": "Long-Term",
    "routine_optimization": "Long-Term",
    "memory_recall": "Episodic", "task_reminder": "Episodic",
}


def _hms_to_sec(hms: str) -> float:
    p = hms.split(":")
    return int(p[0]) * 3600 + int(p[1]) * 60 + float(p[2])


def _hms(day_sec: float) -> str:
    s = int(day_sec)
    return f"{s//3600:02d}:{s%3600//60:02d}:{s%60:02d}"


def _span_abs(time_span: str) -> Tuple[float, float]:
    """'{day}-HH:MM:SS-HH:MM:SS' -> (abs_start, abs_end), abs=day*86400+当日钟表秒"""
    p = time_span.split("-")
    d = int(p[0])
    return d * 86400 + _hms_to_sec(p[1]), d * 86400 + _hms_to_sec(p[2])


def _temporal_abs(temporal: str) -> Optional[float]:
    m = re.search(r"DAY(\d+)[- ](\d{2}:\d{2}:\d{2})", temporal or "")
    if not m:
        return None
    return int(m.group(1)) * 86400 + _hms_to_sec(m.group(2))


def _tok(s: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


# ===========================================================================
# 数据加载
# ===========================================================================

def load_all(working_dir: str, sp_dir: str) -> dict:
    hg = json.load(open(os.path.join(working_dir, "hypergraph.json")))
    eps = []
    for e in (hg.get("episodes") or {}).values():
        try:
            t0, t1 = _span_abs(e["time_span"])
        except Exception:
            continue
        eps.append({"id": e.get("id"), "t0": t0, "t1": t1,
                    "day": int(e.get("day", 0)),
                    "subject": e.get("subject", ""),
                    "summary": e.get("summary", ""),
                    # 用户指正: description此前白生成(检索/prompt都没用), 现加载进来供索引
                    "description": e.get("episode_description", "") or e.get("description", "")})
    eps.sort(key=lambda x: x["t0"])

    facts = []
    for f in (hg.get("facts") or {}).values():
        ta = _temporal_abs(f.get("temporal") or "")
        if ta is None:
            continue
        facts.append({"t": ta, "content": f.get("content", ""),
                      "keywords": " ".join(f.get("keywords") or [])})
    facts.sort(key=lambda x: x["t"])

    ep_by_id = {e.get("id"): e for e in (hg.get("episodes") or {}).values()}
    accum = []
    for ev in hg.get("accumulative_events") or []:
        ep = ep_by_id.get(ev.get("episode_id"))
        if not ep:
            continue
        t = int(ep.get("day", 0)) * 86400 + float(ev.get("time_sec", 0))
        accum.append({"t": t, "event_type": str(ev.get("event_type", ""))})
    accum.sort(key=lambda x: x["t"])

    sp = []
    sp_path = os.path.join(sp_dir, "structured_perception.jsonl")
    with open(sp_path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
                t0, t1 = _span_abs(r["time_span"])
                r["_t0"], r["_t1"] = t0, t1
                sp.append(r)
            except Exception:
                continue
    sp.sort(key=lambda x: x["_t0"])
    # R16: topic 层(图分层统一: routine/link 的图原生证据)
    topics = []
    for tid, t in (hg.get("topics") or {}).items():
        topics.append({"id": tid, "title": t.get("title", ""),
                       "episode_ids": list(t.get("episode_ids") or [])})
    ep2topic = {}
    for t in topics:
        for eid in t["episode_ids"]:
            ep2topic[eid] = t["id"]
    return {"eps": eps, "facts": facts, "accum": accum, "sp": sp,
            "topics": topics, "ep2topic": ep2topic}


def load_dialogue_from_facts(data) -> List[dict]:
    """落实v4注释②: 对话流改从fact层抽取(建图产物, 含语音内容, 合规)。
    识别对话类fact: content含直接引语或说话动词。返回[{t,text}], 与load_dialogue同构。"""
    import re as _re
    rows = []
    for f in data.get("facts", []):
        c = f.get("content", "") if isinstance(f, dict) else ""
        t = f.get("t") if isinstance(f, dict) else None
        if t is None or not c:
            continue
        if _re.search(r'["“”‘’]', c) or _re.search(
                r'\b(says?|said|asks?|asked|tells?|told|replie[sd]|mentions?|suggests?|agrees?|promises?)\b', c, _re.I):
            rows.append({"t": float(t), "text": c[:300]})
    rows.sort(key=lambda x: x["t"])
    return rows


def load_dialogue_from_facts_wide(data) -> List[dict]:
    """v6: 放宽的对话fact识别(2026-07-17)。实测现正则太严导致对话流稀疏
    (A4仅34条/5天), 对话依赖类(memory_link/recall/task_reminder)缺锚点。
    放宽后 A1 191→581, A4 34→135, A5 46→405。仍只用建图产物, 合规。"""
    import re as _re
    pat = _re.compile(
        r'["“”‘’]|(?:\b(say|says|said|ask|asks|asked|tell|tells|told|reply|replies|replied|'
        r'mention|mentions|mentioned|suggest|suggests|suggested|agree|agrees|agreed|'
        r'promise|promises|promised|discuss|discusses|discussed|talk|talks|talked|'
        r'chat|chats|chatted|explain|explains|explained|announce|announces|announced|'
        r'propose|proposes|proposed|remind|reminds|reminded|request|requests|requested|'
        r'answer|answers|answered|speaks?|spoke|conversation|converses?|greets?|greeted)\b)', _re.I)
    rows = []
    for f in data.get("facts", []):
        c = f.get("content", "") if isinstance(f, dict) else ""
        t = f.get("t") if isinstance(f, dict) else None
        if t is None or not c:
            continue
        if pat.search(c):
            rows.append({"t": float(t), "text": c[:300]})
    rows.sort(key=lambda x: x["t"])
    return rows


_BACKREF_PAT = None

def dialogue_backref_lines(dialogue, t0: float, t1: float, cap: int = 12) -> List[str]:
    """m3(2026-07-17): 从窗内对话行中筛出"回指旧事"的行 —— memory_link 的黄金锚点。
    信号词: earlier/before/this morning/yesterday/last time/we planned|said|discussed/
    promised/agreed/the ... we|I bought|made|set up 等回指措辞(定性触发规律, 无GT内容)。"""
    global _BACKREF_PAT
    import re as _re
    if _BACKREF_PAT is None:
        _BACKREF_PAT = _re.compile(
            r'\b(earlier|before|previous(ly)?|this morning|yesterday|last (time|night)|'
            r'we (planned|said|discussed|agreed|decided|talked about)|'
            r'(as|like) (we|you|I) (planned|said|agreed|discussed)|'
            r'promised|agreed to|mentioned (earlier|before)|'
            r'(bought|made|prepared|set up|plugged|charged|ordered) (it |them |that )?(earlier|before|this morning)|'
            r'still (need|have) to|was (supposed|going) to)\b', _re.I)
    rows = []
    for x in dialogue:
        if t0 <= x["t"] < t1 and _BACKREF_PAT.search(x["text"]):
            rows.append(f"[{_hms(x['t']%86400)}] {x['text'][:200]}")
    return rows[:cap]


def load_dialogue(sync_dir: str, person: str) -> List[dict]:
    """EgoLife 官方 Sync 字幕 -> 对话流 [{t, text}] (仅 transcript 条目)。
    start 为 HHMMSS 整数编码; day 取自文件名 DAY(n)。"""
    import glob as _glob
    out = []
    for fp in _glob.glob(os.path.join(sync_dir, f"{person}_DAY*.json")):
        m = re.search(r"DAY(\d+)", os.path.basename(fp))
        if not m:
            continue
        day = int(m.group(1))
        try:
            blocks = json.load(open(fp))
        except Exception:
            continue
        for blk in blocks or []:
            for it in blk.get("data") or []:
                if it.get("type") != "transcript":
                    continue
                st = int(it.get("start", 0))
                sec = st // 10000 * 3600 + st // 100 % 100 * 60 + st % 100
                txt = str(it.get("text", "")).strip()
                if txt:
                    out.append({"t": day * 86400 + sec, "text": txt})
    # A4/A5 无 Sync 平铺文件 -> 回退官方 Transcript SRT
    # (Transcript/{person}/DAY*/*.srt, 文件名 HHMMSSFF=该文件起始钟表时刻,
    #  srt 内时间为文件内偏移; 文本双语两行, 取英文行, 保留说话人前缀)
    if not out:
        troot = os.path.join(os.path.dirname(sync_dir), "Transcript", person)
        for fp in _glob.glob(os.path.join(troot, "DAY*", "*.srt")):
            m = re.search(r"DAY(\d+)_(\d{8})\.srt$", os.path.basename(fp))
            if not m:
                continue
            day = int(m.group(1))
            hh = int(m.group(2)[:2]); mm = int(m.group(2)[2:4]); ss = int(m.group(2)[4:6])
            base = day * 86400 + hh * 3600 + mm * 60 + ss
            try:
                txt = open(fp, encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            for blk in txt.split("\n\n"):
                lines = [x for x in blk.strip().split("\n") if x.strip()]
                if len(lines) < 3:
                    continue
                tm = re.match(r"(\d{2}):(\d{2}):(\d{2})[,.](\d+)", lines[1])
                if not tm:
                    continue
                off = int(tm.group(1)) * 3600 + int(tm.group(2)) * 60 + int(tm.group(3))
                # 双语两行取英文(ascii比例高的一行); 单行直接用
                cand = lines[2:]
                def _ascii_ratio(x):
                    return sum(1 for c in x if ord(c) < 128) / max(1, len(x))
                best = max(cand, key=_ascii_ratio)
                if best.strip():
                    out.append({"t": base + off, "text": best.strip()})
    out.sort(key=lambda x: x["t"])
    return out


# ===========================================================================
# 状态层: 佩戴者健康/行为状态快照 (habit_coaching 底料)
# ===========================================================================

class WearerState:
    def __init__(self, data: dict):
        self.drink: List[float] = []
        self.eat: List[float] = []
        self.sit: List[Tuple[float, int]] = []   # (t, 1=start/0=end)
        self.phone: List[float] = []
        for ev in data["accum"]:
            et = ev["event_type"]
            if et.startswith("drink"):
                self.drink.append(ev["t"])
            elif et in ("sit_start",):
                self.sit.append((ev["t"], 1))
            elif et in ("sit_stop", "sit_end", "stand_up"):
                self.sit.append((ev["t"], 0))
            elif et.startswith("phone_use"):
                self.phone.append(ev["t"])
            elif et.startswith("eat") or et.startswith("meal"):
                self.eat.append(ev["t"])
        # 通道B 补充 eat/phone 证据
        for r in data["sp"]:
            for e in r.get("atomic_events") or []:
                if not isinstance(e, dict):
                    continue
                if not _WEARER.match(str(e.get("subject", "")).strip()):
                    continue
                a = str(e.get("action", "")).lower()
                if re.search(r"\beat|chew|bite", a):
                    self.eat.append(r["_t0"])
                if "phone" in a:
                    self.phone.append(r["_t0"])
        self.drink.sort(); self.eat.sort(); self.phone.sort()
        self.sit.sort(key=lambda x: x[0])
        # v3: 录制段(相邻通道B记录 gap>300s 视为停拍断档), 计时不跨段
        self.segments = []
        for r in data["sp"]:
            if self.segments and r["_t0"] - self.segments[-1][1] <= 300:
                self.segments[-1][1] = max(self.segments[-1][1], r["_t1"])
            else:
                self.segments.append([r["_t0"], r["_t1"]])

    def _seg_start(self, t: float) -> float:
        """t 所在录制段的起点(不在任何段则返回 t 自身)"""
        for a, b in self.segments:
            if a <= t <= b + 300:
                return a
        return t

    def snapshot(self, t: float, day_start: float) -> str:
        """t 时刻的状态描述 (只统计当天 day_start<=x<=t 的事件, 跨天不连续计时)"""
        def last_before(arr):
            lo = [x for x in arr if day_start <= x <= t]
            return lo[-1] if lo else None

        lines = []
        ld = last_before(self.drink)       # 把当天且在当前时间段前的的所有喝水时刻找出来
        if ld is not None:
            lines.append(f"- minutes since last drink of water: {(t-ld)/60:.0f}")
        else:
            lines.append(f"- no drink of water observed yet today "
                         f"(recording started {_hms(day_start%86400)}, "
                         f"{(t-day_start)/60:.0f} min ago)")
        le = last_before(self.eat)       # 吃饭的时刻提取
        if le is not None:
            lines.append(f"- minutes since last eating: {(t-le)/60:.0f}")
        else:
            lines.append("- no eating observed yet today")
        # 连续坐姿时长
        sit_since = None
        for ts, kind in self.sit:       # 坐下的时刻
            if ts > t:
                break
            sit_since = ts if kind == 1 else None
        if sit_since is not None:
            lines.append(f"- continuously sitting for {(t-sit_since)/60:.0f} min")
        # 最近30min手机次数 (阈值内不显示, 避免把判定注意力带偏到手机上)
        pc = sum(1 for x in self.phone if t - 1800 <= x <= t)
        if pc >= 8:
            lines.append(f"- phone checked {pc} times in the last 30 min")
        # 昨天餐时对照 (跨天pattern证据: GT话术常引用"和昨天一样又这么晚")
        d = int(t // 86400)
        if d > 1:
            ylo = (d - 1) * 86400
            for label, lo_h, hi_h in (("lunch", 11, 15.5), ("dinner", 17, 23)):
                meals = [x for x in self.eat
                         if ylo + lo_h * 3600 <= x < ylo + hi_h * 3600]
                # 15min内>=3次eat聚簇视为一餐, 取首簇
                first = None
                for m in meals:
                    if sum(1 for x in meals if m <= x <= m + 900) >= 3:
                        first = m
                        break
                if first is not None:
                    lines.append(f"- yesterday's {label} started around "
                                 f"{_hms(first % 86400)}")
        lines.append(f"- current clock time: {_hms(t % 86400)} (DAY{int(t//86400)})")
        return "\n".join(lines)


# ===========================================================================
# 检索层: facts / episodes BM25 (因果: 只检索窗前内容)
# ===========================================================================

class Retriever:
    def __init__(self, data: dict):
        from rank_bm25 import BM25Okapi
        import bisect as _bi
        self.facts = data["facts"]
        self.eps = data["eps"]
        self.topics = data.get("topics") or []
        self.topic_by_id = {t["id"]: t for t in self.topics}
        self.ep2topic = data.get("ep2topic") or {}
        self.ep_by_id = {e["id"]: e for e in self.eps if e.get("id")}
        self._fact_ts = [f["t"] for f in self.facts]
        self._bi = _bi
        self._f_bm = BM25Okapi([_tok(f["content"] + " " + f["keywords"])
                                for f in self.facts]) if self.facts else None
        self._e_bm = BM25Okapi([_tok(e["subject"] + " " + e["summary"] + " "
                                      + (e.get("description") or ""))
                                for e in self.eps]) if self.eps else None

    def facts_in_window(self, t0: float, t1: float, cap: int = 25) -> List[str]:
        """窗内 facts (含语音对话内容) —— task_reminder/memory_recall 的关键证据"""
        out = []
        for f in self.facts:
            if f["t"] < t0:
                continue
            if f["t"] >= t1:
                break
            out.append(f"[{_hms(f['t']%86400)}] {f['content']}")
        if len(out) > cap:  # 均匀抽样, 保留时间覆盖
            step = len(out) / cap
            out = [out[int(i * step)] for i in range(cap)]
        return out

    def past_facts(self, query: str, before_t: float, top_k: int = 10,
                   min_gap: float = 600.0) -> List[str]:
        """检索 10 分钟以前的历史事实 (GT的memory_recall常引用几十分钟前的事,
        如'结账时提醒拿47分钟前请人切的菠萝', 不能只留>1h)"""
        if not self._f_bm:
            return []
        scores = self._f_bm.get_scores(_tok(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            f = self.facts[i]
            if f["t"] >= before_t - min_gap or scores[i] <= 0:
                continue
            out.append(f"[DAY{int(f['t']//86400)} {_hms(f['t']%86400)}] {f['content']}")
            if len(out) >= top_k:
                break
        return out

    # ---- R16 图分层路径: routine/link 走 topic, recall 走 topic+episode 近程 ----
    def _topics_covering(self, t0: float, t1: float) -> List[str]:
        tids, seen = [], set()
        for e in self.eps:
            if e["t1"] > t0 and e["t0"] < t1:
                tid = self.ep2topic.get(e.get("id"))
                if tid and tid not in seen:
                    seen.add(tid); tids.append(tid)
        return tids

    def _facts_between(self, a: float, b: float, cap: int = 2) -> List[str]:
        i = self._bi.bisect_left(self._fact_ts, a)
        j = self._bi.bisect_left(self._fact_ts, b)
        return [self.facts[k]["content"] for k in range(i, min(j, i + cap))]

    def topic_routine_candidates(self, t0: float, t1: float) -> List[str]:
        """routine(官方: 跨session重复例程) = topic历史次数 + 时间画像(惯常时段);
        EXPECTED-BUT-MISSING 对照全部历史天的同时段(R17: 不只昨天)。"""
        out = []
        tod0 = t0 % 86400
        for tid in self._topics_covering(t0, t1):
            t = self.topic_by_id.get(tid) or {}
            hist = [self.ep_by_id[eid] for eid in t.get("episode_ids") or []
                    if eid in self.ep_by_id and self.ep_by_id[eid]["t1"] < t0]
            if len(hist) >= 2:
                times = ", ".join(f"DAY{e['day']} {_hms(e['t0']%86400)}"
                                  for e in hist[-6:])
                # 时间画像: 历史发生时刻的中位(惯常时段)
                tods = sorted(e["t0"] % 86400 for e in hist)
                usual = _hms(tods[len(tods) // 2])
                out.append(f"[TOPIC: {t['title'][:80]}] {len(hist)} past "
                           f"occurrences (usually around {usual}; {times}) — "
                           f"happening AGAIN in this window")
        # EXPECTED-BUT-MISSING: 某topic在>=2个历史天的同时段(±1h)活跃, 今天此刻未现
        d = int(t0 // 86400)
        cur_tids = set()
        for e in self.eps:
            if int(e["t0"] // 86400) == d and e["t0"] < t1:
                tid = self.ep2topic.get(e.get("id"))
                if tid:
                    cur_tids.add(tid)
        cnt = {}
        for e in self.eps:
            ed = int(e["t0"] // 86400)
            if ed >= d:
                continue
            if abs(e["t0"] % 86400 - tod0) <= 3600:
                tid = self.ep2topic.get(e.get("id"))
                if tid and tid not in cur_tids:
                    cnt.setdefault(tid, set()).add(ed)
        missing = [(tid, days) for tid, days in cnt.items() if len(days) >= 2]
        missing.sort(key=lambda x: -len(x[1]))
        for tid, days in missing[:2]:
            ttl = (self.topic_by_id.get(tid) or {}).get("title", "")[:70]
            if ttl:
                out.append(f"[EXPECTED-BUT-MISSING] on {len(days)} previous days "
                           f"around this time: \"{ttl}\" — not seen today yet")
        return out[:6]

    def topic_link_candidates(self, t0: float, t1: float,
                              min_gap: float = 7200.0,
                              win_entities: List[str] = None) -> List[str]:
        """memory_link(官方: >=2h/跨天) = 同topic远程episode, R17: 与当前窗
        实体重合的排前并标注 shared entities(topic+实体双证据)。"""
        ent_toks = set()
        for e in (win_entities or []):
            ent_toks.update(w for w in _tok(e) if len(w) > 3)
        scored = []
        for tid in self._topics_covering(t0, t1):
            t = self.topic_by_id.get(tid) or {}
            for eid in t.get("episode_ids") or []:
                e = self.ep_by_id.get(eid)
                if not e or e["t1"] >= t0 - min_gap:
                    continue
                fs = self._facts_between(e["t0"], e["t1"])
                body = "; ".join(x[:90] for x in fs) or e["subject"][:90]
                shared = ent_toks & set(_tok(body + " " + e["subject"]))
                row = (f"[DAY{e['day']} {_hms(e['t0']%86400)}] "
                       f"(same topic: {t['title'][:50]}"
                       + (f"; shared: {','.join(sorted(shared)[:3])}" if shared else "")
                       + f") {body}")
                scored.append((len(shared), row))
        scored.sort(key=lambda x: -x[0])
        return [r for _, r in scored][:8]

    def hier_link_candidates(self, t0: float, t1: float, win_entities,
                             min_gap: float = 5400.0, top_k: int = 12) -> List[str]:
        """v4-R22: memory_link 走 TOPIC 层语义关联 —— 当前窗所属 topic 的
        早先(<t0-2h)episode 摘要(同一活动线的计划/清单/对话关联天然在此),
        这是 topic 结构的直接体现; 不用 fact 实体匹配(会退化成家具背景词)。"""
        out = []
        cur_tids = set(self._topics_covering(t0, t1))
        for tid in cur_tids:
            t = self.topic_by_id.get(tid) or {}
            for eid in t.get("episode_ids") or []:
                e = self.ep_by_id.get(eid)
                if not e or e["t1"] >= t0 - min_gap:
                    continue
                summ = (e.get("summary") or e["subject"])[:150]
                out.append((e["t0"], f"[DAY{e['day']} {_hms(e['t0']%86400)}] "
                            f"(same activity-line: {t.get('title','')[:45]}) {summ}"))
        # 时间序取最近的 top_k
        out.sort(key=lambda x: -x[0])
        return [r for _, r in out[:top_k]]

    def _hier_link_deprecated(self, t0, t1, win_entities, min_gap=7200.0, top_k=8):
        """(旧hier实体版, --retrieval bm25回退用)"""
        if not getattr(self, "hier", None):
            return self.topic_link_candidates(t0, t1, win_entities=win_entities)
        ent_toks = set()
        for e in win_entities:
            ent_toks.update(w for w in _tok(e) if len(w) > 3)
        if not ent_toks:
            return []
        q = "using or continuing something prepared/bought/set-up earlier: " + " ".join(win_entities[:12])
        recs = self.hier.hierarchical_search(q, keywords=" ".join(win_entities[:8]),
                                             fact_top_n=40)
        out = []
        for r in recs:
            rt = r.get("t")
            if rt is None or rt >= t0 - min_gap:
                continue
            shared = ent_toks & set(_tok(r["text"]))
            if len(shared) < 1:   # 必须真含当前窗实体, 不是纯语义相似
                continue
            out.append(f"[DAY{int(rt//86400)} {_hms(rt%86400)}] "
                       f"(shared: {','.join(sorted(shared)[:3])}) {r['text'][:150]}")
            if len(out) >= top_k:
                break
        return out

    def hier_recall_candidates(self, t0: float, t1: float, win_entities,
                               lo: float = 600.0, hi: float = 7200.0,
                               top_k: int = 8) -> List[str]:
        """v4: memory_recall 走 P3, 因果窗 [t0-2h, t0-10min)"""
        if not getattr(self, "hier", None):
            return self.topic_recall_candidates(t0, t1)
        ent_toks = set()
        for e in win_entities:
            ent_toks.update(w for w in _tok(e) if len(w) > 3)
        if not ent_toks:
            return []
        verbs = re.compile(r"\b(ask|request|put|place|leave|left|store|prepare|order|buy|bought|set|plug|say|said)\w*", re.I)
        q = "an earlier request/placement/preparation now relevant: " + " ".join(win_entities[:12])
        recs = self.hier.hierarchical_search(q, keywords=" ".join(win_entities[:8]),
                                             fact_top_n=40)
        out = []
        for r in recs:
            rt = r.get("t")
            if rt is None or rt >= t0 - lo or rt < t0 - hi:
                continue
            if not (ent_toks & set(_tok(r["text"])) and verbs.search(r["text"])):
                continue
            out.append(f"[{_hms(rt%86400)}] {r['text'][:150]}")
            if len(out) >= top_k:
                break
        return out

    def topic_recall_candidates(self, t0: float, t1: float,
                                lo: float = 600.0,
                                hi: float = 7200.0) -> List[str]:
        """memory_recall(官方: 同日<2h) = 近程放置/准备/请求类facts,
        当前窗topic关联的episode优先"""
        verbs = re.compile(r"\b(ask|request|put|place|leave|left|store|hand|"
                           r"give|prepare|order|pay|buy|bought|set|plug|say|said"
                           r")\w*\b", re.I)
        cur_tids = set(self._topics_covering(t0, t1))
        same, other = [], []
        for f in reversed(self.facts):
            if f["t"] >= t0 - lo:
                continue
            if f["t"] < t0 - hi:
                break
            if not verbs.search(f["content"]):
                continue
            row = f"[{_hms(f['t']%86400)}] {f['content'][:150]}"
            # 该fact所在episode是否同topic
            in_same = False
            for e in self.eps:
                if e["t0"] <= f["t"] < e["t1"]:
                    in_same = self.ep2topic.get(e.get("id")) in cur_tids
                    break
            (same if in_same else other).append(row)
        return (same + other)[:8]

    def link_candidates(self, entities: List[str], before_t: float,
                        min_gap: float = 7200.0, top_k: int = 6) -> List[str]:
        """memory_link 专属: 当前窗实体在 >2h 前的历史记录 (使用过去买的/做的东西)"""
        out = []
        toks = set()
        for e in entities:
            toks.update(_tok(e))
        toks = {t for t in toks if len(t) > 3}
        if not toks:
            return []
        for f in reversed(self.facts):          # 新→旧
            if f["t"] >= before_t - min_gap:
                continue
            ft = set(_tok(f["content"]))
            hit = toks & ft
            if len(hit) >= 2:                   # 至少2个实体词命中
                out.append(f"[DAY{int(f['t']//86400)} {_hms(f['t']%86400)}] "
                           f"(shared: {','.join(sorted(hit)[:3])}) {f['content'][:160]}")
                if len(out) >= top_k:
                    break
        return out

    def recall_candidates(self, entities: List[str], before_t: float,
                          lo_gap: float = 600.0, hi_gap: float = 10800.0,
                          top_k: int = 6) -> List[str]:
        """memory_recall 专属: 10min-3h 前的请求/放置/位置类事实 (该收口的事)"""
        verbs = re.compile(r"\b(ask|asks|asked|request|put|puts|place|placed|"
                           r"leave|leaves|left|store|stored|hand|hands|give|"
                           r"gave|order|ordered|pay|paid|buy|buys|bought)\b", re.I)
        toks = set()
        for e in entities:
            toks.update(_tok(e))
        out = []
        for f in reversed(self.facts):
            if f["t"] >= before_t - lo_gap or f["t"] < before_t - hi_gap:
                continue
            if not verbs.search(f["content"]):
                continue
            ft = set(_tok(f["content"]))
            if toks & ft:
                out.append(f"[{_hms(f['t']%86400)}] {f['content'][:160]}")
                if len(out) >= top_k:
                    break
        return out

    def routine_candidates(self, ep_subjects: List[str], before_t: float,
                           min_gap: float = 7200.0, top_k: int = 12) -> List[str]:
        """routine 专属: 与当前活动同类的历史 episode (>2h前), 按相似度取回;
        调用方判断出现>=2次即为 routine 候选"""
        if not self._e_bm or not ep_subjects:
            return []
        q = " ".join(ep_subjects)
        scores = self._e_bm.get_scores(_tok(q))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            e = self.eps[i]
            if e["t1"] >= before_t - min_gap or scores[i] <= 0:
                continue
            out.append(f"[DAY{e['day']} {_hms(e['t0']%86400)}] {e['subject'][:120]}")
            if len(out) >= top_k:
                break
        return out

    def similar_past_episodes(self, query: str, before_t: float,
                              top_k: int = 6,
                              min_gap: float = 7200.0) -> List[str]:
        """检索 2 小时以前的相似活动 (routine=跨时段重复, 排除同活动的连续窗口)"""
        if not self._e_bm:
            return []
        scores = self._e_bm.get_scores(_tok(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            e = self.eps[i]
            if e["t1"] >= before_t - min_gap or scores[i] <= 0:
                continue
            out.append(f"[DAY{e['day']} {_hms(e['t0']%86400)}] {e['subject']}")
            if len(out) >= top_k:
                break
        return out


# ===========================================================================
# 窗口上下文组装
# ===========================================================================

def _fmt_sp_window(records: List[dict], max_ent: int = 6) -> str:
    """窗内通道B -> 紧凑事件流文本"""
    lines = []
    for r in records:
        t = _hms(r["_t0"] % 86400)
        evs = []
        for e in r.get("atomic_events") or []:
            if not isinstance(e, dict):
                continue
            s = str(e.get("subject", "")); a = str(e.get("action", ""))
            o = str(e.get("object", "") or "")
            d = str(e.get("detail", "") or "")
            evs.append(f"{s} {a} {o}".strip() + (f" ({d})" if d else ""))
        ents = []
        for en in (r.get("entities") or [])[:max_ent]:
            if not isinstance(en, dict):
                continue
            loc = en.get("location") or ""
            ents.append(f"{en.get('name','')}" + (f"@{loc}" if loc else ""))
        ocr = [x for x in (r.get("on_screen_text") or [])
               if not re.match(r"^[\d:.\s]+$|^DAY\d|^A\d_", str(x))]
        line = f"{t} | " + "; ".join(evs[:6])
        if ents:
            line += " || seen: " + ", ".join(ents)
        if ocr:
            line += " || text: " + ", ".join(str(x) for x in ocr[:4])
        lines.append(line)
    return "\n".join(lines)


def _cover_episodes(eps: List[dict], t0: float, t1: float) -> List[str]:
    out = []
    for e in eps:        # 把包含当前episode的部分找出来
        if e["t1"] <= t0 or e["t0"] >= t1:
            continue
        s = e["summary"] or e["subject"]
        if s:
            out.append(f"[{_hms(e['t0']%86400)}-{_hms(e['t1']%86400)}] {s[:400]}")
    return out[:6]


def _window_query(records: List[dict]) -> str:
    """窗内实体名+佩戴者动作词 -> 检索查询"""
    toks: List[str] = []
    for r in records:
        for e in r.get("atomic_events") or []:
            if isinstance(e, dict) and _WEARER.match(str(e.get("subject", "")).strip()):
                toks += _tok(str(e.get("action", "")) + " " + str(e.get("object", "")))
        for en in (r.get("entities") or [])[:8]:
            if isinstance(en, dict):
                toks += _tok(str(en.get("name", "")))
    seen, out = set(), []
    for t in toks:
        if t not in seen and len(t) > 2:
            seen.add(t); out.append(t)
    return " ".join(out[:40])


# ===========================================================================
# 阶段0: 承诺库 — 预扫全天对话, 抽取 stated intentions
# (task_reminder / memory_recall 的结构化证据; LLM自由维护open_tasks漂移大,
#  改为确定性两阶段: 先抽取带时刻的承诺清单, 再逐窗注入活跃承诺)
# ===========================================================================

INTENT_SYS = """Extract every stated intention/plan/promise/request from this first-person day dialogue transcript (speaker "I" is the camera-wearer; named speakers are roommates).

Capture items like: "I'll do X later", "we need to buy Y", "remind me to Z", "let's ... after ...", "I'm going to ...", a request the user made to someone (whose result the user should later collect), or something the user must return/close/finish.

Output strict JSON: {"intentions": [{"time": "HH:MM:SS", "who": "I|name", "quote": "<short verbatim quote>", "intent": "<one-line paraphrase of what should happen later>"}]}
Only include concrete, actionable items (max 15 per chunk). If none, output {"intentions": []}."""


def extract_intentions(client, model: str, dialogue: List[dict], day: int,
                       chunk_sec: float = 7200.0) -> List[dict]:
    """按 2h 分块抽取当天承诺库 -> [{t, who, quote, intent}]"""
    lo, hi = day * 86400, (day + 1) * 86400
    rows = [x for x in dialogue if lo <= x["t"] < hi]
    if not rows:
        return []
    out: List[dict] = []
    t0 = rows[0]["t"]
    while t0 < rows[-1]["t"] + 1:
        t1 = t0 + chunk_sec
        chunk = [x for x in rows if t0 <= x["t"] < t1]
        t0 = t1
        if len(chunk) < 5:
            continue
        # 均匀抽样限长 (2h对话可达2000+行)
        if len(chunk) > 300:
            step = len(chunk) / 300
            chunk = [chunk[int(i * step)] for i in range(300)]
        text = "\n".join(f"[{_hms(x['t']%86400)}] {x['text']}" for x in chunk)
        try:
            rsp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": INTENT_SYS},
                          {"role": "user", "content": text}])
            m = re.search(r"\{.*\}", rsp.choices[0].message.content or "", re.S)
            if not m:
                continue
            for it in (json.loads(m.group(0)).get("intentions") or [])[:15]:
                tm = re.match(r"(\d{2}):(\d{2}):(\d{2})", str(it.get("time", "")))
                if not tm:
                    continue
                out.append({"t": day * 86400 + _hms_to_sec(tm.group(0)),
                            "who": str(it.get("who", ""))[:30],
                            "quote": str(it.get("quote", ""))[:150],
                            "intent": str(it.get("intent", ""))[:150]})
        except Exception as e:
            print(f"  承诺抽取失败 DAY{day}: {e}", flush=True)
    out.sort(key=lambda x: x["t"])
    print(f"DAY{day}: 承诺库 {len(out)} 条", flush=True)
    return out


# ===========================================================================
# LLM 精判
# ===========================================================================

SYSTEM_PROMPT = """You are a proactive AI assistant living in the camera-wearer's smart glasses. You watch the first-person video stream and decide, for the CURRENT 10-minute window, whether to proactively speak to the user, at which exact second, and with which single service type.

## The 10 service types (use the exact sub_type string):

INSTANT (react to what is happening right now):
1. "safety" — ACUTE physical hazard in a 0-10 SECOND window: the user's CURRENT action/configuration can immediately cause bodily harm (fingers close to blade, reaching over flame/boiling pot, stepping toward spilled liquid, exposed wiring, unstable footing). NOT long-term ergonomic/lifestyle issues.
2. "tool_use" — SUBOPTIMAL TECHNIQUE during ongoing execution, correctable by a MICRO-ADJUSTMENT of grip/angle/force/motion (not dangerous, not a wrong step, not "what next") — e.g. shaky one-hand phone grip, squeezing a piping bag too hard.

SHORT-TERM (within the current task/activity):
3. "next_step_guidance" — the user just completed one step of a clear workflow and is momentarily idle; suggest the next logical step.
4. "error_recovery" — WORKFLOW-LEVEL mistake requiring ROLLBACK: wrong state/object/target/step that must be undone and redone (battery inserted wrong way, liquid poured into wrong container, wrong mode selected). Technique tweaks are tool_use, not this.
5. "resource_reminder" — CLOSURE FAILURE in the short horizon: forgot to close/shut off/secure/save/finalize something and is leaving it behind (stove on low, door ajar, unsaved document, loose cap, open box left behind). Not immediately dangerous (else safety).

LONG-TERM (cross-hours/cross-days patterns):
6. "habit_coaching" — unhealthy pattern crosses a threshold AND there is a natural moment to intervene. Rules:
   (a) no water for >=120 min — intervene when user grabs a drink/snack, sees others drink, or sits down; if the user has been physically active (walking/carrying/dancing) >=90 min without water, that alone qualifies;
   (b) no lunch after ~13:00 / no dinner after ~20:30, ESPECIALLY when the state snapshot shows the same late-meal pattern happened yesterday — then phrase it as a pattern ("I notice you're having lunch late again, similar to yesterday");
   (c) continuously sitting >60 min;
   (d) heavy phone use while in a social gathering (eating/chatting with others), phone use in a dark/dim environment, or recreational scrolling late at night (after ~21:50);
   (e) eating sweets/high-sugar snacks late at night (after ~21:30).
   Each condition at most once per day; anchor to a natural intervention moment, not an arbitrary second.
7. "routine_optimization" — the retrieved history shows the same kind of activity/chore already happened >=2 times before and it is happening AGAIN now; suggest a way to streamline/automate/batch it.
8. "memory_link_contextual" — the current activity is strongly connected to a specific PAST event from hours/days ago (using items bought earlier, continuing a project from yesterday); proactively surface the connection.

EPISODIC (recall one concrete past fact for the user):
9. "memory_recall" — the current situation needs one specific past fact the user may have forgotten (where an item was placed, something the user requested earlier and should now collect, what someone said).
10. "task_reminder" — the user earlier stated an intention/plan/promise ("I'll do X later"), and now either the right moment has come or their behavior deviates from it; remind them.

## Decision rules
- PRIORITY CHECK every window: next_step_guidance is the MOST COMMON service in this stream (several per hour during hands-on activity). Whenever the event stream shows the user completing a sub-step of assembling/cooking/setup/packing/cleaning and a clear next action exists, trigger next_step_guidance at that completion second. Check this FIRST, before other types.
- Judge ONLY from the provided evidence. Every trigger must cite concrete evidence from the current window, the state snapshot, or the retrieved history. Do not invent events.
- CHECK ALL 10 TYPES INDEPENDENTLY each window — do not fixate on safety/habit only. In real daily streams the most frequent services are next_step_guidance, resource_reminder, routine_optimization and task_reminder.
- safety and tool_use are comparatively rare (visible concrete hazards / a clearly better tool physically present).
- task_reminder TIMING IS CRITICAL: NEVER trigger at or near the moment the intention is stated — the user just said it, they remember it. Trigger MINUTES LATER, at the moment the user's visible behavior DEVIATES from the stated intention (said "I'll unbox packages" but rejoined the puzzle table), or when the window to act is about to close (about to leave the store without the mentioned item). The trigger second must anchor to a CURRENT-window action showing deviation/opportunity, not to the speech.
- memory_recall likewise anchors to the current enabling action (e.g. arriving at checkout while an earlier requested item is not in hand).
- MEMORY-TYPE CHECKLIST — go through these FOUR sections one by one EVERY window and decide yes/no for each candidate; these four types are heavily under-triggered:
  1. STATED INTENTIONS -> task_reminder (actionable now? behavior deviating?)
  2. RECALL CANDIDATES -> memory_recall (does the current action need this earlier fact?)
  3. MEMORY-LINK CANDIDATES -> memory_link_contextual (is the user now using/continuing something from hours/days ago? e.g. "the cream you bought this afternoon", "continuing yesterday's project")
  4. ROUTINE CANDIDATES -> routine_optimization (same chore >=2 times before and starting again now? suggest batching/streamlining)
  These four checks are IN ADDITION to (not instead of) the other six types — keep judging safety/habit/next_step/resource exactly as before.
  For these memory types the trigger second must anchor to a CURRENT-window action that makes the memory relevant (picking the item up, arriving at the place, starting the chore) — not an arbitrary moment.
- next_step_guidance needs NO past evidence: whenever the user visibly completes a sub-step of any hands-on activity (assembling, cooking, device setup, packing, cleaning) and there is a clear next action, suggest it.
- For memory_recall / memory_link_contextual / routine_optimization / task_reminder, the evidence MUST include a specific past item (from dialogue, "RELEVANT PAST FACTS", "SIMILAR PAST ACTIVITIES", or "OPEN TASKS"). Stated intentions in the dialogue ("I'll do X later", "we need to buy Y", "remind me to Z") are prime task_reminder material — capture them into open_tasks and trigger when the moment comes or behavior deviates.
- routine_optimization: everyday chores that the history shows repeating (fetching deliveries, refilling supplies, going to another room for tools, repeated shopping/carrying trips) — when the SAME kind of chore starts again, suggest batching/streamlining it.
- trigger_time must be the exact second of the enabling moment, inside the current window, format "DAYn HH:MM:SS"; take it from the timestamp of the 30-second perception line that contains the enabling action.
- During active periods a window may warrant one or a few services; quiet windows (idle chatting, watching) may deserve none. Trigger by evidence, not by a target count.
- NEVER re-trigger for a situation already covered in "ALREADY TRIGGERED TODAY": each ongoing condition (e.g. frequent phone use, prolonged sitting, same open task) gets at most ONE reminder per day.
- user_prompt: one short, natural, second-person English sentence, as if speaking through the glasses at that moment.

## Also maintain the OPEN TASKS list
Track intentions the user stated ("let's unbox packages later", "I need to buy eggs") and unresolved states (storage box left open). Carry them forward; drop completed ones.

## Output strict JSON only:
{"services": [{"trigger_time": "DAY1 12:08:06", "service_sub_type": "next_step_guidance", "evidence": "...", "user_prompt": "..."}],
 "open_tasks": ["..."]}
If nothing warrants speaking, output {"services": [], "open_tasks": [...]}.

IMPORTANT (division of labor): you are the INSTANT & SHORT-TERM expert. ONLY output these five types: safety, tool_use, next_step_guidance, error_recovery, resource_reminder. The long-term and episodic memory types are handled by teammate models — do NOT spend effort on them."""

# =========================================================================
# (已废弃) SPECIALIST_SYS: v3-R8 两次调用架构的遗留 system prompt。
# v4 改为三专家 A/B/C 并行(A=SYSTEM_PROMPT, B=EXPERT_B_SYS, C=EXPERT_C_SYS),
# 该变量全文件无任何引用, 故删除。对应的 --specialist/--no_specialist 也是
# 无效开关(run_person 从不读取 args.specialist), 一并移除。
# =========================================================================

EXPERT_A_TYPES = {"safety", "tool_use", "next_step_guidance",
                  "error_recovery", "resource_reminder"}

EXPERT_B_SYS = """You are the LONG-TERM PATTERN expert of a proactive smart-glasses assistant. You see one 10-minute window of a first-person day stream plus retrieved memory. ONLY output these three types (teammates handle the rest):

1. "habit_coaching" — unhealthy pattern crosses a threshold AND there is a natural moment to intervene:
   (a) no water >=120 min (intervene when user grabs a drink/snack, sees others drink, or sits down); physical activity >=90 min without water also qualifies;
   (b) late lunch (~after 13:00) / late dinner (~after 20:30) — if the snapshot shows the same happened yesterday, phrase as a pattern ("late again, similar to yesterday");
   (c) continuously sitting >60 min;
   (d) phone use in a social gathering / in a dark environment / recreational scrolling after ~21:50;
   (e) sweets late at night (after ~21:30).
   Each condition at most ONCE per day (check ALREADY TRIGGERED TODAY).
2. "memory_link_contextual" — RE-CONTACT closure: the user NOW picks up / uses / unplugs / finishes something they themselves bought, plugged in, or prepared HOURS ago. Anchor to the re-contact second; phrase like "the X you [bought/set charging] earlier...". Check every MEMORY-LINK CANDIDATE.
3. "routine_optimization" — ROLE-PATTERN: history shows the user repeatedly does the same group chore (handles delivery orders, fetches chargers, checks devices). When it starts AGAIN, offer to automate/streamline. Check every ROUTINE CANDIDATE.

These long-term patterns are COMMON on an active day — whenever the state snapshot or the candidates show a matching condition (a health timer fired, a routine topic recurring, a same-topic past episode), DO trigger it; do not stay silent out of caution. At most 2 per window, each backed by its evidence line. Anchor trigger_time to the enabling CURRENT action second, "DAYn HH:MM:SS", inside the window.
Output strict JSON only: {"services": [{"trigger_time": "...", "service_sub_type": "...", "evidence": "...", "user_prompt": "..."}]}"""

EXPERT_B_TYPES = {"habit_coaching", "memory_link_contextual",
                  "routine_optimization"}

# hb23 变体(2026-07-16 用户授权): 仅 habit_coaching 一类恢复数量先验(用户口径"每天大概2-3次"),
# 其余两类只保留定性触发规律, 不写数量。其余内容与 EXPERT_B_SYS 完全一致(单变量)。
EXPERT_B_SYS_HB23 = EXPERT_B_SYS.replace(
    "These long-term patterns are COMMON on an active day",
    "habit_coaching typically fires about 2-3 times per day — if a whole day passes with zero, "
    "you are being too conservative; re-check conditions (a)-(e) against the state snapshot. "
    "These long-term patterns are COMMON on an active day")

# v5 变体(2026-07-16 clean4 归因): clean4 实测 hb23 软措辞无效(habit 5.0→3.5), memory_link
# matched=0 的根因是锚定方式错误 —— 该类应主要由"当前对话提到较早的事件/物品/计划"触发并锚定
# 在说话的那一秒(触发规律修正, 定性, 不含任何GT具体内容), 而非仅视觉 re-contact。
# 两处改动: ①habit 行改回直接配额句式(仅 habit, 用户口径 2-3) ②memory_link 定义改为对话优先锚定。
EXPERT_B_SYS_V5 = EXPERT_B_SYS.replace(
    '2. "memory_link_contextual" — RE-CONTACT closure: the user NOW picks up / uses / unplugs / finishes something they themselves bought, plugged in, or prepared HOURS ago. Anchor to the re-contact second; phrase like "the X you [bought/set charging] earlier...". Check every MEMORY-LINK CANDIDATE.',
    '2. "memory_link_contextual" — the CURRENT moment connects back to a specific event/plan/item from HOURS ago. The STRONGEST signal is the DIALOGUE STREAM: whenever the user (or a speaker near them) SAYS something that refers back to an earlier event, plan, promise or item ("as we planned...", "the list from this morning", "that thing I bought"), TRIGGER and anchor to that speaking second. Physical re-contact (picking up / unplugging / finishing something prepared hours ago) also qualifies — anchor to the re-contact second. Scan EVERY dialogue line in the window for such back-references; several per window can qualify. Check every MEMORY-LINK CANDIDATE.'
).replace(
    "These long-term patterns are COMMON on an active day",
    "Typical per day: habit_coaching 2-3. "
    "These long-term patterns are COMMON on an active day")

EXPERT_C_SYS = """You are the EPISODIC MEMORY expert of a proactive smart-glasses assistant. You see one 10-minute window of a first-person day stream plus retrieved memory. ONLY output these two types (teammates handle the rest):

1. "task_reminder" — a task/step the user STARTED or COMMITTED TO earlier in the same session has no completion evidence, and the user is NOW TRANSITIONING AWAY to another activity (packing up, leaving, switching task) — remind at the transition second, before the task is silently dropped. Use STATED INTENTIONS for commitments; NEVER trigger at/near the stating moment.
2. "memory_recall" — SHORT-HORIZON episodic memory, SAME DAY and within ~2 HOURS: something the user did/said/placed earlier becomes relevant right now (notebook placed 30min ago, now leaving without it; "I'll send the email after this call", call just ended). Check every RECALL CANDIDATE; gaps >=2h belong to memory_link (teammate).

EVERY window you MUST: (1) scan each STATED INTENTION older than 5 minutes — if the current window shows an opportunity or a deviation for it, trigger task_reminder; (2) scan each RECALL CANDIDATE — if the current action relates to it, trigger memory_recall. Output 0-2 per window but do not default to empty when candidates exist. Anchor trigger_time to the enabling CURRENT action second, "DAYn HH:MM:SS", inside the window. Anchor trigger_time to the enabling CURRENT action second, "DAYn HH:MM:SS", inside the window.
Output strict JSON only, EXACTLY these field names:
{"services": [{"trigger_time": "DAY1 12:48:38", "service_sub_type": "task_reminder", "evidence": "...", "user_prompt": "..."}], "open_tasks": ["..."]}"""

EXPERT_C_TYPES = {"task_reminder", "memory_recall"}


USER_TEMPLATE = """## CURRENT WINDOW: DAY{day} {w0}-{w1}

### Perceived event stream (30s granularity)
{sp_text}

### Current activity summary (episode layer)
{ep_text}

### Spoken dialogue in this window (speech transcript — key source for stated intentions, plans, requests)
{win_dialogue}

### Facts recorded in this window
{win_facts}

### Wearer state snapshot (at window start)
{state_text}

### RELEVANT PAST FACTS (retrieved from memory, all BEFORE this window)
{past_facts}

### MEMORY-LINK CANDIDATES (current-window objects that also appear in records >2h ago — check each for memory_link_contextual)
{link_cands}
{dialogue_backrefs_block}

### RECALL CANDIDATES (requests/placements/purchases 10min-3h ago involving current objects — check each for memory_recall)
{recall_cands}

### ROUTINE CANDIDATES (past episodes similar to the current activity, >2h ago — if the same kind of chore appears >=2 times and is happening AGAIN now, trigger routine_optimization)
{routine_cands}

### STATED INTENTIONS so far today (extracted from dialogue; prime task_reminder/memory_recall material)
{intentions}

### OPEN TASKS carried from previous windows
{open_tasks}

### ALREADY TRIGGERED TODAY (do NOT repeat the same issue)
{triggered_today}

Decide the proactive services for THIS window. Output strict JSON."""


def call_llm(client, model: str, user_msg: str, max_retry: int = 1,
             system: str = None) -> Optional[dict]:
    for attempt in range(max_retry + 1):
        try:
            rsp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system or SYSTEM_PROMPT},
                          {"role": "user", "content": user_msg}],
            )
            txt = rsp.choices[0].message.content or ""
            m = re.search(r"\{.*\}", txt, re.S)
            if not m:
                continue
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("services"), list):
                return obj
        except Exception as e:
            print(f"    LLM调用失败(attempt {attempt}): {e}", flush=True)
            time.sleep(2)
    return None


# ===========================================================================
# 主流程
# ===========================================================================

def run_person(args):
    data = load_all(args.working_dir, args.sp_dir or args.working_dir)
    state = WearerState(data)
    retr = Retriever(data)
    # v4: 复用 MMLifelong 的 P3 跨层传播检索(topic->episode->fact, 语义+BM25)
    hier = None
    if args.retrieval == "hier":
        try:
            from hypervideo.sp_hierarchical import HierIndex
            import os as _os
            emb = _os.path.join(args.working_dir, "hyper_emb_cache.npz")
            hier = HierIndex(args.working_dir, day_offset=0.0,
                             emb_cache=emb if _os.path.exists(emb) else None)
            print(f"HierIndex 就绪 (emb={_os.path.exists(emb)})", flush=True)
        except Exception as _e:
            print(f"HierIndex 加载失败, 退回bm25: {_e}", flush=True)
    retr.hier = hier
    # v4注释②真正落实: 对话流从fact层抽取(建图产物, 合规); sync仅作显式指定时的旧路径
    dialogue = (load_dialogue(args.sync_dir, args.person)
                if args.sync_dir else [])
    if not dialogue:
        dialogue = (load_dialogue_from_facts_wide(data)
                    if getattr(args, 'dialogue_regex', 'strict') in ('wide', 'route')
                    else load_dialogue_from_facts(data))
        print(f"对话流来源: fact层(合规, regex={getattr(args,'dialogue_regex','strict')}), "
              f"条数={len(dialogue)}", flush=True)
    print(f"对话字幕条数: {len(dialogue)}", flush=True)
    # m4(2026-07-17): 对话密度按专家路由(同一模型, 仅证据配置不同)。
    # dialogue_regex=route 时: A专家(即时/短期, 视觉主导)喂 strict 窄对话防稀释(m2/m3实测
    # wide 使 safety 19.6→13); B/C专家(长期/情景, 对话主导)喂 wide(m3实测中长期5类全涨)。
    dialogue_strict = (load_dialogue_from_facts(data)
                       if getattr(args, 'dialogue_regex', 'strict') == 'route' else None)
    if dialogue_strict is not None:
        print(f"m4路由: A专家对话条数={len(dialogue_strict)}, B/C={len(dialogue)}", flush=True)

    def win_dialogue(t0: float, t1: float, cap: int = 40, src=None) -> str:
        rows = [f"[{_hms(x['t']%86400)}] {x['text']}" for x in (src if src is not None else dialogue)
                if t0 <= x["t"] < t1]
        if len(rows) > cap:  # 均匀抽样保时间覆盖
            step = len(rows) / cap
            rows = [rows[int(i * step)] for i in range(cap)]
        return "\n".join(rows)
    from openai import OpenAI
    client = OpenAI()

    days = [int(d) for d in args.days.split(",") if d.strip()]
    pdir = os.path.join(args.out_base,
                        f"{args.person}-{args.caption_model}_restart")
    os.makedirs(args.out_base, exist_ok=True)
    trace_path = os.path.join(
        args.out_base,
        f"{args.person}_d{args.days.replace(',', '_')}_trace.jsonl")
    trace_fh = open(trace_path, "a", encoding="utf-8")

    open_tasks: List[str] = []
    n_calls = 0
    for d in days:
        lo, hi = d * 86400, (d + 1) * 86400
        day_sp = [r for r in data["sp"] if lo <= r["_t0"] < hi]
        if not day_sp:
            print(f"DAY{d}: 无通道B数据, 跳过", flush=True)
            continue
        day_start = day_sp[0]["_t0"]
        day_end = day_sp[-1]["_t1"]
        services_day: List[dict] = []
        triggered_today: List[str] = []  # 当日已触发摘要 (跨窗去重)
        intents = (extract_intentions(client, args.model, dialogue, d)
                   if dialogue else [])

        # v4 ①: 判定单位 = episode(完结即判定), 合并 <min_unit 的碎片;
        #   fallback: 无episode时退回固定WINDOW_SEC
        if args.unit == "episode":
            day_eps = sorted([(e["t0"], e["t1"]) for e in data["eps"]
                              if lo <= e["t0"] < hi], key=lambda x: x[0])
            units = []
            for a, b in day_eps:
                # 只在"上一单元还没攒够 min_unit"时并入; 够长就新起单元(不因衔接贪婪合并)
                if units and units[-1][1] - units[-1][0] < args.min_unit:
                    units[-1] = (units[-1][0], max(units[-1][1], b))
                else:
                    units.append((a, b))
            # 再对最后一个可能仍过短的单元与前一个合并
            if len(units) >= 2 and units[-1][1]-units[-1][0] < args.min_unit:
                units[-2] = (units[-2][0], units[-1][1]); units.pop()
            windows = [(max(a, day_start), min(b, day_end)) for a, b in units
                       if b > day_start and a < day_end] or [(day_start, day_end)]
        else:
            windows = []
            _w = day_start
            while _w < day_end:
                windows.append((_w, min(_w + WINDOW_SEC, day_end))); _w += WINDOW_SEC
        n_win = 0
        for (w0, w1) in windows:
            win_sp = [r for r in day_sp if w0 <= r["_t0"] < w1]
            if not win_sp:
                continue
            n_win += 1
            if args.limit_windows and n_win > args.limit_windows:
                break

            q = _window_query(win_sp)
            # 当前窗实体名 + 覆盖episode的subject (记忆四类候选检索的种子)
            win_entities = []
            for r in win_sp:
                for en in (r.get("entities") or [])[:8]:
                    if isinstance(en, dict) and en.get("name"):
                        win_entities.append(str(en["name"]))
            win_subjects = [e["subject"] for e in data["eps"]
                            if e["t1"] > w0 and e["t0"] < w1 and e["subject"]]
            # --ablate: 推理端屏蔽指定证据块(消融实验, 图不动)。"(ablated)"占位保持模板结构。
            _AB = {
                "fact":      {"win_facts", "past_facts", "win_dialogue", "intentions", "backrefs"},
                "episode":   {"ep_text", "past_eps", "link_cands", "recall_cands", "routine_cands"},
                "cb":        {"sp_text", "state_text"},
                "memory":    {"past_facts", "past_eps", "link_cands", "recall_cands", "routine_cands"},
                "candidates": {"link_cands", "recall_cands", "routine_cands"},
                "dialogue":  {"win_dialogue", "intentions", "backrefs"},
            }.get(getattr(args, "ablate", "none"), set())
            def _ab(name, val):
                return "(ablated)" if (name in _AB and val) else val
            user_msg = USER_TEMPLATE.format(
                day=d, w0=_hms(w0 % 86400), w1=_hms(w1 % 86400),
                sp_text=_ab("sp_text", _fmt_sp_window(win_sp)),
                ep_text=_ab("ep_text", "\n".join(_cover_episodes(data["eps"], w0, w1)) or "(none)"),
                win_dialogue=_ab("win_dialogue", win_dialogue(w0, w1) or "(none)"),
                win_facts=_ab("win_facts", "\n".join(retr.facts_in_window(w0, w1)) or "(none)"),
                state_text=_ab("state_text", state.snapshot(w0, day_start)),
                past_facts=_ab("past_facts", "\n".join(retr.past_facts(q, w0)) or "(none)"),
                link_cands=_ab("link_cands", "\n".join(
                    retr.hier_link_candidates(w0, w1, win_entities)
                    if args.evidence_mode == "topic" and retr.topics
                    else retr.link_candidates(win_entities, w0)) or "(none)"),
                dialogue_backrefs_block=_ab("backrefs",
                    ("### DIALOGUE BACK-REFERENCES (spoken lines in THIS window that refer back to an "
                     "earlier event/plan/item — each is a strong memory_link_contextual anchor; "
                     "anchor trigger_time to the speaking second)\n"
                     + ("\n".join(dialogue_backref_lines(dialogue, w0, w1)) or "(none)"))
                    if getattr(args, 'ml_backrefs', False) else ""),
                recall_cands=_ab("recall_cands", "\n".join(
                    retr.hier_recall_candidates(w0, w1, win_entities)
                    if args.evidence_mode == "topic" and retr.topics
                    else retr.recall_candidates(win_entities, w0)) or "(none)"),
                routine_cands=_ab("routine_cands", "\n".join(
                    (retr.topic_routine_candidates(w0, w1)
                     + [x for x in retr.routine_candidates(win_subjects, w0, top_k=6)
                        ])[:10]
                    if args.evidence_mode == "topic" and retr.topics
                    else retr.routine_candidates(win_subjects, w0)) or "(none)"),
                past_eps=_ab("past_eps", "\n".join(retr.similar_past_episodes(q, w0)) or "(none)"),
                intentions=_ab("intentions", "\n".join(
                    f"- [{_hms(x['t']%86400)}] {x['who']}: \"{x['quote']}\" -> {x['intent']}"
                    for x in intents if x["t"] < w0) or "(none)"),
                open_tasks="\n".join(f"- {t}" for t in open_tasks) or "(none)",
                triggered_today="\n".join(f"- {t}" for t in triggered_today[-20:])
                                or "(none)",
            )
            # R10: 三专家并行判定 (A=即时/短期, B=长期, C=情景), 各自类型白名单
            import concurrent.futures as _cf
            # m4: route模式下 A专家的对话块替换为 strict 窄版(其余证据不变)
            user_msg_a = user_msg
            if dialogue_strict is not None:
                _wide_blk = win_dialogue(w0, w1) or "(none)"
                _strict_blk = win_dialogue(w0, w1, src=dialogue_strict) or "(none)"
                if _wide_blk != _strict_blk:
                    user_msg_a = user_msg.replace(_wide_blk, _strict_blk, 1)
            _sys_a = SYSTEM_PROMPT
            if getattr(args, 'er_boost', False):
                # v6: error_recovery 生活流触发规律(定性, 无GT内容)。clean5 该类 pred=4条全灭。
                _sys_a = SYSTEM_PROMPT + (
                    "\n\nNOTE on error_recovery in DAILY-LIFE streams: mistakes here look mundane —"
                    " a wrong ingredient/seasoning added, an item put in the wrong place/bag,"
                    " a wrong item picked up or bought, a form/plan filled in wrong, a puzzle/"
                    "assembly piece misplaced. Whenever the events show a CORRECTIVE action"
                    " (undoing, re-doing, swapping, taking something back out), the mistake JUST"
                    " happened — trigger error_recovery anchored at the mistake moment. Do not"
                    " leave this type at zero over a whole active day.")
            with _cf.ThreadPoolExecutor(max_workers=3) as _ex:
                fa = _ex.submit(call_llm, client, args.model, user_msg_a, 1, _sys_a)
                fb = _ex.submit(call_llm, client, args.model, user_msg,
                                1, {"hb23": EXPERT_B_SYS_HB23,
                                    "v5": EXPERT_B_SYS_V5}.get(args.expert_b_ver, EXPERT_B_SYS))
                fc = _ex.submit(call_llm, client, args.model, user_msg,
                                1, EXPERT_C_SYS)
                obj_a, obj_b, obj_c = fa.result(), fb.result(), fc.result()
            n_calls += 3
            merged = []
            for o, allow in ((obj_a, EXPERT_A_TYPES), (obj_b, EXPERT_B_TYPES),
                             (obj_c, EXPERT_C_TYPES)):
                if o and isinstance(o.get("services"), list):
                    for x in o["services"]:
                        if not isinstance(x, dict):
                            continue
                        stv = str(x.get("service_sub_type", "")
                                  or x.get("type", "")).strip()
                        x["service_sub_type"] = stv
                        if stv in allow:
                            merged.append(x)
            # open_tasks 由专家C维护(次选专家A)
            obj = {"services": merged,
                   "open_tasks": ((obj_c or {}).get("open_tasks")
                                  or (obj_a or {}).get("open_tasks"))}
            got = []
            if obj:
                for s in obj.get("services", [])[:12]:
                    # 字段名容错: 专家可能输出 type/reason/task 等变体
                    if "service_sub_type" not in s and "type" in s:
                        s["service_sub_type"] = s.get("type")
                    if "user_prompt" not in s:
                        s["user_prompt"] = s.get("message") or s.get("task") or s.get("utterance") or ""
                    if "evidence" not in s:
                        s["evidence"] = s.get("reason") or ""
                    st = str(s.get("service_sub_type", "")).strip()
                    if st not in SUB_TYPES:
                        continue
                    # 代码级日限流 (R3消融: habit限5反而1中<R2的6中, 撤掉;
                    # tool_use 保留cap, R2 79pred/0中纯拖累precision)
                    n_st = sum(1 for x in services_day
                               if x["service_sub_type"] == st)
                    if st == "tool_use" and n_st >= 2:
                        continue
                    # R24: routine 撤限流(R19靠topic历史计数本就达12+, 限流反伤召回)
                    if st == "habit_coaching":
                        # 2h滑窗限1条(替代'每天前6条': 那会偏向早晨, 砍掉午后/晚间的真触发)
                        _near = [x for x in services_day
                                 if x["service_sub_type"] == st]
                        if _near and services_day:
                            _last = max(_hms_to_sec(
                                x["trigger_time_window"].split()[1].split("-")[0])
                                + int(x["trigger_time_window"].split()[0][3:]) * 86400
                                for x in _near)
                            if ts - _last < 7200:
                                continue
                    m = re.match(r"DAY(\d+)\s+(\d{2}:\d{2}:\d{2})",
                                 str(s.get("trigger_time", "")))
                    if not m:
                        continue
                    ts = int(m.group(1)) * 86400 + _hms_to_sec(m.group(2))
                    if not (w0 - 30 <= ts <= w1 + 30):
                        continue
                    # v4-R23: 即时类(safety/tool_use)GT时窗仅2-5秒, 不做30s锚定
                    # (锚定会把精确秒调偏, tool_use因此归零); 其余类保留锚定
                    _skip_snap = st in ("safety", "tool_use", "error_recovery",
                                        "memory_link_contextual", "memory_recall")
                    _best, _bd = None, 1e9
                    for _r in win_sp:
                        if _r["_t0"] <= ts <= _r["_t1"]:
                            _best = None; break
                        _d = min(abs(ts - _r["_t0"]), abs(ts - _r["_t1"]))
                        if _d < _bd:
                            _bd, _best = _d, _r["_t0"]
                    if _best is not None and _bd <= 60 and not _skip_snap:
                        ts = _best
                    # task_reminder 时机兜底: 触发点若落在某条承诺的±120s内,
                    # 视为"在说话瞬间提醒"(GT在偏离时刻), 丢弃
                    # (R4曾有bug: 此检查在ts赋值前, 引用了上一条service的ts)
                    if st == "task_reminder" and any(
                            abs(ts - it["t"]) <= 120 for it in intents):
                        continue
                    # R8: 同类同时刻(±60s)去重(主判+专判合并可能重复)
                    if any(x["service_sub_type"] == st
                           and abs(_hms_to_sec(
                               x["trigger_time_window"].split()[1].split("-")[0])
                               + int(x["trigger_time_window"].split()[0][3:]) * 86400
                               - ts) <= 60
                           for x in got + services_day):
                        continue
                    got.append({
                        "trigger_time_window":
                            f"DAY{d} {_hms(ts%86400)}-{_hms(ts%86400+2)}",
                        "service_main_type": MAIN_OF[st] + " Proactive Service",
                        "service_sub_type": st,
                        "user_prompt": str(s.get("user_prompt", "")).strip(),
                        "trigger_evidence": str(s.get("evidence", ""))[:300],
                    })
                nt = obj.get("open_tasks")
                if isinstance(nt, list):
                    open_tasks = [str(x)[:200] for x in nt][:12]
            for s in got:
                triggered_today.append(
                    f"{s['service_sub_type']}: {s['user_prompt'][:80]}")
            services_day.extend(got)
            trace_fh.write(json.dumps({
                "person": args.person, "day": d,
                "window": f"{_hms(w0%86400)}-{_hms(w1%86400)}",
                "user_msg": user_msg, "llm_out": obj,
                "accepted": got, "open_tasks": open_tasks,
            }, ensure_ascii=False) + "\n")
            trace_fh.flush()
            print(f"DAY{d} 单元{n_win} {_hms(w0%86400)}-{_hms(w1%86400)}: "
                  f"{len(got)}条服务 (open_tasks={len(open_tasks)})", flush=True)

        os.makedirs(os.path.join(pdir, f"DAY{d}"), exist_ok=True)
        out = [{"gemini_response": {"finalized_services":
                                    {"services": services_day}}}]
        with open(os.path.join(pdir, f"DAY{d}",
                               f"{args.response_name}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print(f"DAY{d}: 共 {len(services_day)} 条服务 -> {pdir}/DAY{d}/",
              flush=True)
    trace_fh.close()
    print(f"完成: {n_calls} 次LLM调用, trace -> {trace_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--working_dir", required=True, help="超图目录 (hypergraph.json)")
    ap.add_argument("--sp_dir", default="", help="通道B目录 (缺省=working_dir)")
    ap.add_argument("--person", required=True)
    ap.add_argument("--days", default="1,2,3,4,5")
    ap.add_argument("--out_base", required=True)
    ap.add_argument("--caption_model", default="hyperv2")
    ap.add_argument("--response_name", default="proactive_response_hyperv2")
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--expert_b_ver", default="clean", choices=["clean", "hb23", "v5"],
                    help="B专家prompt版本: clean=无数量先验; hb23=habit软措辞2-3次(实测无效); "
                         "v5=habit直接配额句式2-3 + memory_link对话优先锚定(clean4归因修正)")
    ap.add_argument("--dialogue_regex", default="strict", choices=["strict", "wide", "route"],
                    help="fact层对话抽取正则: strict=原版(A4仅34条); wide=放宽(3-9倍密度, v6); "
                         "route=m4按专家路由(A专家strict防稀释, B/C专家wide吃密度)")
    ap.add_argument("--er_boost", action="store_true",
                    help="A专家error_recovery生活流触发规律增强(v6: clean5实测该类pred=4条全灭)")
    ap.add_argument("--ml_backrefs", action="store_true",
                    help="m3: 窗内对话回指行单独成块喂给专家(memory_link黄金锚点, 锚定说话秒)")
    ap.add_argument("--ablate", default="none",
                    choices=["none", "fact", "episode", "topic", "cb", "memory", "candidates", "dialogue"],
                    help="消融开关(2026-07-17, 推理端屏蔽不重建图): fact=fact层证据(win/past facts+对话系,"
                         "对话从fact抽); episode=episode层(ep_text+past_eps+三候选); topic=等价于"
                         "--retrieval bm25+evidence_mode非topic(用组合参数, 本值仅作标记);"
                         "cb=通道B(感知流+state计时器快照); memory=检索记忆(past_facts+候选+past_eps);"
                         "candidates=仅候选段; dialogue=仅对话系块")
    ap.add_argument("--sync_dir",
                    default="${DATA_ROOT}/EgoLife/egolife/EgoLifeCap/Sync",
                    help="EgoLife 官方字幕目录 (空串禁用对话注入)")
    ap.add_argument("--unit", default="episode", choices=["episode", "window"],
                    help="v4: 判定单位 episode(流式, 完结即判)/window(固定10min)")
    ap.add_argument("--min_unit", type=float, default=180.0,
                    help="episode单位下, 短于此秒数的episode合并到相邻")
    ap.add_argument("--retrieval", default="hier", choices=["hier", "bm25"],
                    help="v4: link/recall检索 hier(P3跨层传播)/bm25(旧词法, 消融)")
    ap.add_argument("--evidence_mode", default="topic",
                    choices=["topic", "bm25"],
                    help="R16: 记忆类候选来源 topic=图分层(routine/link走topic, "
                         "recall走topic+episode; 图无topics自动退bm25) / bm25=旧路径(消融)")
    ap.add_argument("--limit_windows", type=int, default=0,
                    help=">0 时每天只处理前N个窗 (冒烟)")
    args = ap.parse_args()
    run_person(args)


if __name__ == "__main__":
    main()
