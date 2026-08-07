"""通道B + 超图层级 agentic 答题 v2 (2026-07-09, 用户要求: 充分利用超图层级)。

相比 v1 (sp_agentic_qa.py) 的改进:
  1. 全局章节概览 (chapter map): 开局把 topic/episode 时间线注入 prompt, 模型先知道
     "整个 25h 视频有哪些阶段", 不再盲搜锚点。
  2. 超图层级检索工具:
     - search_episodes(kw)         : 搜 episode summary, 返回 [时间跨度], 直接得 t_start/t_end
     - get_facts_in_range(ts, te)  : 时间段内所有 facts (episode 边界下钻, 全量非BM25)
     - list_chapters()             : 返回全部 topic/章节时间线
  3. 保留 v1 全部 5 个平表工具 (search_events/count_events/search_entities/search_ocr/search_facts)。
  4. fact 检索文本纳入结构化字段 (entity_canonical_name/action_verb/target_noun/keywords)。

v1 原文件不动, 本文件独立, 供 A/B 对比。
备份: ${DATA_ROOT}/claude_logs/code_backup_20260709/

用法:
  python -m hypervideo.sp_agentic_qa_v2 --mode day \\
    --working_dir .../mmlifelong_day_v3/shared_hyper \\
    --gt .../day/test.json --answer_model gpt-5.2 \\
    --out_dir .../day_v2_52
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hypervideo.modules.structured_perception import load_structured_log  # noqa: E402
from hypervideo.graph_gt_check import _span_to_abs, _temporal_to_abs  # noqa: E402


def _tok(s: str) -> List[str]:
    s = str(s or "").lower()
    return re.findall(r"[a-z0-9]+", s) + re.findall(r"[一-鿿]", s)


def _fmt_t(video_sec: float) -> str:
    # week (绝对秒, day_offset=0) 会 >=86400: 显示成 DAYn-HH:MM:SS; day 单日照旧 HH:MM:SS
    v = max(0, int(video_sec))
    if v >= 86400:
        d = v // 86400
        r = v % 86400
        return f"DAY{d}-{r // 3600:02d}:{r % 3600 // 60:02d}:{r % 60:02d}"
    return f"{v // 3600:02d}:{v % 3600 // 60:02d}:{v % 60:02d}"


def _parse_t(s) -> Optional[float]:
    if s is None or s == "":
        return None
    if isinstance(s, (int, float)):
        return float(s)
    st = str(s).strip()
    # 支持 week 的 DAYn-HH:MM:SS
    md = re.match(r"^DAY(\d+)[- ](\d{1,2}):(\d{2}):(\d{2})$", st, re.I)
    if md:
        return (int(md.group(1)) * 86400 + int(md.group(2)) * 3600
                + int(md.group(3)) * 60 + int(md.group(4)))
    m = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})$", st)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    try:
        return float(st)
    except ValueError:
        return None


class SPIndexV2:
    """通道B 平表 (v1 保留) + 超图层级 (episode/topic 导航 + fact 下钻) 索引。
    时间统一为视频累计秒 (day 模式 abs - 86400)。"""

    def __init__(self, working_dir: str, day_offset: float = 86400.0,
                 sp_dir: Optional[str] = None):
        # sp_dir: 通道B(structured_perception.jsonl)从此目录/文件加载; None=用 working_dir。
        #   用于 week: 超图facts/episodes 从 full_bg(全7天), 通道B 从 week_v3(全7天),
        #   两图各取所长, 免重建。
        from rank_bm25 import BM25Okapi
        self.day_offset = day_offset

        # ---- v1 平表 (通道B events/entities/ocr + 图 facts) ----
        self.recs: Dict[str, List[dict]] = {
            "events": [], "entities": [], "ocr": [], "facts": []}
        for r in load_structured_log(sp_dir or working_dir):
            t = _span_to_abs(r["time_span"])[0] - day_offset
            for e in r.get("atomic_events") or []:
                if isinstance(e, dict):
                    txt = f"{e.get('subject','')} {e.get('action','')} " \
                          f"{e.get('object','')} {e.get('detail','')}"
                    self.recs["events"].append({"t": t, "text": txt.strip()})
            for e in r.get("entities") or []:
                if isinstance(e, dict):
                    txt = f"{e.get('count','')}x {e.get('name','')} " \
                          f"[{e.get('attributes','')}] @{e.get('location','')}"
                    self.recs["entities"].append({"t": t, "text": txt.strip()})
            for x in r.get("on_screen_text") or []:
                self.recs["ocr"].append({"t": t, "text": str(x)})

        # ---- 图 facts: 检索文本纳入结构化字段 ----
        self.fact_recs: List[dict] = []   # 全量 facts, 供时间下钻
        hg_path = os.path.join(working_dir, "hypergraph.json")
        hg = {}
        if os.path.exists(hg_path):
            hg = json.load(open(hg_path))
            for f in (hg.get("facts") or {}).values():
                ta = _temporal_to_abs(f.get("temporal") or "")
                if ta is None:
                    continue
                content = str(f.get("content", ""))
                # 结构化字段拼进检索文本 (提升 BM25 召回)
                extra = " ".join(str(f.get(k, "") or "") for k in (
                    "entity_canonical_name", "action_verb", "target_noun",
                    "modifier", "entity_state"))
                kw = " ".join(f.get("keywords") or [])
                rec = {"t": ta - day_offset, "text": content,
                       "search_text": f"{content} {extra} {kw}".strip()}
                self.recs["facts"].append({"t": rec["t"], "text": content})
                self.fact_recs.append(rec)

        for k in self.recs:
            self.recs[k].sort(key=lambda r: r["t"])
        self.fact_recs.sort(key=lambda r: r["t"])

        # BM25: facts 用 search_text (含结构化字段), 其余用 text
        self._bm25 = {}
        for k, v in self.recs.items():
            if k == "facts":
                self._bm25[k] = BM25Okapi(
                    [_tok(r["search_text"]) for r in self.fact_recs]) if self.fact_recs else None
            else:
                self._bm25[k] = BM25Okapi([_tok(r["text"]) for r in v]) if v else None
        self._fact_bm25 = self._bm25["facts"]

        # ---- 超图层级: episodes + topics 时间线 ----
        self.episodes: List[dict] = []
        for e in (hg.get("episodes") or {}).values():
            span = e.get("time_span") or ""
            try:
                t0 = _span_to_abs(span)[0] - day_offset
                t1 = _span_to_abs(span)[1] - day_offset
            except Exception:
                continue
            self.episodes.append({
                "t0": t0, "t1": t1,
                "summary": str(e.get("summary") or e.get("episode_description") or ""),
                "keywords": e.get("keywords") or []})
        self.episodes.sort(key=lambda e: e["t0"])
        self._ep_bm25 = BM25Okapi(
            [_tok(e["summary"] + " " + " ".join(e["keywords"]))
             for e in self.episodes]) if self.episodes else None

        # topic 时间: 2026-07-09 修. 原用 topic.timestamp 字段, 但对"跨大范围聚合的巨型
        # topic"该字段是聚合值(≈24.5h), 与其实际覆盖范围严重不符, 导致 chapter_map 时间戳
        # 错乱(显示成 DAY1-)。改为用旗下 episode 的实际时间跨度 [最早t0 ~ 最晚t1], 章节图
        # 才准确、可用于时间定位。不改图文件, 仅索引层修正。
        _ep_by_id = {}
        for eid, e in (hg.get("episodes") or {}).items():
            try:
                s = _span_to_abs(e.get("time_span") or "")
                _ep_by_id[eid] = (s[0] - day_offset, s[1] - day_offset)
            except Exception:
                continue
        self.topics: List[dict] = []
        for t in (hg.get("topics") or {}).values():
            eids = t.get("episode_ids") or []
            ep_times = [_ep_by_id[e] for e in eids if e in _ep_by_id]
            if ep_times:
                t0 = min(x[0] for x in ep_times)
                t1 = max(x[1] for x in ep_times)
            else:
                ts = t.get("timestamp")
                t0 = t1 = (float(ts) - day_offset) if ts else None
            if t0 is None:
                continue
            self.topics.append({
                "t": t0, "t_end": t1,
                "title": str(t.get("title") or ""),
                "n_ep": len(eids)})
        self.topics.sort(key=lambda t: t["t"])

        self.stats = {k: len(v) for k, v in self.recs.items()}
        self.stats["episodes"] = len(self.episodes)
        self.stats["topics"] = len(self.topics)

    # ---- v1 平表检索 ----
    def search(self, kind: str, keywords: str, top_k: int = 20,
               t_start: Optional[float] = None,
               t_end: Optional[float] = None) -> List[dict]:
        recs = self.fact_recs if kind == "facts" else self.recs[kind]
        bm = self._bm25[kind]
        if bm is None:
            return []
        scores = bm.get_scores(_tok(keywords))
        order = sorted(range(len(recs)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            r = recs[i]
            if t_start is not None and r["t"] < t_start:
                continue
            if t_end is not None and r["t"] > t_end:
                continue
            out.append(r)
            if len(out) >= top_k:
                break
        return out

    def count_events(self, keywords: str, t_start: Optional[float],
                     t_end: Optional[float],
                     min_score_ratio: float = 0.55) -> Tuple[int, List[dict]]:
        recs, bm = self.recs["events"], self._bm25["events"]
        if bm is None:
            return 0, []
        scores = bm.get_scores(_tok(keywords))
        mx = max(scores) if len(scores) else 0
        if mx <= 0:
            return 0, []
        hits = []
        for i, r in enumerate(recs):
            if scores[i] < mx * min_score_ratio:
                continue
            if t_start is not None and r["t"] < t_start:
                continue
            if t_end is not None and r["t"] > t_end:
                continue
            hits.append(r)
        hits.sort(key=lambda r: r["t"])
        inst: List[dict] = []
        for h in hits:
            if inst and h["t"] - inst[-1]["t"] <= 35 and \
                    _tok(h["text"]) == _tok(inst[-1]["text"]):
                continue
            inst.append(h)
        return len(inst), inst

    # ---- v2 新增: 超图层级 ----
    def search_episodes(self, keywords: str, top_k: int = 12) -> List[dict]:
        """搜 episode summary, 返回带时间跨度的 episode (供定位 t_start/t_end)。"""
        if self._ep_bm25 is None:
            return []
        scores = self._ep_bm25.get_scores(_tok(keywords))
        order = sorted(range(len(self.episodes)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            out.append(self.episodes[i])
            if len(out) >= top_k:
                break
        return out

    def facts_in_range(self, t_start: Optional[float], t_end: Optional[float],
                       limit: int = 60) -> List[dict]:
        """时间段内全部 facts (按时间序, 非BM25) —— 下钻某段剧情的完整事实。"""
        out = [r for r in self.fact_recs
               if (t_start is None or r["t"] >= t_start)
               and (t_end is None or r["t"] <= t_end)]
        return out[:limit]

    def ocr_in_range(self, t_start: Optional[float], t_end: Optional[float],
                     limit: int = 120) -> List[dict]:
        """时间段内全部 on-screen text/字幕 (按时间序, 非BM25) —— 逐行通读对话/留言/
        字幕。LCR(Language Content Recall)专用: 回复行往往不含提问关键词, BM25会漏,
        必须整段按时序读。不改旧search, 平行新增。"""
        out = [r for r in self.recs["ocr"]
               if (t_start is None or r["t"] >= t_start)
               and (t_end is None or r["t"] <= t_end)]
        out.sort(key=lambda r: r["t"])
        return out[:limit]

    def chapter_map(self, max_chapters: int = 46) -> str:
        """全局章节概览: topic 时间线 — 开局注入, 给模型全局观 + 时间定位入口。
        时间用旗下 episode 的实际跨度 [起~止] (2026-07-09 修, 不再用错乱的 timestamp 字段)。"""
        lines = []
        for t in self.topics[:max_chapters]:
            te = t.get("t_end", t["t"])
            lines.append(
                f"  [{_fmt_t(t['t'])}~{_fmt_t(te)}] {t['title'][:80]} ({t['n_ep']} eps)")
        return "\n".join(lines)


# ----------------------------------------------------------------------
# Agentic 答题 v2 (ORA loop + 章节概览 + 超图层级工具)
# ----------------------------------------------------------------------

TOOLS_DOC_V2 = """You answer a question about a ~25h gameplay video (Black Myth: Wukong) using a \
searchable HYPERGRAPH memory (no video access). Time is the video's cumulative clock HH:MM:SS \
from 00:00:00.

You are given a CHAPTER MAP below (topic timeline) so you already know the global structure —
use it to pick the rough time region BEFORE searching, then drill down.

Tools (call with JSON). Prefer the hierarchy: chapter map -> search_episodes (get precise \
time span) -> facts_in_range / count_events (drill into that span).
  search_episodes(keywords)                   - search 2-min episode summaries; returns each \
episode's [t0~t1] TIME SPAN. Best FIRST step to locate WHERE something happens and get t_start/t_end.
  facts_in_range(t_start, t_end)              - ALL dense per-5s facts in a time range, in order \
(not keyword-filtered). Use after you fixed a range to read the full story of that segment.
  search_events(keywords, t_start?, t_end?)   - timestamped atomic action records. WHAT HAPPENED WHEN.
  count_events(keywords, t_start?, t_end?)    - count deduplicated event instances in range. \
USE for "how many times" AFTER fixing the range.
  search_entities(keywords, t_start?, t_end?) - inventory records with EXACT counts ("3x 灵光点").
  search_ocr(keywords, t_start?, t_end?)      - verbatim on-screen/UI text (boss names, 黑风山, \
item toasts, numeric counters).
  search_facts(keywords, t_start?, t_end?)    - keyword search over dense facts (with structured \
entity/action fields). Good coverage.

Strategy:
1. LOCATE via hierarchy: read the CHAPTER MAP; call search_episodes(concept) to get the exact \
[t0~t1] of the relevant segment; then restrict later calls with those t_start/t_end.
2. ANCHORS ("before the player first encounters X" / "at location Y"): search_episodes or \
search_ocr for X/Y (use Chinese names verbatim: 黑风山, 虎先锋). The true segment is where hits \
CLUSTER densely (a boss HP-bar repeats during a fight), not isolated mentions.
3. COUNTING: fix the range first, then count_events AND facts_in_range on the same range and \
cross-check. Event records may miss instances — 5s facts are the backstop. Implausibly large \
counts (hundreds) mean range/keywords too broad — narrow and retry.
4. ORDERING: search_episodes each option's term, collect first-occurrence t0, order them.
5. Answer in the SAME format the question implies: bare number for counts ("5"), \
comma-separated option numbers for ordering ("2, 1, 4, 3"), short phrase otherwise. No explanations."""

ROUND_PROMPT_V2 = """{tools}

============================================================
CHAPTER MAP (topic timeline — global structure of the video)
============================================================
{chapters}

Question: {question}

============================================================
RETRIEVED_EVIDENCE (from your tool calls so far)
============================================================
{evidence}

Round {rnd}/{max_rounds}. Decide:
- gather info: {{"action":"tools","calls":[{{"tool":"<name>","args":{{"keywords":"...","t_start":"HH:MM:SS or null","t_end":"HH:MM:SS or null"}}}}, ...]}} (max 3 calls)
- answer:      {{"action":"answer","answer":"<final answer string>","reasoning":"<one sentence>"}}
- On the final round you MUST answer.
Output STRICT JSON only."""

_TOOLS_V2 = {"search_events", "count_events", "search_entities", "search_ocr",
             "search_facts", "search_episodes", "facts_in_range", "ocr_in_range"}


def _parse_json_obj(text: str) -> Optional[dict]:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    s = t.find("{")
    if s < 0:
        return None
    stack = 0
    in_str = esc = False
    for i in range(s, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack += 1
        elif ch == "}":
            stack -= 1
            if stack == 0:
                try:
                    return json.loads(t[s:i + 1])
                except json.JSONDecodeError:
                    break
    from hypervideo.modules.structured_perception import _parse_json_object
    return _parse_json_object(text)


def _dispatch_v2(idx: SPIndexV2, tool: str, args: dict) -> str:
    kw = str(args.get("keywords", ""))
    ts = _parse_t(args.get("t_start"))
    te = _parse_t(args.get("t_end"))
    rng = f" in [{_fmt_t(ts) if ts is not None else 'start'} ~ " \
          f"{_fmt_t(te) if te is not None else 'end'}]"

    if tool == "search_episodes":
        eps = idx.search_episodes(kw)
        if not eps:
            return f"search_episodes('{kw}'): no hits"
        lines = "\n".join(
            f"  [{_fmt_t(e['t0'])}~{_fmt_t(e['t1'])}] {e['summary'][:120]}" for e in eps)
        return f"search_episodes('{kw}') top{len(eps)}:\n{lines}"

    if tool == "facts_in_range":
        recs = idx.facts_in_range(ts, te)
        if not recs:
            return f"facts_in_range{rng}: no facts"
        lines = "\n".join(f"  [{_fmt_t(r['t'])}] {r['text'][:110]}" for r in recs)
        return f"facts_in_range{rng} ({len(recs)} facts):\n{lines}"

    if tool == "ocr_in_range":
        recs = idx.ocr_in_range(ts, te)
        if not recs:
            return f"ocr_in_range{rng}: no on-screen text"
        lines = "\n".join(f"  [{_fmt_t(r['t'])}] {r['text'][:130]}" for r in recs)
        return (f"ocr_in_range{rng} ({len(recs)} on-screen text lines, chronological — "
                f"READ EVERY LINE):\n{lines}")

    if tool == "count_events":
        n, inst = idx.count_events(kw, ts, te)
        lines = "\n".join(f"  [{_fmt_t(r['t'])}] {r['text'][:110]}" for r in inst[:40])
        return f"count_events('{kw}'){rng} = {n} instances:\n{lines}"

    kind = {"search_events": "events", "search_entities": "entities",
            "search_ocr": "ocr", "search_facts": "facts"}[tool]
    hits = idx.search(kind, kw, top_k=20, t_start=ts, t_end=te)
    if not hits:
        return f"{tool}('{kw}'){rng}: no hits"
    lines = "\n".join(f"  [{_fmt_t(r['t'])}] {r['text'][:130]}" for r in hits)
    return f"{tool}('{kw}'){rng} top{len(hits)}:\n{lines}"


def agentic_answer_v2(client, model: str, idx: SPIndexV2, question: str,
                      max_rounds: int = 5, qtype: str = "") -> dict:
    evidence: List[str] = []
    tools_used: List[str] = []
    chapters = idx.chapter_map()
    for rnd in range(1, max_rounds + 1):
        ev = "\n\n".join(evidence) or "(none yet — use CHAPTER MAP + search_episodes to locate first)"
        prompt = ROUND_PROMPT_V2.format(
            tools=TOOLS_DOC_V2, chapters=chapters, question=question,
            evidence=ev[-24000:], rnd=rnd, max_rounds=max_rounds)
        if qtype == "Hallucination Detection":
            prompt += ("\nSTRICT VERIFICATION: a statement is TRUE only if retrieved evidence "
                       "DIRECTLY and EXPLICITLY confirms the exact thing — related/similar is "
                       "NOT confirmation; absent or contradicted = FALSE.")
        if rnd == max_rounds:
            prompt += "\nThis is the FINAL round — you MUST output action=answer."
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}])
        d = _parse_json_obj(resp.choices[0].message.content or "") or {}
        if d.get("action") == "answer" or rnd == max_rounds:
            return {"answer": str(d.get("answer", "")),
                    "reasoning": str(d.get("reasoning", "")),
                    "tools_used": tools_used, "rounds": rnd}
        for call in (d.get("calls") or [])[:3]:
            tool = call.get("tool", "")
            if tool not in _TOOLS_V2:
                continue
            try:
                obs = _dispatch_v2(idx, tool, call.get("args", {}) or {})
            except Exception as e:
                obs = f"[{tool} error: {e}]"
            evidence.append(f"### {obs}")
            tools_used.append(tool)
    return {"answer": "", "reasoning": "no answer", "tools_used": tools_used,
            "rounds": max_rounds}


def main():
    from openai import OpenAI
    try:
        from dotenv import load_dotenv
        for p in ("${GROVE_ENV_FILE}", "${GROVE_ENV_FILE}"):
            if os.path.exists(p):
                load_dotenv(p)
                break
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="day", choices=["day", "week"])
    ap.add_argument("--working_dir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--qtypes", default="")
    ap.add_argument("--answer_model", default="gpt-5.2")
    ap.add_argument("--max_rounds", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    client = OpenAI()
    idx = SPIndexV2(args.working_dir)
    print(f"索引v2: {idx.stats}")
    want = {t.strip() for t in args.qtypes.split(",") if t.strip()}
    gt = [q for q in json.load(open(args.gt))
          if not want or q.get("question_type") in want]
    if args.limit > 0:
        gt = gt[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    tag = "_".join(sorted(w.replace(" ", "") for w in want)) or "all"
    out_path = os.path.join(args.out_dir, f"{args.mode}_{tag}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(json.loads(line)["index"])
            except Exception:
                pass
    f = open(out_path, "a", encoding="utf-8")
    for q in gt:
        if q["index"] in done:
            continue
        try:
            r = agentic_answer_v2(client, args.answer_model, idx, q["question"],
                                  max_rounds=args.max_rounds,
                                  qtype=q.get("question_type", ""))
        except Exception as e:
            r = {"answer": "", "reasoning": f"error {e}", "tools_used": []}
        rec = {"index": q["index"], "question": q["question"],
               "answer": q["answer"], "question_type": q.get("question_type"),
               "pred": {"answer": r["answer"], "reasoning": r["reasoning"],
                        "tools_used": r["tools_used"]}}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        print(f"[{q['index']}] ({q.get('question_type')}) "
              f"pred={r['answer'][:30]!r} GT={str(q['answer'])[:25]!r} "
              f"tools={len(r['tools_used'])}", flush=True)
    f.close()
    print(f"预测 -> {out_path} (官方 eval_acc.py 格式)")


if __name__ == "__main__":
    main()
