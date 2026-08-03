"""U1 统一检索版 (2026-07-11 凌晨, 新文件, opt行为基底): day/week 同一套配置。
改动: ①hierarchical_search 语义query分离(query=自然语句给embedding, keywords=BM25词)
②max_rounds 默认8(上限, 模型可提前FINAL) ③其余与 opt(week 23.00 那版)完全一致。

统一工具集 agentic 答题 v3 (2026-07-09, 用户要求: 模型自己按题选工具, 不靠题型标签路由)。

背景 (见 PROGRESS.md 07-09):
  v1(平表精确工具) 强在 Counting/EventTracking/Temporal; v2(超图层级) 强在叙事题。
  离线逐题型路由达 26.25%, 但硬编码题型路由是次优/不优雅解。
  诊断出 v2 掉分根因: TOOLS_DOC_V2 的 "Prefer the hierarchy: 总是先 search_episodes"
  是过强全局指令 —— 计数/时序题也被带去用粗粒度 episode, 挤占了精确的 count_events /
  search_ocr (实证: Counting 里 search_episodes 调146次 vs count_events 仅23次;
  Temporal 里 search_ocr 从 v1 的158次掉到41次)。

v3 修法 (不靠题型标签, 让模型自主判断):
  1. 工具集 = v1 + v2 全部 7 工具 (超图导航 + 精确计数都在, 一个都不少)。
  2. 删掉 "总是先 search_episodes" 的强制指令。
  3. 每个工具写明 "何时用 / 何时别用"; 策略改成按【问题特征】的决策指南 (DECISION GUIDE),
     让模型读题自己走 —— 计数→count_events+search_ocr; 时序→search_ocr精确时间戳;
     叙事/定位→search_episodes+facts_in_range。
  4. CHAPTER MAP 仍提供, 但定位成 "可选的全局参考", 不是强制第一步。

SPIndexV2 索引直接复用 (工具能力完全一样, 只改调度/说明)。v1/v2 原文件均不动。

用法:
  python -m hypervideo.sp_agentic_qa_v3 --mode day \\
    --working_dir .../mmlifelong_day_v3/shared_hyper \\
    --gt .../day/test.json --answer_model gpt-5.2 --out_dir .../day_v3_52
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hypervideo.sp_agentic_qa_v2 import (  # noqa: E402
    SPIndexV2, _dispatch_v2, _parse_json_obj, _TOOLS_V2, _fmt_t)
from hypervideo.sp_hierarchical import HierIndex  # noqa: E402

# v3 工具集 = v2 七工具 + 超图层级检索(真·topic→episode→fact传播)
_TOOLS_V3 = set(_TOOLS_V2) | {"hierarchical_search"}


def _dispatch_v3(idx: SPIndexV2, hier, tool: str, args: dict) -> str:
    """v3 分派: hierarchical_search 走 HierIndex(超图层级), 其余转 v2。"""
    if tool == "hierarchical_search":
        if hier is None:
            return "hierarchical_search: unavailable (no HierIndex)"
        kw = str(args.get("keywords", "") or args.get("query", ""))
        q_sem = str(args.get("query", "") or kw)
        recs = hier.hierarchical_search(q_sem, keywords=kw, fact_top_n=15)
        if not recs:
            return f"hierarchical_search('{kw}'): no hits"
        th = recs[0].get("topic_hits", [])
        lines = "\n".join(
            f"  [{_fmt_t(r['t']) if r.get('t') is not None else '?'}] {r['text'][:130]}"
            for r in recs)
        return (f"hierarchical_search('{kw}') via topic→episode→fact "
                f"({len(th)} topics matched) top{len(recs)}:\n{lines}")
    return _dispatch_v2(idx, tool, args)


# 决策指南写在工具说明里 —— 按"问题特征"而非题型标签, 让模型自己判断该用什么工具。
TOOLS_DOC_V3 = """You answer a question about a MONTH-LONG travel vlog: the streamer IShowSpeed's \
multi-week trip across China, recorded as ~22 separate livestream videos (third-person view of \
Speed; questions refer to him as "the streamer" / "he"). You use a searchable HYPERGRAPH memory \
(no video access). Time is the cumulative clock HH:MM:SS from 00:00:00 spanning the WHOLE trip. \
A CHAPTER MAP (topic timeline of the whole trip, city by city / stream by stream) is provided \
below — because the trip is very long and questions often span the ENTIRE trip, you SHOULD use the \
CHAPTER MAP first to locate WHICH parts of the trip are relevant, then drill down with tools.

TOOLS (call with JSON). Each notes WHEN to use / WHEN NOT:
  search_ocr(keywords, t_start?, t_end?)      - verbatim on-screen/UI text with EXACT timestamps \
(boss names, location labels 黑风山, item toasts, numeric counters 灵蕴/血/attack values). \
BEST for: exact numbers, UI readings, and ORDERING/TIMELINE questions (its timestamps are the \
most precise).
  count_events(keywords, t_start?, t_end?)    - count DEDUPLICATED event instances in a range. \
BEST for: "how many times did X happen" AFTER you fixed the range. Do NOT answer a count from \
episode summaries (2-min granularity misses/merges instances).
  search_events(keywords, t_start?, t_end?)   - timestamped atomic action records (WHAT happened WHEN).
  search_entities(keywords, t_start?, t_end?) - STRUCTURED OBJECT INVENTORY: every record is a \
per-moment census "COUNT x NAME [attributes] @location" (e.g. "3x laptop [silver, open] @dining table") \
extracted frame-by-frame. BEST for: "how many X" about OBJECTS (laptops/cups/bags/items), object \
attributes (color/state), and "what objects were at PLACE". For object-counting questions CALL THIS \
FIRST with the object name (English AND Chinese) before anything else — it is the only source with \
exact per-frame object counts; captions/facts underestimate counts.
  search_facts(keywords, t_start?, t_end?)    - keyword search over dense per-5s facts (structured \
entity/action fields). Good general coverage; fine-grained backstop for counts and details.
  search_episodes(keywords)                   - search 2-min episode SUMMARIES; returns each \
episode's [t0~t1] TIME SPAN. BEST for: LOCATING where a scene/plot/entity happens and getting a \
rough t_start/t_end to narrow later calls; understanding a narrative segment. NOT good for exact \
counts or precise ordering (too coarse) — use it to find the region, then switch to search_ocr / \
count_events / search_facts inside that region.
  facts_in_range(t_start, t_end)              - ALL dense facts in a range, in order (not keyword \
filtered). Use after fixing a range to READ THE FULL STORY of a segment (great for causal / \
"what happened" / state-change questions). For counting, prefer count_events over eyeballing this.
  ocr_in_range(t_start, t_end)                - ALL on-screen text / SUBTITLES / chat messages / \
captions in a range, IN CHRONOLOGICAL ORDER (NOT keyword filtered). CRITICAL for Language Content \
Recall / "what did X say/reply/write" / dialogue / lyrics: the answer line (a reply, a message, the \
words said back) usually does NOT contain the question's keywords, so keyword search_ocr MISSES it. \
Fix the range with search_episodes first, then call ocr_in_range on that range and READ EVERY line \
in order to find the actual answer line.
  hierarchical_search(query, keywords)               - HYPERGRAPH structured retrieval. Pass BOTH: "query"=your full natural-language question (drives SEMANTIC embedding retrieval — phrase it as a complete question/sentence), "keywords"=3-8 search terms (drives BM25). It routes \
topic→episode→fact (semantic+keyword fused), returning the facts most relevant to a scene/plot \
concept WITHOUT you having to fix a time range. BEST for: causal / "why" / plot / "what happened \
around event X" questions where the answer lives in a connected narrative span — it uses the \
graph structure to pull facts from the right episode(s) directly. Complements search_facts \
(flat keyword search); try it when a concept-level query matters more than exact wording.

DECISION GUIDE (pick tools by what the QUESTION needs — decide yourself, no fixed recipe):
!!! MONTH-TRIP RULE for COUNTING & ORDER questions (these are the HARDEST here, most span the whole trip):
    DO NOT rely on hierarchical_search or episode summaries for counting/ordering — they are COARSE and
    will make you MISS or DOUBLE-COUNT. For "how many times / how many places / the order":
      1. Use search_events / search_ocr / search_facts (each returns TIMESTAMPED atomic instances) to
         enumerate EVERY occurrence across the WHOLE trip — search broadly, do not stop at the first city.
      2. Then count_events over the located range(s) for a DEDUPLICATED count.
      3. List the concrete instances (with timestamps) you found BEFORE giving the final number, so you
         can see whether you double-counted the same moment or missed a segment.
    Budget your rounds for this: sweep multiple keyword variants (English + Chinese) across the trip.
- Asks HOW MANY TIMES / counts occurrences  -> enumerate instances via search_events + search_ocr + \
search_facts across the WHOLE trip (each gives timestamped hits), dedup by timestamp, then count_events \
to confirm. NEVER count off episode summaries or hierarchical_search (too coarse — misses/duplicates).
- Asks HOW MANY visible/held objects        -> search_entities FIRST (per-frame exact counts; \
try both English and Chinese object names), then search_ocr; cross-check the max count seen.
- Asks ORDER / SEQUENCE / which-first       -> search_ocr + search_events (precise timestamps) for each \
item's occurrence across the trip; collect ALL items' timestamps, then sort. episodes / hierarchical \
are too coarse for ordering — do not order off summaries.
- Asks a NUMBER / UI value / verbatim text  -> search_ocr first.
- Asks to RECALL WHAT WAS SAID / dialogue / subtitle / on-screen story text / song lyrics / \
what a message/comment/reply said (Language Content Recall) -> the exact wording lives in the SUBTITLE / \
ON-SCREEN TEXT track (this is a livestream: chats, messages, captions, replies all appear on screen). \
STEP1: search_episodes (keyword) to LOCATE the scene and get its [t0~t1] span. \
STEP2 (MANDATORY): call ocr_in_range(t0, t1) — NOT keyword search_ocr — to dump EVERY on-screen text \
line in that span IN ORDER, then READ them line by line. \
WHY: the answer line (the reply, the message sent BACK, the words spoken) almost never contains the \
question's keywords, so keyword search_ocr ranks it out and you grab the WRONG line (the question-asker's \
line / the prompt line). Only reading the full ordered subtitle stream reveals the reply. \
Identify the line whose CONTENT actually answers the question (what was said/replied/written), which is \
typically the line RIGHT AFTER the question/greeting line. If ocr_in_range is sparse, ALSO read \
facts_in_range over the same span for spoken words. Quote the answer verbatim. \
NEVER answer LCR from search_episodes summaries or a single keyword hit.
- Asks WHAT EVENT / WHAT IS HAPPENING / recognize the activity (Event Recognition) -> search_episodes \
to locate the moment, THEN facts_in_range over that span to read what actually occurs before deciding. \
An episode summary alone is too coarse — confirm with the in-range facts.
- Asks WHEN did X happen / at what point / during which activity (Event Tracking) -> locate X, then \
answer with the SCENE / ACTIVITY / PLACE that was happening at that moment (e.g. "while walking on the \
street in Chengdu", "during the face-painting session"), described from the facts — NOT a raw timestamp. \
The expected answer is a human-readable moment description, so read facts_in_range around X and say WHAT \
was going on then, not "DAY16-01:36:00".
- Asks about a STATE CHANGE / what changed / before-vs-after / became -> search_episodes to locate, \
then facts_in_range TWICE if needed (read the BEFORE state and the AFTER state around the change \
point) and compare; the change is only visible by reading both sides in the dense facts.
- Asks WHY / cause / consequence (Causal) -> search_episodes to locate, then facts_in_range to read \
the full segment and reason over the sequence of facts.
- Asks about an ENTITY / attribute / who-what at a moment -> search_episodes / search_facts to \
locate, then facts_in_range to read details of that segment.
- ANCHORS ("before the player first meets X", "at location Y"): find X/Y via search_ocr or \
search_episodes (Chinese names verbatim: 黑风山, 虎先锋); the true segment is where hits CLUSTER \
densely, not isolated mentions; then bound later calls with that range.

KEY HABIT for narrative questions (recall / event / state-change / causal / entity): locating with \
search_episodes then READING THE FULL SEGMENT with facts_in_range beats scattered keyword searches — \
the answer's exact detail lives in the dense in-range facts, not in one lucky hit.

Answer in the SAME format the question implies: bare number for counts ("5"), comma-separated \
option numbers for ordering ("2, 1, 4, 3"), short phrase otherwise. No explanations in the final answer."""

ROUND_PROMPT_V3 = """{tools}
{day_hint}
============================================================
CHAPTER MAP (optional global reference — topic timeline)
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


def _expected_format_issue(question: str, answer: str) -> str:
    """确定性格式校验(Harness借鉴, 2026-07-09)。只从问题文本推断预期格式,
    不用 question_type 标签(公平)。返回问题描述, 无问题返回空串。"""
    q = (question or "").lower()
    a = (answer or "").strip()
    if not a:
        return "Answer is EMPTY."
    if re.search(r"how many|多少", q) and not re.search(r"\d", a):
        return ("Question asks a COUNT ('how many') but your answer contains no number. "
                "Answer with the number(s).")
    if re.search(r"\border\b|sequence|first to last|排序|顺序", q) and \
            re.search(r"\b[1-9]\.\s|\boption", q):
        # 排序/顺序选择题: 期待逗号分隔的选项号序列
        if not re.fullmatch(r"[\d\s,，、]+", a):
            return ("Question asks an ORDER/SEQUENCE over numbered options; answer must be "
                    "ONLY comma-separated option numbers like '2, 1, 4, 3'.")
    if len(a) > 120:
        return ("Answer too long. Give ONLY the direct answer (number / option numbers / "
                "short phrase), no explanation.")
    return ""


def _dedup_obs(obs: str, seen_lines: set) -> str:
    """检索结果逐行去重(Harness借鉴): 已在先前轮次出现过的记录行不再重复注入,
    降低上下文稀释。首行(工具调用描述)始终保留。"""
    lines = obs.split("\n")
    if not lines:
        return obs
    out = [lines[0]]
    dropped = 0
    for ln in lines[1:]:
        key = ln.strip()
        if not key:
            continue
        if key in seen_lines:
            dropped += 1
            continue
        seen_lines.add(key)
        out.append(ln)
    if dropped:
        out.append(f"  (+{dropped} records already shown in earlier rounds, omitted)")
    return "\n".join(out)


def agentic_answer_v3(client, model: str, idx: SPIndexV2, question: str,
                      max_rounds: int = 4, qtype: str = "", day_hint: str = "",
                      hier=None) -> dict:
    evidence: List[str] = []
    tools_used: List[str] = []
    trace: List[dict] = []   # 完整 ORA 轨迹: 每轮模型输出 + 每次工具调用(tool/args含t_start/t_end)+返回
    seen_lines: set = set()  # 证据去重(Harness借鉴): 跨轮记录已注入的记录行
    low_info_rounds = 0      # 饱和检测(Harness借鉴): 连续低新信息轮数
    # month专属: 旅行跨~22视频/394 topic, chapter必须覆盖全程(默认46只覆盖12%, 后20多阶段模型看不见)
    chapters = idx.chapter_map(max_chapters=400)
    for rnd in range(1, max_rounds + 1):
        ev = "\n\n".join(evidence) or "(none yet — read the question, pick the right tool for what it asks)"
        # 公平性: 不使用 GT 的 question_type 给任何题型开小灶。所有题走同一套 prompt,
        # 模型完全从问题文本自主判断(2026-07-09 用户要求, 去掉原 Hallucination 特判)。
        # day_hint: week 模式注入 DayN↔秒区间映射(题目文本自带的天数是公平的题面信息, 非GT标签)。
        prompt = ROUND_PROMPT_V3.format(
            tools=TOOLS_DOC_V3, chapters=chapters, question=question,
            day_hint=day_hint, evidence=ev[-24000:], rnd=rnd, max_rounds=max_rounds)
        if low_info_rounds >= 2:
            # 饱和软提示(确定性信号, 非LLM判断): 连续2轮几乎无新信息 -> 建议作答(不强制)
            prompt += ("\nSATURATION NOTICE: your last 2 rounds of retrieval returned almost "
                       "no NEW information (mostly records already shown). If the evidence is "
                       "enough, ANSWER now; only search again with a genuinely DIFFERENT "
                       "strategy (different tool/keywords/time range).")
        if rnd == max_rounds:
            prompt += "\nThis is the FINAL round — you MUST output action=answer."
        resp = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}])
        raw = resp.choices[0].message.content or ""
        d = _parse_json_obj(raw) or {}
        round_rec = {"round": rnd, "action": d.get("action"), "raw": raw[:800],
                     "_seen_before": len(seen_lines)}
        if d.get("action") == "answer" or rnd == max_rounds:
            answer = str(d.get("answer", ""))
            reasoning = str(d.get("reasoning", ""))
            # --- 确定性格式校验 + 一次自修复(Harness借鉴) ---
            issue = _expected_format_issue(question, answer)
            if issue:
                fix_prompt = (prompt + f"\n\nYour previous answer was: {answer!r}\n"
                              f"FORMAT ISSUE: {issue}\n"
                              "Re-output ONLY the corrected final answer as STRICT JSON: "
                              '{"action":"answer","answer":"...","reasoning":"..."}')
                try:
                    resp2 = client.chat.completions.create(
                        model=model, messages=[{"role": "user", "content": fix_prompt}])
                    d2 = _parse_json_obj(resp2.choices[0].message.content or "") or {}
                    if str(d2.get("answer", "")).strip():
                        answer = str(d2.get("answer", ""))
                        reasoning = str(d2.get("reasoning", reasoning))
                        round_rec["format_fix"] = {"issue": issue, "fixed_answer": answer[:80]}
                except Exception:
                    pass
            round_rec["calls"] = []
            trace.append(round_rec)
            return {"answer": answer, "reasoning": reasoning,
                    "tools_used": tools_used, "rounds": rnd, "trace": trace}
        call_recs = []
        for call in (d.get("calls") or [])[:3]:
            tool = call.get("tool", "")
            args = call.get("args", {}) or {}
            if tool not in _TOOLS_V3:
                call_recs.append({"tool": tool, "args": args, "obs": "[invalid tool, skipped]"})
                continue
            try:
                obs = _dispatch_v3(idx, hier, tool, args)
            except Exception as e:
                obs = f"[{tool} error: {e}]"
            # 证据逐行去重后注入(Harness借鉴): 已出现过的记录不再重复占上下文
            evidence.append(f"### {_dedup_obs(obs, seen_lines)}")
            tools_used.append(tool)
            # 完整记录该次调用: 模型填的 keywords / t_start / t_end + 返回观察
            call_recs.append({
                "tool": tool,
                "keywords": args.get("keywords", ""),
                "t_start": args.get("t_start"),
                "t_end": args.get("t_end"),
                "obs": obs[:1500]})
        round_rec["calls"] = call_recs
        # 饱和统计: 本轮 seen_lines 净增 <3 行视为低信息轮
        new_lines = len(seen_lines) - round_rec.get("_seen_before", 0)
        round_rec["new_info_lines"] = new_lines
        low_info_rounds = (low_info_rounds + 1) if new_lines < 3 else 0
        trace.append(round_rec)
    return {"answer": "", "reasoning": "no answer", "tools_used": tools_used,
            "rounds": max_rounds, "trace": trace}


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
    ap.add_argument("--max_rounds", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only_idx", default="", help="调试: 只跑白名单index的JSON数组文件")
    ap.add_argument("--shard", default="", help="i/k 分片并行(纯加速,不改逻辑)")
    ap.add_argument("--day_offset", type=float, default=None,
                    help="检索索引时间偏移。day=86400(单日归零), week=0(多天用绝对秒)。"
                         "默认按 mode 自动选。")
    ap.add_argument("--no_hier", action="store_true",
                    help="关闭超图层级检索工具(消融C1): 退回纯平表工具集")
    ap.add_argument("--sp_dir", type=str, default=None,
                    help="通道B(structured_perception.jsonl)单独来源目录/文件。"
                         "week 用: 超图从 full_bg(全7天facts), 通道B从 week_v3(全7天), 各取所长。")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    client = OpenAI()
    # day: 单日, 减86400归零; week: 多天(D1-D7), 用绝对秒(day_offset=0) 保证索引内部自洽
    day_offset = args.day_offset
    if day_offset is None:
        day_offset = 0.0 if args.mode == "week" else 86400.0
    idx = SPIndexV2(args.working_dir, day_offset=day_offset, sp_dir=args.sp_dir)
    # 超图层级检索(C1): 默认开; --no_hier 关掉做消融(退回纯平表工具集)
    hier = None
    if not args.no_hier:
        try:
            hier = HierIndex(args.working_dir, day_offset=day_offset)
            print(f"HierIndex: emb={hier.has_emb} topics={len(hier.topic_ids)} "
                  f"eps={len(hier.ep_ids)} facts={len(hier.fact_ids)}")
        except Exception as e:
            print(f"HierIndex 加载失败, 退回平表: {e}")
    print(f"索引v3(复用v2): {idx.stats}")

    # week: 构造 DayN↔秒区间映射(公平的坐标常识, 非GT)。fact.temporal DAY_n 落在 [n*86400, (n+1)*86400)
    # (day_offset=0 绝对秒)。题目文本自带的 "Day N" 是公平题面信息, 用它引导模型限定 t_start/t_end。
    # month专属 hint: 第三人称长期旅行(非第一人称日常/游戏), 问题多跨全程 + 大量"how many times"计数题。
    # 引导: 先用CHAPTER MAP+search_episodes粗定位相关城市/阶段 -> 拿到时间段 -> 在段内精查/计数, 避免全程盲搜6万fact。
    def _week_day_hint(qtext):
        base = ("\n============================================================\n"
                "TRIP LAYOUT & STRATEGY (IShowSpeed's month-long China trip, ~22 streams, one long "
                "cumulative timeline HH:MM:SS). The trip visits MANY cities/venues over weeks. "
                "Most questions span the WHOLE trip and ask 'how many times / in which places / the "
                "order of ...' across the entire journey.\n"
                "HOW TO ANSWER EFFICIENTLY (do NOT keyword-search the whole 6h+ timeline blindly):\n"
                "  1. Read the CHAPTER MAP above to see the trip's structure (which stream/city covers what).\n"
                "  2. Use search_episodes(keywords) to find EVERY segment relevant to the question and "
                "get each segment's [t0~t1] time span.\n"
                "  3. For COUNTING ('how many times') questions: collect ALL relevant segments across the "
                "trip first, then count_events / read facts_in_range within each — do NOT stop at the first hit.\n"
                "  4. For ORDER/TIMELINE questions: gather the timestamp of each referenced event, then order them.\n"
                "  5. Bound later tool calls with t_start/t_end (\"HH:MM:SS\") to the located segments to cut noise.\n"
                "The subject is THE STREAMER (Speed), third-person; phrase your grounding accordingly.\n"
                "============================================================\n")
        return base
    want = {t.strip() for t in args.qtypes.split(",") if t.strip()}
    gt = [q for q in json.load(open(args.gt))
          if not want or q.get("question_type") in want]
    # --only_idx: 调试用, 只跑白名单index(JSON数组文件)
    if getattr(args, "only_idx", None):
        keep = set(json.load(open(args.only_idx)))
        gt = [q for q in gt if q.get("index") in keep]
    # --shard i/k: 仅按index取模分片(纯并行加速, 不改任何工具/prompt/检索逻辑, 不影响消融公平性)
    if args.shard:
        si, sk = (int(x) for x in args.shard.split("/"))
        gt = [q for j, q in enumerate(gt) if j % sk == si]
    if args.limit > 0:
        gt = gt[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    tag = "_".join(sorted(w.replace(" ", "") for w in want)) or "all"
    if args.shard:
        tag = f"{tag}_sh{args.shard.replace('/', '_')}"
    out_path = os.path.join(args.out_dir, f"{args.mode}_{tag}.jsonl")
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(json.loads(line)["index"])
            except Exception:
                pass
    f = open(out_path, "a", encoding="utf-8")
    trace_path = os.path.join(args.out_dir, f"{args.mode}_{tag}_trace.jsonl")
    ftrace = open(trace_path, "a", encoding="utf-8")
    for q in gt:
        if q["index"] in done:
            continue
        try:
            r = agentic_answer_v3(client, args.answer_model, idx, q["question"],
                                  max_rounds=args.max_rounds,
                                  qtype=q.get("question_type", ""),
                                  day_hint=_week_day_hint(q["question"]),
                                  hier=hier)
        except Exception as e:
            r = {"answer": "", "reasoning": f"error {e}", "tools_used": []}
        rec = {"index": q["index"], "question": q["question"],
               "answer": q["answer"], "question_type": q.get("question_type"),
               "pred": {"answer": r["answer"], "reasoning": r["reasoning"],
                        "tools_used": r["tools_used"]}}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        # 完整 ORA 轨迹写独立 trace 文件(每题: 每轮模型选了什么工具/填的t_start-t_end/返回)
        # 供人工审查模型决策过程, 不进官方评测的主结果文件。
        trace_rec = {"index": q["index"], "question": q["question"],
                     "question_type": q.get("question_type"),
                     "gt": q["answer"], "pred_answer": r["answer"],
                     "trace": r.get("trace", [])}
        ftrace.write(json.dumps(trace_rec, ensure_ascii=False) + "\n")
        ftrace.flush()
        print(f"[{q['index']}] ({q.get('question_type')}) "
              f"pred={r['answer'][:30]!r} GT={str(q['answer'])[:25]!r} "
              f"tools={len(r['tools_used'])}", flush=True)
    f.close()
    ftrace.close()
    print(f"预测 -> {out_path} (官方 eval_acc.py 格式)")
    print(f"调用轨迹 -> {trace_path} (每题完整ORA过程, 含每次工具调用的keywords/t_start/t_end/返回)")


if __name__ == "__main__":
    main()
