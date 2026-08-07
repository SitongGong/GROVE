"""【merge4rt solver】= merge4 原样 + rtb 的 CURRENT/PAST 自主判断与 get_recent_captions。

动机(2026-07-16 用户): Review 可能质疑同一数据集(OVO)不同子集用差别很大的 prompt/工具。
本 solver 把 backward 最优的 merge4(67.35% 全量)与 realtime 较优的 rtb 融合成**一套**
TOOLS_DOC + 一套 ROUND_PROMPT, 所有题(backward+realtime)走完全相同的 prompt:
不按 task 分流、不硬编码工具白名单, 模型根据问题特点自己判断该用哪个工具/该不该检索。

与 merge4 的差异(仅增量):
  1. 工具集 + get_recent_captions(问题时刻前~10s 秒级帧 caption, realtime 当前画面题主证据)
     + get_global_captions(全视频分钟级窗口摘要, 预测/全局题用)。
  2. Strategy 前置一个 FIRST-decide: CURRENT-moment 题 -> get_recent_captions 优先且不 search
     (rtb 实证: 检索稀释当下感知, realtime 上 search 通常有害);
     PAST-moment 题 -> merge4 原策略(骨架直答 / recent / 四种 search 三级)。
  3. 保留 rtb 的题型说明段(通用参考, 所有题看到同一段, 不透露当前题的类型标签)。
其余(骨架底座 build_baseline_context / Unable 保守引导 / search_entities 弱引导 /
harness 逐行去重 / calls[:1] / 过度检索有害引导) 与 merge4 完全一致。

签名兼容 rtb 入口分支(task_type/video_path/t_now_sec/vlm_* 均透传不用, 不进 prompt)。
配套: --solver merge4rt (--max_rounds 3); realtime 图目录按 rtb 路由(入口已适配)。
"""
from __future__ import annotations
from typing import Optional

from hypervideo.agentic_tools import HyperToolBank
from hypervideo.mmlifelong_week_retrieval_v2 import _parse_llm_json

TOOLS_DOC = """\
You are given (below) the VIDEO SCALE and the full EPISODE SKELETON (each episode's short
summary, numbered #1..#N). Tools:
  get_recent_captions   - second-level frame captions of the last ~10s before the question moment,
        plus the window-level summary of that segment (the literal CURRENT on-screen scene,
        finest detail: objects, attributes, on-screen text, spatial layout). (No args.)
  get_recent_episodes   - full detail (summary+description) of the LAST few episodes (the
        most recent activity before the question moment). (No args.)
  get_global_captions   - minute-level window summaries of the WHOLE video so far (coarse global
        context; useful for prediction / questions needing the broader storyline). (No args.)
  search_fact_only(semantic_query, keywords)     - global search over atomic facts (precise detail).
  search_episode_fact(semantic_query, keywords)  - locate the scene first, then its facts.
  search_hierarchical(semantic_query, keywords)  - top-down topic->episode->fact (broad/vague).
  search_entities(keywords)  - point-lookup over a structured per-moment perception log: object
        inventory ("[time] Nx object [attributes] @location"), on-screen TEXT, and atomic events.
        One option among the search tools; handy for a concrete object's location / count / colour
        / state, or exact on-screen text at an earlier moment. keywords = concrete object/text terms.

PLAN THE QUERY for the search tools (do NOT copy the question verbatim). You MUST EXPAND the query using
the OPTIONS so retrieval covers EVERY alternative answer:
  - semantic_query: ONE natural-language, event-level phrase merging the concrete objects/
    actions/relations from the question AND ALL options.
  - keywords: ONLY concrete, visually-groundable terms from question AND options (objects /
    physical actions / spatial-or-state cues), comma-separated. For an ABSTRACT option, use its
    concrete visual proxy (e.g. "sorting clothes" -> "pick up clothes, place clothes"). Do NOT include
    abstract/meta words (primary, main, sequence, purpose), option letters, or full sentences.
Few-shot (option-aware):
  Q "Who did I talk to when chopping eggplants?" (opts: brown/green/blue/white shirt)
     -> semantic_query="the person and their shirt color the camera-wearer talked to while chopping eggplants"
        keywords="person, talking, brown shirt, green shirt, blue shirt, white shirt"
  Q "Main ingredients and tools used?" (opts: knife / fork / measuring cup, pan, spoon / plate / bowl)
     -> semantic_query="the ingredients handled and the cooking tools or containers used: knife, fork, measuring cup, pan, spoon, plate, bowl"
        keywords="peas, water, salt, knife, fork, measuring cup, pan, spoon, plate, bowl"
  Q "Primary sequence of actions?" (opts: cooking / cleaning / assembling / organizing / moving)
     # abstract options -> concrete visual proxies
     -> semantic_query="the recurring sequence of actions: cooking, cleaning, assembling, organizing, or moving objects"
        keywords="wash, cut, stir, scrub, rinse, wipe, align, fasten, sort, fold, carry, place"

Strategy (WHEN to retrieve — read carefully, over-retrieving HURTS).
FIRST decide from the question itself: does it ask about the CURRENT/LATEST moment, or about the PAST?

A) CURRENT-MOMENT question — it asks what is happening / on screen / the latest state RIGHT NOW
   (an object/action/attribute/count/on-screen-text/spatial-layout visible at the question moment),
   or what will happen NEXT from the current context.
   - CALL get_recent_captions FIRST — the last ~10s of fine frame captions plus the window-level
     summary is the PRIMARY evidence. If you also need slightly broader recent context (what
     activity this moment belongs to), CALL get_recent_episodes too; for a prediction that needs
     the broader storyline, get_global_captions.
   - Retrieval (search_*) almost never helps a current-moment question and usually HURTS — do NOT
     call search tools for it. Answer from recent captions (+ recent/global context).

B) PAST-MOMENT question — the answer is in HISTORY, NOT on the current screen.
   - NEVER call get_recent_captions for a past question: it shows ONLY the last ~10 seconds,
     which is irrelevant to earlier events and will mislead you.
   - The SKELETON (whole chronological list) + get_recent_episodes (recent full detail) ALREADY
     answer most OVERALL / SEQUENCE / PATTERN / STATE / "what was I just doing" / "what happened
     recently" questions. For these, ANSWER DIRECTLY — do NOT call any search tool.
   - Call a search tool ONLY when a SPECIFIC detail (a particular object, name, count, WHERE an
     object was, or exact on-screen text EARLIER in the video) is genuinely missing from
     skeleton + recent. For a concrete object's exact location / count / colour / state or
     on-screen text, search_entities reads a structured object+text inventory; for narrative/
     causal detail use fact/episode search.

General: VERIFYING A CLAIM (option asserts something / "Unable to answer" option): retrieve direct
evidence; if none supports it, prefer the negative option; never guess unsupported options."""

ROUND_PROMPT = """\
You answer a question about a video using a memory graph (Topic>Episode>Fact).

{tools}

Question type reference (what each kind of question asks for):
- Spatial layout / positions of visible things; identifying visible objects and their
  relationships; colors, shapes, sizes, materials; the action happening now or just before;
  reading on-screen text/signs (copy VERBATIM); predicting what happens next — these concern
  the CURRENT moment.
- Questions about PAST events (what happened earlier, in what order, whether something ever
  appeared) — answer from episode details / retrieved facts, not the current scene.

Question: {question}
{options_block}

============================================================
ALL_EPISODE_SUMMARIES (chronological skeleton #1..#N)
============================================================
{all_eps}

============================================================
RETRIEVED_EVIDENCE (from your earlier tool calls)
============================================================
{evidence}

ANSWER RULES (critical):
- "answer" MUST be EXACTLY one of the options listed above — copy the full option text.
- NEVER output "Unable to answer"/"Cannot be determined"/"no evidence" UNLESS that exact
  choice literally appears in the options. Incomplete evidence is NOT a reason to refuse.
- BUT if one of the options IS "Unable to answer" (or an equivalent "none / cannot be
  determined" choice), that option is a REAL answer: choose it when your retrieved evidence does
  NOT directly support any of the concrete options. Do NOT guess a concrete option on a hunch when
  the evidence for it is absent — for such questions the honest "Unable to answer" is often correct.

Round {round}/{max_rounds}. Decide:
- FIRST: current-moment question with no evidence yet -> call get_recent_captions now.
- If the skeleton (and any retrieved evidence) already supports one option — ESPECIALLY for
  overall / sequence / state / recent-activity questions — ANSWER NOW. Do NOT retrieve just to
  be safe; over-retrieval makes the answer WORSE.
- Retrieve ONLY when a specific detail you need is genuinely missing. Prefer get_recent_episodes
  for recent activity; use a search tool for a specific PAST detail elsewhere in the video. When
  the missing detail is where/what/colour/state of a concrete object, search_entities is one option.
- output to gather: {{"action":"tools","calls":[{{"tool":"<name>","args":{{...}}}}]}}
    search_* args: {{"semantic_query":"...","keywords":"..."}} ; get_* args: {{}}
- output to answer: {{"action":"answer","answer":"<exact text of ONE listed option>","reasoning":"<one sentence>"}}
- On the final round you MUST answer with one listed option.
Output STRICT JSON only."""

_SEARCH_TOOLS = {"search_fact_only", "search_episode_fact", "search_hierarchical", "search_entities"}
_RECENT_TOOLS = {"get_recent_episodes", "get_recent_captions", "get_global_captions"}
_ALL_TOOLS = _SEARCH_TOOLS | _RECENT_TOOLS


async def _dispatch(bank, tool, args, question):
    import os as _os
    if tool == "get_recent_episodes":
        return bank.get_recent_episodes()
    if tool == "get_recent_captions":
        # RT_RECENT_SEC 环境变量可调窗口秒数(2026-07-17 敏感性实验; SB实测窗口3→10单调升未到顶)
        return bank.get_recent_captions(seconds=float(_os.environ.get("RT_RECENT_SEC", "10")))
    if tool == "get_global_captions":
        return bank.get_global_captions()
    sq = args.get("semantic_query") or args.get("query") or question
    kw = args.get("keywords", "") or ""
    if tool == "search_entities":
        return bank.search_entities(keywords=kw, semantic_query=sq)   # 同步, 读通道B
    if tool in _SEARCH_TOOLS:
        return await bank.__getattribute__(tool)(sq, kw)
    return f"[unknown tool {tool}]"


async def agentic_answer(question, options_text, bank: HyperToolBank, llm, max_rounds=3,
                         task_type="", video_path: Optional[str] = None, t_now_sec: float = 0.0,
                         vlm_base_url: str = "http://localhost:8000/v1",
                         vlm_model: str = "Qwen3-VL-8B-Instruct"):
    """merge4 主体原样; 多余签名为兼容 rtb 入口分支透传, 不进 prompt(不透露题型)。"""
    all_eps, _nearby = bank.build_baseline_context()
    evidence_blocks = []; history = []
    seen_lines = set()   # harness 逐行去重(去重无害)
    opt = f"Options:\n{options_text}" if options_text else ""
    for rnd in range(1, max_rounds + 1):
        ev = "\n\n".join(evidence_blocks) or "(none yet — answer from skeleton, or use a tool)"
        prompt = ROUND_PROMPT.format(tools=TOOLS_DOC, question=question, options_block=opt,
            all_eps=all_eps[:10000], evidence=ev[:8000], round=rnd, max_rounds=max_rounds)
        used = [t for t in history if t in _SEARCH_TOOLS]
        if used:
            prompt += f"\n(You already searched: {sorted(set(used))}. If searching again, pick a DIFFERENT mode.)"
        force = (rnd == max_rounds)
        if force:
            prompt += "\nThis is the FINAL round — you MUST output action=answer with one listed option."
        resp = await llm.best_model_func_raw(llm.best_model_name, prompt, system_prompt=None, history_messages=[])
        d = _parse_llm_json(resp or "") or {}
        if d.get('action') == 'answer' or force:
            return {'answer': str(d.get('answer', '')), 'reasoning': d.get('reasoning', ''),
                    'tools_used': history, 'rounds': rnd,
                    'retrieved_context': "\n\n".join(evidence_blocks)[:6000]}
        for call in (d.get('calls') or [])[:1]:
            tool = call.get('tool', '')
            if tool not in _ALL_TOOLS:
                continue
            if tool in _SEARCH_TOOLS and tool in history:
                alt = [t for t in _SEARCH_TOOLS if t not in history]
                if alt: tool = alt[0]
            try:
                obs = await _dispatch(bank, tool, call.get('args', {}) or {}, question)
            except Exception as e:
                obs = f"[{tool} error: {e}]"
            new_lines = []
            for ln in str(obs)[:3000].splitlines():
                key = ln.strip()
                if key and key not in seen_lines:
                    seen_lines.add(key); new_lines.append(ln)
            deduped = "\n".join(new_lines) if new_lines else "(all evidence already seen)"
            evidence_blocks.append(f"### {tool} ->\n{deduped}")
            history.append(tool)
    return {'answer': '', 'reasoning': 'no answer', 'tools_used': history, 'rounds': max_rounds,
            'retrieved_context': "\n\n".join(evidence_blocks)[:6000]}
