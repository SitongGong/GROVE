"""【merge4 solver】= merge2 骨架 + search_entities(弱引导) + harness去重 + 保守Unable引导。

merge3 消融实测(304题EPM+HLD公平子集): merge3 56.6% < merge2 58.9%, 净退步全在 EPM。
诊断(逐题):
  - search_entities 在"物体位置/属性/状态/文本"类题上确有真实增益(灯开没开/门开没开/椅子颜色
    /镜子上方是什么 → 通道B物体清单强项, 12/17 进步题靠它)。
  - 但 merge3 有两处伤害 EPM:
    a) TOOLS_DOC 里 "PREFER search_entities ... free-text summaries BLUR" 的激进措辞, 让模型
       过度自信地基于零散物体清单猜"具体选项", 压制了 merge2 原本"检索不到→答 Unable"的保守性
       (退步题里大量 GT=Unable answer 被猜成具体项: qid319/353/368/301/340/344...)。
    b) 部分题模型不检索直接猜(qid37/183/202/249: X在拿起前在哪 / 用什么照镜子 → merge2 会
       检索到正确位置, merge3 直接猜错)。

merge4 修法(增量, 不覆盖 merge2/merge3):
  1. search_entities 保留, 但**弱引导**: 客观描述它读结构化物体/文本清单, 不用 "PREFER/BLUR"
     等压制性措辞, 与其它 search 工具平级由模型自选。
  2. **保守 Unable 引导**(不透露题型, 按证据充分性): 若 options 含 "Unable to answer"(或等价
     否定项), 且检索到的证据**不直接支持任何具体选项**, 选该否定项 —— 不要在证据不足时硬猜具体项。
  3. 保留 harness 逐行去重(去重本身无害, 省上下文)。
  4. 其余(option-aware query 规划 / calls[:1] / 过度检索有害引导 / get_recent) 完全同 merge2。
配套: --solver merge4 (--max_rounds 3)
"""
from __future__ import annotations
from hypervideo.agentic_tools import HyperToolBank
from hypervideo.mmlifelong_week_retrieval_v2 import _parse_llm_json

TOOLS_DOC = """\
You are given (below) the VIDEO SCALE and the full EPISODE SKELETON (each episode's short
summary, numbered #1..#N). Tools:
  get_recent_episodes   - full detail (summary+description) of the LAST few episodes (the
        most recent activity before the question moment). (No args.)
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

Strategy (WHEN to retrieve — read carefully, over-retrieving HURTS):
- The SKELETON (whole chronological list) + get_recent_episodes (recent full detail) ALREADY
  answer most OVERALL / SEQUENCE / PATTERN / STATE / "what was I just doing" / "what happened
  recently" questions. For these, ANSWER DIRECTLY — do NOT call any search tool.
- Answer about the current / recent / latest moment, or the recent activity -> get_recent_episodes.
  A specific detail somewhere in the video -> a search tool. If the recent activity (or the skeleton)
  already shows the answer, ANSWER — do not search further.
- Call a search tool ONLY when a SPECIFIC detail (a particular object, name, count, WHERE an object
  was, or exact on-screen text EARLIER in the video) is genuinely missing from skeleton + recent.
  For a concrete object's exact location / count / colour / state or on-screen text, search_entities
  reads a structured object+text inventory; for narrative/causal detail use fact/episode search.
- VERIFYING A CLAIM (option asserts something / "Unable to answer" option): retrieve direct
  evidence; if none supports it, prefer the negative option; never guess unsupported options."""

ROUND_PROMPT = """\
You answer a question about a video using a memory graph (Topic>Episode>Fact).

{tools}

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
- If the skeleton (and any retrieved evidence) already supports one option — ESPECIALLY for
  overall / sequence / state / recent-activity questions — ANSWER NOW. Do NOT retrieve just to
  be safe; over-retrieval makes the answer WORSE.
- Retrieve ONLY when a specific detail you need is genuinely missing. Prefer get_recent_episodes
  for recent activity; use a search tool for a specific detail elsewhere in the video. When the
  missing detail is where/what/colour/state of a concrete object, search_entities is one option.
- output to gather: {{"action":"tools","calls":[{{"tool":"<name>","args":{{...}}}}]}}
    search_* args: {{"semantic_query":"...","keywords":"..."}} ; get_recent_episodes args: {{}}
- output to answer: {{"action":"answer","answer":"<exact text of ONE listed option>","reasoning":"<one sentence>"}}
- On the final round you MUST answer with one listed option.
Output STRICT JSON only."""

_SEARCH_TOOLS = {"search_fact_only", "search_episode_fact", "search_hierarchical", "search_entities"}
_RECENT_TOOLS = {"get_recent_episodes", "get_recent_captions"}
_ALL_TOOLS = _SEARCH_TOOLS | _RECENT_TOOLS


async def _dispatch(bank, tool, args, question):
    if tool == "get_recent_episodes":
        return bank.get_recent_episodes()
    if tool == "get_recent_captions":
        return bank.get_recent_captions()
    sq = args.get("semantic_query") or args.get("query") or question
    kw = args.get("keywords", "") or ""
    if tool == "search_entities":
        return bank.search_entities(keywords=kw, semantic_query=sq)   # 同步, 读通道B
    if tool in _SEARCH_TOOLS:
        return await bank.__getattribute__(tool)(sq, kw)
    return f"[unknown tool {tool}]"


async def agentic_answer(question, options_text, bank: HyperToolBank, llm, max_rounds=3):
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
            for ln in obs[:3000].splitlines():
                key = ln.strip()
                if key and key not in seen_lines:
                    seen_lines.add(key); new_lines.append(ln)
            deduped = "\n".join(new_lines) if new_lines else "(all evidence already seen)"
            evidence_blocks.append(f"### {tool} ->\n{deduped}")
            history.append(tool)
    return {'answer': '', 'reasoning': 'no answer', 'tools_used': history, 'rounds': max_rounds,
            'retrieved_context': "\n\n".join(evidence_blocks)[:6000]}
