"""【SB solver】喂和 SB _handle_backward(86%) 完全相同的内容 + 模型自主选工具。

内容由入口(streamingbench_hyper_retrieval.py)用 _build_episode_blocks / _get_recent_captions_before
组装好传进来(和 86% 字节一致),solver 只负责"按 scheme 分配 固定喂 vs 工具 + agentic 决策"。

方案(summary=all_eps 骨架 永远固定喂):
  scheme=1 全固定喂: 固定喂[all_eps + nearby_episode + recent_caption]; 工具只 search。            (250题 84.8%)
  scheme=2: 固定喂[all_eps + recent_caption]; get_recent_episodes 工具=nearby_episode。           (250题 84.4%)
  scheme=3: 固定喂[all_eps]; get_recent_episodes 工具=recent_caption+nearby_episode(揉一起)。     (250题 70%, 模型常不调)
  scheme=4 (merge2风格): 固定喂[all_eps]; 两个独立工具 get_recent_caption / get_recent_episode,
            一轮可并用多工具, max_rounds=3(最多2次检索), 强引导 perception 题先调 get_recent_caption。
配套: streamingbench_hyper_retrieval.py --retrieval_mode sb_s1/s2/s3/s4
"""
from __future__ import annotations
from hypervideo.agentic_tools import HyperToolBank
from hypervideo.mmlifelong_week_retrieval_v2 import _parse_llm_json

_SEARCH_TOOLS = {"search_fact_only", "search_episode_fact", "search_hierarchical"}
_SEARCH_DOC = "  search_fact_only / search_episode_fact / search_hierarchical (semantic_query, keywords) — hypergraph search."
_GET_RECENT_DOC = {
    2: "  get_recent_episodes — full detail of the most recent episodes. (No args.)",
    3: "  get_recent_episodes — most recent frame captions AND recent episode details. (No args.)",
}

ROUND_PROMPT = """\
You are a StreamingBench Real-Time Visual Understanding QA assistant. Answer the MCQ from the evidence.
Task types: Object/Action/Attribute Perception, Spatial Understanding, Counting, Event/Text-Rich
Understanding, Causal/Prospective Reasoning, Clips Summarize. The answer is almost always in the
recent scene (RECENT_CAPTIONS) — what is on screen at the question moment.

{tools_block}

QUESTION: {question}
OPTIONS:
{options_block}

{fixed}
------------------------------------------------------------
RETRIEVED_EVIDENCE (from your tool calls; empty until you call one)
------------------------------------------------------------
{evidence}

DECISION RULES:
- ANSWER IMMEDIATELY when the evidence lets you pick exactly one option (it usually does).
- Request a tool ONLY when a specific needed detail is genuinely NOT in the evidence yet.
  DO NOT retrieve just to be safe — extra retrieval usually HURTS.
- FINAL round: you MUST answer; best-supported guess from partial evidence, never refuse. Never fabricate.

Round {round}/{max_rounds}. Output STRICT JSON only, one of:
  {{"decision":"answer","answer":"<the option LETTER A/B/C/D...>","reasoning":"<one sentence>"}}
  {{"decision":"need_retrieval","calls":[{{"tool":"<name>","args":{{...}}}}]}}
    (get_recent_caption / get_recent_episode / get_recent_episodes args: {{}}; search_* args: {{"semantic_query":"...","keywords":"..."}})"""


def _fixed_blocks(scheme, all_eps, nearby_ep, recent_cap, cur_perc=""):
    b = [("ALL_EPISODE_SUMMARIES (chronological skeleton up to the question moment)", all_eps)]
    if scheme == 1:
        b.append(("NEARBY_EPISODES (most recent episodes, full detail)", nearby_ep))
        b.append(("RECENT_CAPTIONS (frame captions = the scene at the question moment, PRIMARY evidence)", recent_cap))
    elif scheme == 2:
        b.append(("RECENT_CAPTIONS (frame captions = the scene at the question moment, PRIMARY evidence)", recent_cap))
    elif scheme == 13:
        # s13 (2026-07-18 = SB版rt3): s7骨架 + 固定喂 RECENT_CAPTIONS + 通道B当下结构化感知。
        # 移植OVO rt3的第二招: 通道B物体清单/OCR/事件, 对Counting/Text-Rich题精确计数。
        b.append(("RECENT_CAPTIONS (frame captions = the scene at the question moment, PRIMARY evidence)", recent_cap))
        if cur_perc:
            b.append(("STRUCTURED_PERCEPTION (machine-extracted object inventory with exact counts/"
                      "attributes/locations, on-screen TEXT, atomic events — same moment; use it for "
                      "COUNTING / text-reading / attribute questions where prose captions blur numbers)", cur_perc))
    # scheme 3/4/7: 只固定喂 summary 骨架(caption走工具)
    return "\n".join(f"------------------------------------------------------------\n{t}\n------------------------------------------------------------\n{c}\n" for t, c in b)


def _tools_and_allowed(scheme):
    if scheme == 4:
        block = ("Tools (you MAY call MULTIPLE in one round, e.g. get_recent_caption + get_recent_episode together):\n"
                 "  get_recent_caption  — second-level frame captions = the scene at the question moment.\n"
                 "                        FOR PERCEPTION QUESTIONS (object/action/attribute/spatial/text/count/event)\n"
                 "                        CALL THIS FIRST — the answer is almost always in the current scene. (args {})\n"
                 "  get_recent_episode  — full detail (summary+description) of the most recent episodes. (args {})\n"
                 + _SEARCH_DOC)
        return block, set(_SEARCH_TOOLS) | {"get_recent_caption", "get_recent_episode"}, 3
    if scheme == 5:
        # 方案4改进版：caption 是主力，episode 只在 caption 明显不足时单独调（数据显示并用 episode 错一半）
        block = ("Tools — get_recent_caption is your PRIMARY tool:\n"
                 "  get_recent_caption  — second-level frame captions = the scene at the question moment.\n"
                 "                        FOR ANY PERCEPTION QUESTION (object/action/attribute/spatial/text/count/event)\n"
                 "                        CALL THIS FIRST AND ALONE — the answer is almost always in the current scene.\n"
                 "                        Do NOT call it twice; one call returns the full recent window. (args {})\n"
                 "  get_recent_episode  — ONLY if get_recent_caption clearly does NOT contain the answer and you need\n"
                 "                        broader recent context. Do NOT call it together with get_recent_caption. (args {})\n"
                 + _SEARCH_DOC)
        return block, set(_SEARCH_TOOLS) | {"get_recent_caption", "get_recent_episode"}, 2
    if scheme == 6:
        # 方案5再进一步：彻底去除 get_recent_episode 工具，只留 caption（主力）+ search（回溯）
        block = ("Tools — get_recent_caption is your PRIMARY tool:\n"
                 "  get_recent_caption  — second-level frame captions = the scene at the question moment.\n"
                 "                        FOR ANY PERCEPTION QUESTION (object/action/attribute/spatial/text/count/event)\n"
                 "                        CALL THIS FIRST AND ALONE — the answer is almost always in the current scene.\n"
                 "                        Do NOT call it twice; one call returns the full recent window. (args {})\n"
                 + _SEARCH_DOC)
        return block, set(_SEARCH_TOOLS) | {"get_recent_caption"}, 2
    if scheme == 7:
        # 方案4的最小改动版：保留方案4验证可跑通的句式，只(1)去掉get_recent_episode工具
        # (2)去掉"鼓励并用episode"那句。不加任何新的否定措辞。防重复在 calls 循环里做。
        block = ("Tools (call get_recent_caption to see the current scene, then answer):\n"
                 "  get_recent_caption  — second-level frame captions = the scene at the question moment.\n"
                 "                        FOR PERCEPTION QUESTIONS (object/action/attribute/spatial/text/count/event)\n"
                 "                        CALL THIS FIRST — the answer is almost always in the current scene. (args {})\n"
                 + _SEARCH_DOC)
        return block, set(_SEARCH_TOOLS) | {"get_recent_caption"}, 3
    if scheme == 12:
        # s12 (2026-07-17 用户原则): 完整工具面板 + 中性介绍, 模型自行选择, 不偏置任何工具。
        block = ("Tools — the full panel below is available; choose whichever fits the question "
                 "(you MAY call up to TWO tools in one round when they are complementary):\n"
                 "  get_recent_caption  — second-level frame captions of the scene at the question moment,\n"
                 "                        plus a structured perception log (object counts/attributes/locations,\n"
                 "                        on-screen TEXT, atomic events) of the same moment. (args {})\n"
                 "  get_recent_episode  — summary + full description of the most recent episodes\n"
                 "                        (the broader activity this moment belongs to). (args {})\n"
                 "  search_entities     — point-lookup over the structured perception log of the WHOLE video:\n"
                 "                        objects/TEXT/events at EARLIER moments. (args {\"keywords\":\"...\"})\n"
                 "  search_fact_only / search_episode_fact / search_hierarchical — semantic search over the\n"
                 "                        memory graph for earlier narrative details. (args {\"semantic_query\":\"...\",\"keywords\":\"...\"})\n")
        return block, set(_SEARCH_TOOLS) | {"get_recent_caption", "get_recent_episode", "search_entities"}, 2
    if scheme == 10:
        # s10 (2026-07-16 用户指示): 加通道B工具 + 删重复工具。
        # 实测依据: s7 全量2500题中 search_fact_only/episode_fact/hierarchical 调用次数=0(纯死重),
        # get_recent_caption 2014题/正确率77.2%。故: 三个 search 全删;
        # get_recent_caption 返回追加通道B当下结构化感知(同 s9); 新增 search_entities
        # (通道B历史点查: 物体/OCR文本/事件, Prior 回溯题用)。
        block = ("Tools (call get_recent_caption to see the current scene, then answer):\n"
                 "  get_recent_caption  — second-level frame captions PLUS a structured perception log of the\n"
                 "                        scene at the question moment (object inventory with count/attributes/\n"
                 "                        location, on-screen TEXT, atomic events).\n"
                 "                        FOR PERCEPTION QUESTIONS (object/action/attribute/spatial/text/count/event)\n"
                 "                        CALL THIS FIRST — the answer is almost always in the current scene. (args {})\n"
                 "  search_entities     — point-lookup over the structured perception log of the WHOLE video so far:\n"
                 "                        object inventory, on-screen TEXT and atomic events at EARLIER moments.\n"
                 "                        Use it when the question needs a specific object/text/count from EARLIER\n"
                 "                        in the video (not the current scene). (args {\"keywords\":\"concrete terms\"})\n")
        return block, {"get_recent_caption", "search_entities"}, 3
    if scheme == 9:
        # s9 = s7 唯一改动: get_recent_caption 的返回追加通道B当下结构化感知窗
        # (物体清单/屏幕文本/原子事件, cutoff前最后~12s)。句式照抄 s7, 不加新否定措辞。
        block = ("Tools (call get_recent_caption to see the current scene, then answer):\n"
                 "  get_recent_caption  — second-level frame captions PLUS a structured perception log of the\n"
                 "                        scene at the question moment (object inventory with count/attributes/\n"
                 "                        location, on-screen TEXT, atomic events).\n"
                 "                        FOR PERCEPTION QUESTIONS (object/action/attribute/spatial/text/count/event)\n"
                 "                        CALL THIS FIRST — the answer is almost always in the current scene. (args {})\n"
                 + _SEARCH_DOC)
        return block, set(_SEARCH_TOOLS) | {"get_recent_caption"}, 3
    if scheme == 8:
        # 实验4: 去掉 get_recent_caption, 改用 get_recent_episode(最近N个episode)代替当前画面
        block = ("Tools (call get_recent_episode to see the most recent activity, then answer):\n"
                 "  get_recent_episode  — summary + full description of the most recent episodes\n"
                 "                        (the activity/scene around the question moment).\n"
                 "                        CALL THIS FIRST — the answer is usually in the recent activity. (args {})\n"
                 + _SEARCH_DOC)
        return block, set(_SEARCH_TOOLS) | {"get_recent_episode"}, 3
    has_gr = scheme in (2, 3)
    block = "You MAY call tools for more evidence:\n" + (_GET_RECENT_DOC.get(scheme, "") + "\n" if has_gr else "") + _SEARCH_DOC
    return block, set(_SEARCH_TOOLS) | ({"get_recent_episodes"} if has_gr else set()), 1


async def agentic_answer(question, options_text, bank: HyperToolBank, llm, max_rounds=2, task_type="",
                         scheme=1, all_eps="", nearby_ep="", recent_cap="", cur_perc=""):
    fixed = _fixed_blocks(scheme, all_eps, nearby_ep, recent_cap, cur_perc)
    if scheme == 13:
        # s13: caption+通道B都已固定喂, 工具只留 search(回溯历史), 无需再调caption
        tools_block = "You MAY call a search tool if a specific detail is missing:\n" + _SEARCH_DOC
        allowed, max_calls = set(_SEARCH_TOOLS), 1
    else:
        tools_block, allowed, max_calls = _tools_and_allowed(scheme)
    evidence_blocks = []; history = []
    for rnd in range(1, max_rounds + 1):
        ev = "\n\n".join(evidence_blocks) or "(none)"
        prompt = ROUND_PROMPT.format(tools_block=tools_block, question=question, options_block=options_text,
            fixed=fixed, evidence=ev[:7000], round=rnd, max_rounds=max_rounds)
        if scheme in (4, 5, 6) and rnd == 1:
            prompt += "\n(Round 1: for a perception question, FIRST call get_recent_caption ALONE to see the current scene.)"
        if scheme in (7, 9, 10) and rnd == 1:
            prompt += "\n(Round 1: for a perception question, FIRST call get_recent_caption to see the current scene.)"
        if scheme == 8 and rnd == 1:
            prompt += "\n(Round 1: FIRST call get_recent_episode to see the most recent activity.)"
        if [t for t in history if t in _SEARCH_TOOLS]:
            prompt += "\n(Already searched — answer now unless a DIFFERENT specific detail is missing.)"
        force = (rnd == max_rounds)
        if force:
            prompt += "\nFINAL round — output decision=answer with one option letter."
        resp = await llm.best_model_func_raw(llm.best_model_name, prompt, system_prompt=None, history_messages=[])
        d = _parse_llm_json(resp or "") or {}
        if d.get('decision') == 'answer' or force:
            _ans = str(d.get('answer', '')).strip()
            # 兜底：force 轮若解析不出答案(空答案 bug)，用已有证据+固定内容强制再问一次只要字母，
            # 避免交白卷(方案7 实测空答案曾把真实 83% 压到 70%)。
            if force and not _ans:
                _ev = ("\n\n".join(evidence_blocks) or "(none)")[:7000]
                _fb = (f"Answer this StreamingBench question with EXACTLY one option letter (A/B/C/D).\n"
                       f"Question: {question}\n{options_text}\n\n"
                       f"RECENT SCENE / EVIDENCE:\n{recent_cap[:3000]}\n{_ev}\n\n"
                       f'Output STRICT JSON: {{"answer":"<LETTER>"}}')
                try:
                    _r2 = await llm.best_model_func_raw(llm.best_model_name, _fb, system_prompt=None, history_messages=[])
                    _d2 = _parse_llm_json(_r2 or "") or {}
                    _ans = str(_d2.get('answer', '')).strip() or _ans
                except Exception:
                    pass
            return {'answer': _ans, 'reasoning': d.get('reasoning', ''),
                    'tools_used': history, 'rounds': rnd}
        for call in (d.get('calls') or [])[:max_calls]:
            tool = call.get('tool', '')
            if tool not in allowed:
                continue
            # 方案5/6 防重复：caption/episode 取数工具调过就不再重复调（数据显示重复纯浪费）
            # 注意：方案7 不在此列 —— 防重复会偶发吃掉调用导致空答案(实测39个空答案,真实83.4%被压到70.4%)
            if scheme in (5, 6) and tool in ("get_recent_caption", "get_recent_episode") and tool in history:
                continue
            if scheme == 12 and tool == "get_recent_caption":
                obs = "RECENT_CAPTIONS:\n" + recent_cap
                try:
                    _sp = bank.get_current_perception(last_sec=12.0)
                except Exception:
                    _sp = ""
                if _sp:
                    obs += "\n\nSTRUCTURED_PERCEPTION:\n" + _sp
            elif tool == "search_entities":
                a = call.get('args', {}) or {}
                try:
                    obs = bank.search_entities(keywords=a.get('keywords','') or '',
                                               semantic_query=a.get('semantic_query','') or question)
                except Exception as e:
                    obs = f"[search_entities error: {e}]"
            elif tool == "get_recent_caption":
                obs = "RECENT_CAPTIONS:\n" + recent_cap
                if scheme in (9, 10):
                    try:
                        _sp = bank.get_current_perception(last_sec=12.0)
                    except Exception:
                        _sp = ""
                    if _sp:
                        obs += "\n\nSTRUCTURED_PERCEPTION (same moment, machine-extracted object/text/event log):\n" + _sp
            elif tool == "get_recent_episode":
                obs = "RECENT_EPISODES:\n" + nearby_ep
            elif tool == "get_recent_episodes":
                obs = (("RECENT_CAPTIONS:\n" + recent_cap + "\n\n") if scheme == 3 else "") + "RECENT_EPISODES:\n" + nearby_ep
            else:
                if tool in _SEARCH_TOOLS and tool in history:
                    alt = [t for t in _SEARCH_TOOLS if t not in history]
                    if alt: tool = alt[0]
                a = call.get('args', {}) or {}
                sq = a.get('semantic_query') or a.get('query') or question
                kw = a.get('keywords', '') or ''
                try:
                    obs = await bank.__getattribute__(tool)(sq, kw)
                except Exception as e:
                    obs = f"[{tool} error: {e}]"
            evidence_blocks.append(f"### {tool} ->\n{str(obs)[:2500]}")
            history.append(tool)
    return {'answer': '', 'reasoning': 'no answer', 'tools_used': history, 'rounds': max_rounds}
