"""OVO-Bench backward 任务的类型化 skill (新增, 不改默认路径).

从 MM-Lifelong 验证过的 skill 原语零修改迁移:
  - ASI ("What does the person do AFTER <anchor>") -> anchor_forward_scan:
        锚定动作时刻 -> 按时间序列出后续 facts -> 匹配选项。
        = mmlifelong temporal_anchor(first_after) 同款原语。
  - HLD (选项含 "Unable to answer" 的幻觉陷阱题) -> premise_verify:
        先检索验证"前提事件是否真的发生", 无证据 -> 果断选 Unable to answer;
        有证据 -> 依证作答。= mmlifelong halluc_verify 同款原语。

与 _handle_backward_task 相同的返回 schema, 由 ovobench_hyper_retrieval
的 --use_skills 开关 dispatch (默认关, 原路径不变)。
"""
from __future__ import annotations

import json
import logging
import re
from typing import List, Optional, Tuple

from videorag._utils import always_get_an_event_loop

logger = logging.getLogger(__name__)


# =============================================================================
# 工具
# =============================================================================

def _parse_json_loose(text: str) -> dict:
    if not isinstance(text, str):
        return {}
    m = re.search(r'```(?:json)?\s*\n(.*?)\n?```', text, re.DOTALL | re.IGNORECASE)
    s = m.group(1).strip() if m else text.strip()
    try:
        return json.loads(s)
    except Exception:
        m2 = re.search(r'\{.*\}', s, re.DOTALL)
        if m2:
            try:
                return json.loads(m2.group(0))
            except Exception:
                pass
    return {}


def _temporal_to_seconds(t: str) -> Optional[float]:
    """'DAY1-00:02:50' / '00:02:50-00:02:52' / 'DAY1-00:02:50-00:02:52' -> 起始秒."""
    if not t:
        return None
    hms = re.findall(r'(\d{1,2}):(\d{2}):(\d{2})', t)
    if not hms:
        return None
    day = 0
    dm = re.search(r'DAY(\d+)', t)
    if dm:
        day = int(dm.group(1))
    h, m, s = hms[0]
    return day * 86400 + int(h) * 3600 + int(m) * 60 + int(s)


def _collect_facts_sorted(hyper_vg) -> List[dict]:
    """全图 facts 按时间排序 -> [{'t':sec,'temporal':str,'content':str}]."""
    out = []
    hg = hyper_vg.hypergraph_builder.hypergraph
    for f in hg.facts.values():
        temporal = getattr(f, 'temporal', '') or ''
        t = _temporal_to_seconds(temporal)
        if t is None:
            continue
        out.append({'t': t, 'temporal': temporal,
                    'content': getattr(f, 'content', '') or ''})
    out.sort(key=lambda x: x['t'])
    return out


def _llm_call(llm_config, prompt: str) -> str:
    loop = always_get_an_event_loop()
    return loop.run_until_complete(llm_config.best_model_func_raw(
        llm_config.best_model_name, prompt,
        system_prompt=None, history_messages=[])) or ""


# =============================================================================
# ASI: anchor + forward scan
# =============================================================================

ASI_ANSWER_PROMPT = """\
You are answering an action-sequence question about an egocentric video.

Question: {question}

Options:
{options_text}

We located the anchor action "{anchor}" at time {anchor_temporal}.
Facts AFTER the anchor, in chronological order:
{after_block}

(For context, facts shortly BEFORE the anchor:)
{before_block}

Pick the option describing what the person does IMMEDIATELY AFTER the anchor
action. Base your choice strictly on the chronological facts above.

Output STRICT JSON:
{{"answer": "<the option text exactly as listed, prefixed by its letter, e.g. 'B. pump up the tire'>",
  "reasoning": "<one sentence citing the timestamped fact>"}}
Output ONLY the JSON."""

ASI_ANSWER_PROMPT_V2 = """\
You are answering an action-sequence question about an egocentric video.

Question: {question}

Options:
{options_text}

Anchor action "{anchor}" located at {anchor_temporal}:
  {anchor_content}

Facts {main_label}, in chronological order:
{main_block}

(Facts {ctx_label}:)
{ctx_block}

Pick the option describing what the person does {target_desc} the anchor action.
Choose the option matching the next/previous DISTINCT action step (ignore
incidental details like on-screen titles or tool lists). Base your choice
strictly on the timestamped facts above.

Output STRICT JSON:
{{"answer": "<option text exactly as listed, prefixed by its letter>",
  "reasoning": "<one sentence citing the timestamped fact>"}}
Output ONLY the JSON."""


def _overlap_score(anchor: str, content: str) -> int:
    aw = {w for w in re.findall(r'[a-z]+', anchor.lower()) if len(w) >= 3}
    cw = set(re.findall(r'[a-z]+', content.lower()))
    return len(aw & cw)


def handle_asi_skill(
    question: str,
    options_text: str,
    global_captions_text: str,
    second_captions: list,
    llm_config,
    hyper_vg,
    retrieval_mode: str = "hierarchical",
    n_after: int = 10,
    n_before: int = 3,
) -> Optional[dict]:
    """ASI v2: 锚定 'after/before X' 的 X -> 沿时间轴正/反向扫 -> 匹配选项.

    v1 教训 (先导 40 题 -22.5pp):
      1. 锚定取"检索第一个有时间戳的 fact"会锚到片头标题/工具清单 (t=0) ->
         改为按词重叠挑真正匹配动作的 fact, 且要求重叠>=2 词
      2. ASI 还有 'before X' 反向题, v1 正则没匹配 -> 支持双方向
      3. 锚定置信不足时返回 None 退回 baseline (自检退位)
    """
    # 1. 提取方向 + 锚短语
    m_after = re.search(r'\bafter\b(.+)$', question, re.IGNORECASE)
    m_before = re.search(r'\bbefore\b(.+)$', question, re.IGNORECASE)
    if m_after:
        direction, anchor = 'after', m_after.group(1)
    elif m_before:
        direction, anchor = 'before', m_before.group(1)
    else:
        return None  # 非锚定题式, 退回 baseline
    anchor = anchor.strip().rstrip('?').strip()

    # 2. 锚定: 检索候选 + 全图 facts, 统一按词重叠挑最佳 (>=2 词重叠才算锚到)
    current_time_span = second_captions[-1].get('time_span', '') if second_captions else ''
    loop = always_get_an_event_loop()
    facts = _collect_facts_sorted(hyper_vg)
    cand = []
    try:
        rr = loop.run_until_complete(
            hyper_vg.retrieve(anchor, current_time_span, mode=retrieval_mode))
        for f in (rr.facts or []):
            tt = _temporal_to_seconds(getattr(f, 'temporal', '') or '')
            if tt is not None:
                cand.append({'t': tt, 'temporal': getattr(f, 'temporal', ''),
                             'content': getattr(f, 'content', '') or ''})
    except Exception as e:
        logger.warning(f"  [ASI] anchor retrieve failed: {e}")
    cand += facts  # 全图兜底
    best, score = None, -1
    for f in cand:
        sc = _overlap_score(anchor, f['content'])
        if sc > score:
            best, score = f, sc
    if best is None or score < 2:
        logger.info(f"  [ASI] 锚定置信不足 (score={score}), 退回 baseline")
        return None  # 自检退位
    anchor_t, anchor_temporal = best['t'], best['temporal']

    # 3. 方向性扫描
    if direction == 'after':
        main = [f for f in facts if f['t'] > anchor_t][:n_after]
        ctx = [f for f in facts if f['t'] <= anchor_t][-n_before:]
        main_label, ctx_label = "AFTER the anchor", "shortly BEFORE the anchor (context)"
        target_desc = "IMMEDIATELY AFTER"
    else:
        main = [f for f in facts if f['t'] < anchor_t][-n_after:]
        ctx = [f for f in facts if f['t'] >= anchor_t][:n_before]
        main_label, ctx_label = "BEFORE the anchor", "at/after the anchor (context)"
        target_desc = "IMMEDIATELY BEFORE"
    main_block = "\n".join(f"  [{f['temporal']}] {f['content'][:200]}" for f in main) or "(none)"
    ctx_block = "\n".join(f"  [{f['temporal']}] {f['content'][:160]}" for f in ctx) or "(none)"

    resp = _llm_call(llm_config, ASI_ANSWER_PROMPT_V2.format(
        question=question, options_text=options_text, anchor=anchor,
        anchor_temporal=anchor_temporal, anchor_content=best['content'][:200],
        main_label=main_label, main_block=main_block,
        ctx_label=ctx_label, ctx_block=ctx_block, target_desc=target_desc))
    d = _parse_json_loose(resp)
    return {
        'answer': str(d.get('answer', '')),
        'reasoning': d.get('reasoning', ''),
        'round': 1, 'mode': 'skill_asi_anchor_scan_v2',
        'retrieved_context': [main_block],
        'retrieval_history': [{'decision': 'skill_asi', 'anchor': anchor,
                               'direction': direction, 'anchor_score': score,
                               'anchor_temporal': anchor_temporal, 'round': 1}],
    }


# =============================================================================
# EPM: anchored-moment retrieval ("Who did I talk to WHEN chopping eggplants")
# =============================================================================

EPM_ANSWER_PROMPT = """\
You are answering an episodic-memory question about an egocentric video.

Question: {question}

Options:
{options_text}

We located the anchor moment "{anchor}" at {anchor_temporal}:
  {anchor_content}

Facts around that moment (chronological, ±window):
{window_block}

Answer from the facts around the anchor moment. Pick the option explicitly
supported by these timestamped facts.

Output STRICT JSON:
{{"answer": "<option text exactly as listed, prefixed by its letter>",
  "reasoning": "<one sentence citing the timestamped fact>"}}
Output ONLY the JSON."""


def handle_epm_skill(
    question: str,
    options_text: str,
    global_captions_text: str,
    second_captions: list,
    llm_config,
    hyper_vg,
    retrieval_mode: str = "hierarchical",
    window_sec: float = 90.0,
) -> Optional[dict]:
    """EPM: 解析 'when/while X' 锚 -> 词重叠锚定 -> 取 ±window facts 作答.

    无 when/while 锚式或锚定置信不足 -> None 退回 baseline.
    """
    m = re.search(r'\b(?:when|while|as)\b(.+)$', question, re.IGNORECASE)
    if not m:
        return None  # 非锚定题式
    anchor = m.group(1).strip().rstrip('?').strip()
    if len(anchor) < 4:
        return None

    current_time_span = second_captions[-1].get('time_span', '') if second_captions else ''
    loop = always_get_an_event_loop()
    facts = _collect_facts_sorted(hyper_vg)
    cand = []
    try:
        rr = loop.run_until_complete(
            hyper_vg.retrieve(anchor, current_time_span, mode=retrieval_mode))
        for f in (rr.facts or []):
            tt = _temporal_to_seconds(getattr(f, 'temporal', '') or '')
            if tt is not None:
                cand.append({'t': tt, 'temporal': getattr(f, 'temporal', ''),
                             'content': getattr(f, 'content', '') or ''})
    except Exception as e:
        logger.warning(f"  [EPM] anchor retrieve failed: {e}")
    cand += facts
    best, score = None, -1
    for f in cand:
        sc = _overlap_score(anchor, f['content'])
        if sc > score:
            best, score = f, sc
    if best is None or score < 2:
        return None  # 锚定置信不足, 退回 baseline
    anchor_t, anchor_temporal = best['t'], best['temporal']

    window = [f for f in facts if abs(f['t'] - anchor_t) <= window_sec]
    window_block = "\n".join(
        f"  [{f['temporal']}] {f['content'][:200]}" for f in window[:18]) or "(none)"

    d = _parse_json_loose(_llm_call(llm_config, EPM_ANSWER_PROMPT.format(
        question=question, options_text=options_text, anchor=anchor,
        anchor_temporal=anchor_temporal, anchor_content=best['content'][:200],
        window_block=window_block)))
    return {
        'answer': str(d.get('answer', '')),
        'reasoning': d.get('reasoning', ''),
        'round': 1, 'mode': 'skill_epm_anchor_window',
        'retrieved_context': [window_block],
        'retrieval_history': [{'decision': 'skill_epm', 'anchor': anchor,
                               'anchor_score': score,
                               'anchor_temporal': anchor_temporal, 'round': 1}],
    }


# =============================================================================
# EPM v2: 实体锚定 (v1 的 when/while 时间锚不触发; EPM 题面锚多是物体/地点)
#   错因分析 (125错): 70 题 round=1 无检索抢答错 + 44 题层次检索后仍错
#   -> 强制实体定向检索, 汇集提及目标实体的全部 facts 作答
# =============================================================================

EPM_ENTITY_PROMPT = """\
Extract the key entities to look up from this video question.

Question: {question}

Output STRICT JSON:
{{"entities": ["<entity1>", "<entity2>"], "query": "<keyword-rich retrieval query>"}}
(entities: the concrete objects/places/people the question hinges on,
e.g. 'bowl in the sink' -> ["bowl", "sink"])
Output ONLY the JSON."""

EPM_V2_ANSWER_PROMPT = """\
You are answering an episodic-memory question about an egocentric video.

Question: {question}

Options:
{options_text}

ALL facts mentioning the queried entities (chronological):
{entity_block}

Additional retrieved context:
{retrieved_block}

Answer strictly from the facts above. If several moments involve the entity,
the question usually refers to the most specific matching moment.

Output STRICT JSON:
{{"answer": "<option text exactly as listed, prefixed by its letter>",
  "reasoning": "<one sentence citing the timestamped fact>"}}
Output ONLY the JSON."""


def handle_epm_skill_v2(
    question: str,
    options_text: str,
    global_captions_text: str,
    second_captions: list,
    llm_config,
    hyper_vg,
    retrieval_mode: str = "hierarchical",
    max_entity_facts: int = 18,
) -> Optional[dict]:
    pd = _parse_json_loose(_llm_call(
        llm_config, EPM_ENTITY_PROMPT.format(question=question)))
    entities = [e for e in (pd.get('entities') or []) if isinstance(e, str) and len(e) >= 3]
    rq = pd.get('query', '') or question
    if not entities:
        return None  # 抽不出实体, 退回 baseline

    # 1. 全图扫: 提及任一实体的 facts (词重叠)
    facts = _collect_facts_sorted(hyper_vg)
    ent_facts = []
    for f in facts:
        if any(_overlap_score(e, f['content']) >= 1 for e in entities):
            ent_facts.append(f)
    if not ent_facts:
        return None  # 实体在图里完全没出现, 退回 baseline

    # 2. 层次检索补充上下文
    current_time_span = second_captions[-1].get('time_span', '') if second_captions else ''
    loop = always_get_an_event_loop()
    retrieved = ""
    try:
        rr = loop.run_until_complete(
            hyper_vg.retrieve(rq, current_time_span, mode=retrieval_mode))
        retrieved = hyper_vg.format_retrieval_for_llm(rr) or ""
    except Exception as e:
        logger.warning(f"  [EPMv2] retrieve failed: {e}")

    entity_block = "\n".join(
        f"  [{f['temporal']}] {f['content'][:200]}" for f in ent_facts[:max_entity_facts])
    d = _parse_json_loose(_llm_call(llm_config, EPM_V2_ANSWER_PROMPT.format(
        question=question, options_text=options_text,
        entity_block=entity_block, retrieved_block=retrieved[:3000] or "(none)")))
    if not d.get('answer'):
        return None
    return {
        'answer': str(d.get('answer', '')),
        'reasoning': d.get('reasoning', ''),
        'round': 1, 'mode': 'skill_epm_entity_v2',
        'retrieved_context': [entity_block[:1500]],
        'retrieval_history': [{'decision': 'skill_epm_v2', 'entities': entities,
                               'n_entity_facts': len(ent_facts), 'round': 1}],
    }


# =============================================================================
# HLD: premise verification
# =============================================================================

HLD_PREMISE_PROMPT = """\
This question may contain a FALSE PREMISE (the event might never have happened).
Extract the premise event to verify.

Question: {question}

Output STRICT JSON:
{{"premise": "<short phrase of the event the question presupposes, e.g. 'put something in the black dustbin'>",
  "retrieval_query": "<keyword-rich query>"}}
Output ONLY the JSON."""

HLD_ANSWER_PROMPT = """\
You are answering a hallucination-trap question about an egocentric video.
One option is "Unable to answer" — it is the CORRECT answer whenever the
premise event never actually happened or the evidence does not show the
queried detail.

Question: {question}

Options:
{options_text}

Premise to verify: "{premise}"
Retrieved evidence:
{evidence}

Decision rule (apply strictly):
1. If the evidence does NOT explicitly show the premise event happening,
   choose the "Unable to answer" option. Do NOT pick a plausible-sounding
   option without explicit evidence.
2. Only if the evidence explicitly shows the premise AND identifies the queried
   detail, choose that option.

Output STRICT JSON:
{{"verdict": "supported" | "no_evidence",
  "answer": "<option text exactly as listed, prefixed by its letter>",
  "reasoning": "<one sentence>"}}
Output ONLY the JSON."""


def handle_hld_skill(
    question: str,
    options_text: str,
    global_captions_text: str,
    second_captions: list,
    llm_config,
    hyper_vg,
    retrieval_mode: str = "hierarchical",
) -> dict:
    """HLD: 前提验证 -> 无证据果断选 Unable to answer."""
    pd = _parse_json_loose(_llm_call(
        llm_config, HLD_PREMISE_PROMPT.format(question=question)))
    premise = pd.get('premise', '') or question
    rq = pd.get('retrieval_query', '') or premise

    current_time_span = second_captions[-1].get('time_span', '') if second_captions else ''
    loop = always_get_an_event_loop()
    evidence = ""
    try:
        rr = loop.run_until_complete(
            hyper_vg.retrieve(rq, current_time_span, mode=retrieval_mode))
        evidence = hyper_vg.format_retrieval_for_llm(rr) or ""
    except Exception as e:
        logger.warning(f"  [HLD] retrieve failed: {e}")
    if not evidence:
        evidence = "(nothing retrieved)"

    d = _parse_json_loose(_llm_call(llm_config, HLD_ANSWER_PROMPT.format(
        question=question, options_text=options_text,
        premise=premise, evidence=evidence[:6000])))
    return {
        'answer': str(d.get('answer', '')),
        'reasoning': f"[{d.get('verdict','?')}] {d.get('reasoning','')}",
        'round': 1, 'mode': 'skill_hld_premise_verify',
        'retrieved_context': [evidence[:2000]],
        'retrieval_history': [{'decision': 'skill_hld',
                               'premise': premise,
                               'verdict': d.get('verdict', '?'), 'round': 1}],
    }
