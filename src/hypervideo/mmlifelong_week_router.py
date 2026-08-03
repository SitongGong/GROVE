"""问题路由 + 专用 Stage 2 分支 (entity-aware counting, temporal reasoning).

设计理念:
  - 不动 caption / 重建图, 只在 retrieval 层利用现有 entity_id 字段
  - 把 counting / temporal 题从默认 RRF 检索分流到专用分支
  - 失败安全: 任一分支检测不到目标 / LLM 抽取失败时 fallback 到默认分支

集成方式: mmlifelong_week_retrieval_v2.answer_one_question_multi_mode()
  在 Stage 2 开始处调用 route_and_answer(item, indexed, llm_cfg)
  返回 None 表示走默认分支, 否则返回 pred dict 直接结束.
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# =============================================================================
# 1. Entity name canonicalization (修复 camera_wearer / camera-wearer 等变体)
# =============================================================================

def canonicalize_entity_name(name: str) -> str:
    """统一 entity_canonical_name 的常见变体. 仅用于聚合/比较, 不改原 fact."""
    if not name:
        return ""
    n = name.lower().strip()
    n = n.replace('-', '_').replace(' ', '_')
    # 多个 _ 压成一个
    while '__' in n:
        n = n.replace('__', '_')
    # camera-wearer / person_camera_wearer / camera_wearer_phone 都归一到 camera_wearer
    if 'camera_wearer' in n or 'cameraweare' in n:
        # 但要分清主体本身 vs 附属物 (camera_wearer_phone)
        # 简单策略: 如果以 person_camera_wearer / camera_wearer 结尾且没附加名词 → camera_wearer
        for suffix in ['camera_wearer', 'cameraweare']:
            if n == suffix or n == f'person_{suffix}':
                return 'camera_wearer'
        # 带后缀(如 camera_wearer_phone)保留原样, 表示不是同一实体
    # 去掉 person_ 前缀 (jake/alice 等)
    if n.startswith('person_') and n.count('_') == 1:
        return n  # 保留 person_jake 这种
    return n


def is_camera_wearer(name: str) -> bool:
    """判断一个 entity_canonical_name 是不是相机佩戴者(我自己)."""
    if not name:
        return False
    n = canonicalize_entity_name(name)
    return n == 'camera_wearer'


# =============================================================================
# 2. Question type detection
# =============================================================================

_COUNTING_PATTERNS = re.compile(
    r'\b(how many|how often|how much|count of|total of|number of|how many kinds|how many times|how many people)\b',
    re.IGNORECASE,
)

_DURATION_PATTERNS = re.compile(
    r'\b(how long|how much time|duration|spent.+(minutes?|hours?)|take.+(minutes?|hours?))\b',
    re.IGNORECASE,
)

_AFTER_PATTERNS = re.compile(
    r'\b(after|next|then|following|right after|immediately after)\b',
    re.IGNORECASE,
)

_BEFORE_PATTERNS = re.compile(
    r'\b(before|prior to|preceding|leading up to)\b',
    re.IGNORECASE,
)

_ORDER_PATTERNS = re.compile(
    r'\b(chronological order|in order|sequence|first.+then|put them in.+order)\b',
    re.IGNORECASE,
)


def detect_question_subtype(question: str, qtype: str) -> str:
    """返回 'counting' / 'order' / 'duration' / 'after' / 'before' / 'default'.

    重要: temporal subtype (duration/after/before/order) 只在 qtype 是
    'Temporal Reasoning' 时启用. 其他 qtype 即使题面含 'how long' / 'after'
    也不路由, 因为 false positive 太多 (e.g. "how long the tape can be stretched"
    实际是 Entity Recognition, 不是 duration 题).
    """
    q = question or ''
    if qtype == 'Counting' or _COUNTING_PATTERNS.search(q):
        return 'counting'
    if qtype == 'Temporal Reasoning':
        if _ORDER_PATTERNS.search(q):
            return 'order'
        if _DURATION_PATTERNS.search(q):
            return 'duration'
        if _AFTER_PATTERNS.search(q):
            return 'after'
        if _BEFORE_PATTERNS.search(q):
            return 'before'
    return 'default'


# =============================================================================
# 3. P2: Entity-aware counting
# =============================================================================

ENTITY_EXTRACT_PROMPT = """\
Given a counting question about an egocentric video, extract the TARGET ENTITY
or EVENT to count.

Output STRICT JSON, no extra text:

{{"target": "<short noun phrase, e.g. 'laptop' or 'pineapple' or 'help from staff'>",
  "count_unit": "<one of: instance|event|kind|person|location>",
  "scope_constraint": "<one-line description of the scope, or empty>"}}

Examples:

Q: "On Day 1, how many laptops on tables in the first room?"
{{"target": "laptop", "count_unit": "instance", "scope_constraint": "on tables in the first room"}}

Q: "How many kinds of items did the group put into the cart?"
{{"target": "item kinds in shopping cart", "count_unit": "kind", "scope_constraint": "put into the shopping cart"}}

Q: "How many times did the group seek help from mall staff?"
{{"target": "seeking help from mall staff", "count_unit": "event", "scope_constraint": ""}}

Q: "How many people completed the jigsaw puzzle?"
{{"target": "person who completed the puzzle", "count_unit": "person", "scope_constraint": "completed (not quit midway)"}}

Q: "At how many different locations did we take group photos?"
{{"target": "location where group photo taken", "count_unit": "location", "scope_constraint": ""}}

Now:

Q: {question}
"""


def _fuzzy_entity_match(target: str, entity_names: Set[str]) -> Set[str]:
    """目标短语 → 匹配 entity_canonical_name 集合.

    简单策略:
      1) 把 target 切词 (去停用词 + 单复数同根)
      2) 任何 entity 含至少一个词 → 候选
      3) 词数越多匹配度越高
    """
    if not target or not entity_names:
        return set()

    # 简化: 单复数同根 + 同义词
    SYNONYMS = {
        'laptop': ['laptop', 'computer', 'thinkpad', 'macbook'],
        'phone': ['phone', 'smartphone', 'iphone'],
        'staff': ['staff', 'employee', 'worker', 'clerk'],
        'help': ['help', 'assist', 'service'],
        'photo': ['photo', 'picture', 'image'],
        'item': ['item', 'product', 'good'],
        'people': ['people', 'person', 'man', 'woman'],
        'puzzle': ['puzzle', 'jigsaw'],
        'mango': ['mango'],
        'pineapple': ['pineapple'],
    }

    target_lc = target.lower()
    # 切词
    raw_words = re.findall(r'[a-z]+', target_lc)
    STOPWORDS = {'the', 'a', 'an', 'of', 'in', 'on', 'at', 'to', 'for',
                 'with', 'by', 'from', 'and', 'or', 'kinds', 'kind',
                 'who', 'where', 'when', 'how', 'what', 'is', 'was'}
    words = [w for w in raw_words if w not in STOPWORDS and len(w) >= 3]

    # 展开同义词
    expanded = set()
    for w in words:
        expanded.add(w)
        # 单数: 'laptops' -> 'laptop'
        if w.endswith('s') and len(w) > 4:
            expanded.add(w[:-1])
        if w.endswith('es') and len(w) > 5:
            expanded.add(w[:-2])
        # 同义词
        for canon, syns in SYNONYMS.items():
            if w in syns or canon in w or w in canon:
                expanded.update(syns)
    if not expanded:
        return set()

    matched = set()
    for ent in entity_names:
        ent_lc = canonicalize_entity_name(ent)
        ent_words = set(re.findall(r'[a-z]+', ent_lc))
        if ent_words & expanded:
            matched.add(ent)
    return matched


async def entity_aware_count(
    question: str,
    target_day: Optional[int],
    cross_day: bool,
    indexed: Any,  # IndexedHypergraph
    llm_cfg: Any,
    fallback_facts: List[dict],
    fallback_eps: List[dict],
) -> Optional[Tuple[int, str, List[dict]]]:
    """返回 (count, reasoning, used_facts) 或 None 表示无法 entity-aware.

    fallback_facts/eps: 默认 retrieval 得到的, 当 entity 抽取失败时给 LLM 用.
    """
    # 1. LLM 抽取 target entity
    prompt = ENTITY_EXTRACT_PROMPT.format(question=question)
    try:
        resp = await llm_cfg.cheap_model_func_raw(
            llm_cfg.cheap_model_name, prompt,
            system_prompt=None, history_messages=[],
        )
    except Exception as e:
        logger.warning(f"  [P2] target extract failed: {e}")
        return None
    if not resp:
        return None
    # 解析 JSON
    import json
    m = re.search(r'\{[^{}]*\}', resp, re.DOTALL)
    if not m:
        return None
    try:
        spec = json.loads(m.group(0))
    except Exception:
        return None
    target = spec.get('target', '').strip()
    count_unit = spec.get('count_unit', 'instance').strip()
    if not target:
        return None

    # 2. 收集目标日所有 fact_ids
    if cross_day or target_day is None:
        cand_fact_ids = indexed.fact_ids_all()
    else:
        cand_fact_ids = indexed.fact_ids_for_day(target_day)
    if not cand_fact_ids:
        return None

    # 3. fuzzy match entity names
    all_entity_names = {
        indexed.facts_raw[fid].get('entity_canonical_name', '')
        for fid in cand_fact_ids
    }
    all_entity_names.discard('')
    matched_entities = _fuzzy_entity_match(target, all_entity_names)

    # 4. 不同 count_unit 走不同聚合
    used_facts = []
    if count_unit == 'instance':
        # 数 entity instance: 把 (entity_name, instance_signal) 当 unique key
        # instance_signal=first 表示新出现, same_as_previous 表示同一实例
        instances = set()
        for fid in cand_fact_ids:
            f = indexed.facts_raw[fid]
            ent = f.get('entity_canonical_name', '')
            if ent not in matched_entities:
                continue
            sig = f.get('entity_instance_signal', '')
            # 用 'first' / 'new_instance' 当唯一信号; same_as_previous 不算
            if sig in ('first', 'new_instance'):
                instances.add((canonicalize_entity_name(ent), f.get('temporal', fid)))
                used_facts.append(f)
            elif sig in ('', 'same_as_previous'):
                # 默认计入但用更宽 dedup
                instances.add((canonicalize_entity_name(ent),))
                used_facts.append(f)
        count = len(instances)

    elif count_unit == 'kind':
        # 数 distinct entity_canonical_name (去重后 unique 数)
        distinct = set()
        for fid in cand_fact_ids:
            f = indexed.facts_raw[fid]
            ent = f.get('entity_canonical_name', '')
            if ent and ent in matched_entities:
                distinct.add(canonicalize_entity_name(ent))
                used_facts.append(f)
        count = len(distinct)

    elif count_unit == 'event':
        # 数事件次数: 计入符合 target 的 facts 的所属 episode 数
        # (避免一个 episode 里同一事件出现 N 个 fact 算 N 次)
        # 用 fact text fuzzy 匹配 target keywords 而非靠 entity name
        eps_with_event = set()
        for fid in cand_fact_ids:
            f = indexed.facts_raw[fid]
            content_lc = (f.get('content', '') or '').lower()
            # 检查 target words 是否出现在 content
            target_words = set(re.findall(r'[a-z]+', target.lower()))
            target_words = {w for w in target_words if len(w) >= 3}
            content_words = set(re.findall(r'[a-z]+', content_lc))
            if target_words and target_words.issubset(content_words):
                for eid in (f.get('episode_ids') or []):
                    eps_with_event.add(eid)
                used_facts.append(f)
        count = len(eps_with_event)

    elif count_unit == 'person':
        # 数 person_X 类型的不同 entity
        persons = set()
        for fid in cand_fact_ids:
            f = indexed.facts_raw[fid]
            ent = f.get('entity_canonical_name', '')
            if ent and 'person' in ent.lower() and ent in matched_entities:
                persons.add(canonicalize_entity_name(ent))
                used_facts.append(f)
        count = len(persons)

    elif count_unit == 'location':
        # 数 distinct spatial 字段
        locs = set()
        for fid in cand_fact_ids:
            f = indexed.facts_raw[fid]
            content_lc = (f.get('content', '') or '').lower()
            target_words = set(re.findall(r'[a-z]+', target.lower()))
            target_words = {w for w in target_words if len(w) >= 3}
            content_words = set(re.findall(r'[a-z]+', content_lc))
            if target_words and target_words.issubset(content_words):
                spatial = f.get('spatial', '')
                if spatial:
                    locs.add(spatial.lower())
                    used_facts.append(f)
        count = len(locs)
    else:
        return None

    # 检查 count 合理性: 太离谱(>50)说明匹配失败, fallback
    if count > 50:
        logger.warning(f"  [P2] count={count} too high for '{target}' (unit={count_unit}), abort entity-aware")
        return None
    if count == 0 and not used_facts:
        # entity-aware 找不到任何匹配, 让 fallback 处理
        logger.info(f"  [P2] no entity match for target='{target}' unit={count_unit}, fallback")
        return None

    # LLM 验证: 把候选 facts + entity 计数给 LLM, 让它做最后审核
    # 因为我们的 entity_canonical_name 同义噪声严重 (laptop 35 个变体里有 black_laptop_bag 不算 laptop)
    verify_prompt = _build_counting_verify_prompt(
        question=question,
        target=target,
        count_unit=count_unit,
        entity_count=count,
        matched_entities=sorted(matched_entities),
        used_facts=used_facts[:30],
    )
    try:
        verify_resp = await llm_cfg.cheap_model_func_raw(
            llm_cfg.cheap_model_name, verify_prompt,
            system_prompt=None, history_messages=[],
        )
    except Exception as e:
        logger.warning(f"  [P2] verify failed: {e}, using raw count={count}")
        verify_resp = None
    final_count = count
    verify_reasoning = ""
    if verify_resp:
        import json as _json
        # 解析: {"final_count": N, "reasoning": "..."}
        vm = re.search(r'\{[^{}]*\}', verify_resp, re.DOTALL)
        if vm:
            try:
                vspec = _json.loads(vm.group(0))
                if 'final_count' in vspec:
                    fc = vspec.get('final_count')
                    if isinstance(fc, (int, float)) and 0 <= fc <= 100:
                        final_count = int(fc)
                        verify_reasoning = vspec.get('reasoning', '')[:200]
            except Exception:
                pass

    reasoning = (
        f"Entity-aware counting: target='{target}' unit={count_unit}, "
        f"matched {len(matched_entities)} entity canonical names, "
        f"raw_count={count}, final_count={final_count} (after LLM verify). "
        f"verify: {verify_reasoning}"
    )
    logger.info(f"  [P2] {target}({count_unit}) raw={count} -> verified={final_count} "
                f"(facts={len(used_facts)})")
    return final_count, reasoning, used_facts[:50]


def _build_counting_verify_prompt(
    question: str,
    target: str,
    count_unit: str,
    entity_count: int,
    matched_entities: List[str],
    used_facts: List[dict],
) -> str:
    """让 LLM 看到 entity-aware 的初始计数 + 候选 facts, 做最终审核.

    LLM 主要任务: 剔除同义噪声 + 决定是否符合 scope 限制.
    """
    fact_lines = []
    for i, f in enumerate(used_facts[:30]):
        c = (f.get('content', '') or '')[:200]
        ent = f.get('entity_canonical_name', '')
        t = f.get('temporal', '')
        sig = f.get('entity_instance_signal', '')
        fact_lines.append(f"  ({i+1}) [{t} | {ent} | {sig}] {c}")
    facts_block = "\n".join(fact_lines) if fact_lines else "(no facts)"
    ent_block = ", ".join(matched_entities[:40])

    return f"""\
You are verifying a counting answer for a question about an egocentric video.

Question: {question}

We pre-aggregated entity-canonical-names ({len(matched_entities)} matches):
{ent_block}

Our raw count (treating each as distinct, unit={count_unit}): {entity_count}

Below are up to 30 supporting facts (with entity_canonical_name, instance_signal):
{facts_block}

Task: Decide the FINAL count, taking into account:
1) De-duplicate synonym noise (e.g. 'black_laptop' and 'silver_laptop' may both be laptops; 'laptop_bag' is NOT a laptop).
2) Respect the scope in the question (e.g. only on tables, only people who completed, ...).
3) If counting kinds/instances of items, count distinct underlying objects.
4) Avoid double-counting (same object appearing in multiple facts).

Output STRICT JSON, no extra text:
{{"final_count": <integer>, "reasoning": "<one sentence>"}}
"""


# =============================================================================
# 4. P3: Temporal-aware reasoning
# =============================================================================

def _episode_anchor(eps: List[dict], anchor_phrase: str) -> Optional[dict]:
    """在 episode 列表里找语义匹配 anchor_phrase 的第一个 (按 start_seconds)."""
    words = set(re.findall(r'[a-z]+', anchor_phrase.lower()))
    words = {w for w in words if len(w) >= 3 and w not in
             {'the', 'and', 'for', 'with', 'after', 'before', 'when'}}
    if not words:
        return None
    best = None
    best_overlap = 0
    for e in eps:
        text = (e.get('subject', '') + ' ' + e.get('summary', '')).lower()
        ew = set(re.findall(r'[a-z]+', text))
        overlap = len(words & ew)
        if overlap > best_overlap:
            best_overlap = overlap
            best = e
    return best if best_overlap >= 1 else None


TEMPORAL_ANCHOR_PROMPT = """\
Given a question about events in a video, extract the temporal anchor and the
target event being asked about.

Output STRICT JSON, no extra text:

{{"anchor_event": "<short phrase, the reference event>",
  "target_event": "<short phrase, what happens at the queried time>",
  "relation": "<one of: after|before|during|between>"}}

Examples:

Q: "After ordering takeout, what did the protagonist do?"
{{"anchor_event": "ordering takeout", "target_event": "subsequent activity", "relation": "after"}}

Q: "Before going shopping, who was in the room?"
{{"anchor_event": "going shopping", "target_event": "people in the room", "relation": "before"}}

Q: "During the puzzle session, how long did it take?"
{{"anchor_event": "puzzle session", "target_event": "session duration", "relation": "during"}}

Now:

Q: {question}
"""


async def temporal_aware_reasoning(
    question: str,
    subtype: str,  # 'order' / 'duration' / 'after' / 'before'
    target_day: Optional[int],
    cross_day: bool,
    indexed: Any,
    llm_cfg: Any,
) -> Optional[Tuple[str, str, List[dict]]]:
    """返回 (answer_text, reasoning, used_episodes) 或 None 表示 fallback."""
    if cross_day or target_day is None:
        eps = indexed.episodes_all_days_compact()
    else:
        eps = indexed.episodes_for_day(target_day)
    if not eps:
        return None

    # 按 start_seconds 升序
    eps_sorted = sorted(eps, key=lambda e: e.get('start_seconds', 0))

    # ===== order: 排序题, 不需要 anchor =====
    if subtype == 'order':
        # 简单返回: 列出按时间序的 subject (LLM Stage2 会用这个)
        # 实际排序题需要 LLM 解析题目里的 (1)(2)(3) 选项, 再用 episode 时间匹配
        # 这里返回辅助数据让 LLM 做决策
        # 由 retrieval_v2 的 Stage2 prompt 接管, 我们这里仅返回 episode 列表作为 enriched context
        return None  # 让默认 Stage2 + few_shot 处理

    # ===== duration: 找首末 episode 算时间差 =====
    if subtype == 'duration':
        # 用 LLM 抽 anchor (要算时长的事件名)
        try:
            resp = await llm_cfg.cheap_model_func_raw(
                llm_cfg.cheap_model_name,
                TEMPORAL_ANCHOR_PROMPT.format(question=question),
                system_prompt=None, history_messages=[],
            )
        except Exception:
            return None
        import json as _json
        m = re.search(r'\{[^{}]*\}', resp or '', re.DOTALL)
        if not m:
            return None
        try:
            spec = _json.loads(m.group(0))
        except Exception:
            return None
        anchor = spec.get('anchor_event', '')
        if not anchor:
            return None
        # 在 episodes 里找所有 match 的, 取最早 start 和最晚 end
        words = set(re.findall(r'[a-z]+', anchor.lower()))
        words = {w for w in words if len(w) >= 3 and w not in
                 {'the', 'and', 'for'}}
        matched = []
        for e in eps_sorted:
            text = (e.get('subject', '') + ' ' + e.get('summary', '')).lower()
            ew = set(re.findall(r'[a-z]+', text))
            if words & ew:
                matched.append(e)
        if not matched:
            return None
        start = min(e.get('start_seconds', 0) for e in matched)
        end = max(e.get('end_seconds', start) for e in matched)
        duration_sec = end - start
        if duration_sec <= 0:
            return None
        m_int = int(duration_sec // 60)
        s_int = int(duration_sec % 60)
        ans = f"about {m_int} minutes" if m_int > 0 else f"about {s_int} seconds"
        reasoning = (
            f"Temporal duration: matched {len(matched)} episodes for '{anchor}', "
            f"span {start:.0f}s..{end:.0f}s = {m_int}m{s_int}s"
        )
        logger.info(f"  [P3 duration] '{anchor}' -> {ans}")
        return ans, reasoning, matched[:10]

    # ===== after / before: 找 anchor 之后/之前的第一个 episode =====
    if subtype in ('after', 'before'):
        try:
            resp = await llm_cfg.cheap_model_func_raw(
                llm_cfg.cheap_model_name,
                TEMPORAL_ANCHOR_PROMPT.format(question=question),
                system_prompt=None, history_messages=[],
            )
        except Exception:
            return None
        import json as _json
        m = re.search(r'\{[^{}]*\}', resp or '', re.DOTALL)
        if not m:
            return None
        try:
            spec = _json.loads(m.group(0))
        except Exception:
            return None
        anchor = spec.get('anchor_event', '')
        if not anchor:
            return None
        anchor_ep = _episode_anchor(eps_sorted, anchor)
        if anchor_ep is None:
            return None
        anchor_start = anchor_ep.get('start_seconds', 0)
        anchor_end = anchor_ep.get('end_seconds', anchor_start)
        if subtype == 'after':
            # 第 1 个 start > anchor_end 的 episode
            candidates = [e for e in eps_sorted if e.get('start_seconds', 0) > anchor_end]
        else:
            # 第 1 个 end < anchor_start (倒数排, 取最近)
            candidates = [e for e in eps_sorted if e.get('end_seconds', 0) < anchor_start]
            candidates.reverse()
        if not candidates:
            return None
        target_ep = candidates[0]
        reasoning = (
            f"Temporal {subtype}: anchor='{anchor}' "
            f"(ep@{anchor_ep.get('time_span','')}), "
            f"{subtype} episode: {target_ep.get('subject','')} "
            f"(@{target_ep.get('time_span','')})"
        )
        logger.info(f"  [P3 {subtype}] anchor='{anchor}' -> '{target_ep.get('subject','')[:50]}'")
        # 返回 episode subject + summary 作 answer; 实际由后续 LLM 包装润色
        ans = (target_ep.get('summary') or target_ep.get('subject') or '')[:200]
        return ans, reasoning, [target_ep]

    return None


# =============================================================================
# 5. 顶层路由入口
# =============================================================================

async def route_and_answer(
    item: dict,
    indexed: Any,
    llm_cfg: Any,
    target_day: Optional[int],
    cross_day: bool,
    fallback_facts: List[dict],
    fallback_eps: List[dict],
) -> Optional[Dict[str, Any]]:
    """返回 None 表示不应特化, 走默认 Stage2 prompt; 否则返回部分 pred dict.

    返回的 pred dict 含 'answer' / 'reasoning' / 'router_subtype' / 'router_facts',
    其它字段(stage 等)由调用方填.
    """
    question = item.get('question', '')
    qtype = item.get('question_type', '')
    subtype = detect_question_subtype(question, qtype)
    if subtype == 'default':
        return None

    # P2: counting
    if subtype == 'counting':
        r = await entity_aware_count(
            question, target_day, cross_day, indexed, llm_cfg,
            fallback_facts, fallback_eps,
        )
        if r is None:
            return None
        count, reasoning, used_facts = r
        return {
            'answer': str(count),
            'reasoning': reasoning,
            'router_subtype': 'counting',
            'router_facts': used_facts,
        }

    # P3: temporal
    if subtype in ('duration', 'after', 'before'):
        r = await temporal_aware_reasoning(
            question, subtype, target_day, cross_day, indexed, llm_cfg,
        )
        if r is None:
            return None
        ans, reasoning, used_eps = r
        return {
            'answer': ans,
            'reasoning': reasoning,
            'router_subtype': subtype,
            'router_episodes': used_eps,
        }

    # subtype == 'order' 留给默认 Stage2 (我们已经有 ordering 格式提示)
    return None
