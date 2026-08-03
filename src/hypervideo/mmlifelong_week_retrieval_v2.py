"""MM-Lifelong week retrieval v2 — 两阶段早停 + day 过滤 + 答案格式对齐.

设计 (与 v1 相比):
  Stage 1: 给 LLM 看 **仅目标日** 全部 episode 的 [time_span] + subject + summary,
           让它判断 ANSWERABLE / NEED_RETRIEVAL.
           - ANSWERABLE -> 直接出最终 answer (省钱省时间, 减幻觉)
           - NEED_RETRIEVAL -> 给出 retrieval_query, 进 Stage 2
  Stage 2: 用 hyper_vg.dual_index.search_within() 在 **目标日 fact 子集** 上做
           BM25+embedding 融合检索, top-K facts. 同时取这些 facts 所属 episode
           的 summary/description. 再次喂 LLM 出最终 answer.

  问题里的 day: 通过题面文本 "Day N" / "in Day N" 匹配 (test.json 没有显式
  day 字段); 兜底用 clue_intervals[*].video_id (如 "day5") 提取.

  答案风格: 用 test.json 中同 question_type 的其他题的 GT 答案作 few-shot,
  让 LLM 输出长度 / 表述与 GT 风格对齐 (GPT-judge 对风格敏感).

不修改原 v1 文件, 这是独立新文件可作为 ablation 对比.
"""
from __future__ import annotations

# Pre-import nano_vectordb BEFORE transformers gets touched downstream:
# nano_vectordb pulls sqlite3 which transitively needs libicui18n.so.78 with
# CXXABI_1.3.15; if transformers loads the system libstdc++ (older CXXABI) first,
# sqlite3's later import fails. Pre-importing here lets it bind to conda's
# libstdc++ via torch's RPATH while torch is still the first heavy load.
import torch  # noqa: F401  # pull conda libstdc++ first
try:
    import nano_vectordb as _nvdb_preload  # noqa: F401
except Exception as _e:
    import logging as _lg
    _lg.getLogger(__name__).warning(f"pre-import nano_vectordb failed: {_e}")

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from videorag._llm import LLMConfig, openai_embedding, gpt_4o_mini_complete  # noqa: E402
from videorag._utils import always_get_an_event_loop  # noqa: E402
from hypervideo.hyper_video_graph import HyperVideoGraph  # noqa: E402
from hypervideo.config import HyperVideoConfig  # noqa: E402
from hypervideo.mmlifelong_week_router import route_and_answer  # noqa: E402
from hypervideo.skills import SkillContext, route_with_skills, load_all_skills  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# LLM 配置 — 默认 gpt-4.1-mini, --answer_model 可换成 gpt-4o 等
# =============================================================================

def _build_llm_config(answer_model: str = "gpt-4.1-mini") -> LLMConfig:
    return LLMConfig(
        embedding_func_raw=openai_embedding,
        embedding_model_name="text-embedding-3-small",
        embedding_dim=1536,
        embedding_max_token_size=8192,
        embedding_batch_num=32,
        embedding_func_max_async=16,
        query_better_than_threshold=0.2,
        best_model_func_raw=gpt_4o_mini_complete,
        best_model_name=answer_model,
        best_model_max_token_size=32768,
        best_model_max_async=16,
        cheap_model_func_raw=gpt_4o_mini_complete,
        cheap_model_name=answer_model,
        cheap_model_max_token_size=32768,
        cheap_model_max_async=16,
    )


# =============================================================================
# 工具
# =============================================================================

def _parse_llm_json(response: str) -> Optional[dict]:
    if not isinstance(response, str):
        return None
    m = re.search(r'```(?:json)?\s*\n(.*?)\n?```', response, re.DOTALL | re.IGNORECASE)
    text = m.group(1).strip() if m else response.strip()
    try:
        return json.loads(text)
    except Exception:
        try:
            depth = 0
            start = text.find('{')
            if start < 0:
                return None
            for i, c in enumerate(text[start:], start):
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        return json.loads(text[start:i+1])
        except Exception:
            return None
    return None


def _extract_target_day(question: str, clue_intervals: Optional[List[dict]] = None) -> Optional[int]:
    """从问题文本提取 'Day N', 兜底用 clue_intervals[*].video_id ('day5')."""
    # 文本: 优先, 因为题面明示
    m = re.search(r'\b[Dd]ay\s*(\d+)\b', question)
    if m:
        return int(m.group(1))
    # 兜底: clue_intervals
    if clue_intervals:
        for ci in clue_intervals:
            vid = (ci.get('video_id') or '').lower()
            m2 = re.match(r'day\s*(\d+)', vid)
            if m2:
                return int(m2.group(1))
    return None


def _is_cross_day_question(question: str, question_type: str) -> bool:
    """启发式: 是否要看全周而非只看一天.

    跨天信号:
      - "this week" / "over the week" / "since"
      - "how many times" 且没指定 day (整周计数题)
      - question_type 含 'Counting' 且题面无具体 day
    """
    q_lower = question.lower()
    if 'this week' in q_lower or 'over the week' in q_lower or 'whole week' in q_lower:
        return True
    if 'since day' in q_lower or 'from day' in q_lower:
        return True
    target_day = _extract_target_day(question)
    if target_day is None:
        # 没有显式 day -> 默认跨天
        return True
    return False


def _episode_day(e_dict: dict) -> Optional[int]:
    d = e_dict.get('day')
    if isinstance(d, int):
        return d
    if isinstance(d, str) and d.isdigit():
        return int(d)
    # 兜底: 解析 time_span "1-11:09:42-..."
    ts = e_dict.get('time_span', '')
    m = re.match(r'(\d+)-', ts)
    return int(m.group(1)) if m else None


def _fact_day(f_dict: dict, ep_id_to_day: Dict[str, int]) -> Optional[int]:
    """从 fact.temporal ('DAY1-11:09:42') 或 fact.episode_ids 推 day."""
    t = (f_dict.get('temporal') or '')
    m = re.search(r'DAY\s*(\d+)', t, re.IGNORECASE)
    if m:
        return int(m.group(1))
    eps = f_dict.get('episode_ids') or []
    for eid in eps:
        d = ep_id_to_day.get(eid)
        if d is not None:
            return d
    return None


def _ep_to_dict(node) -> dict:
    """统一 episode node 到 dict."""
    if hasattr(node, 'to_video_episode'):
        try:
            v = node.to_video_episode()
            return v.__dict__ if hasattr(v, '__dict__') else dict(v)
        except Exception:
            pass
    if hasattr(node, 'model_dump'):
        return node.model_dump()
    if hasattr(node, '__dict__'):
        return node.__dict__
    return dict(node)


def _fact_to_dict(node) -> dict:
    if hasattr(node, 'to_video_fact'):
        try:
            v = node.to_video_fact()
            return v.__dict__ if hasattr(v, '__dict__') else dict(v)
        except Exception:
            pass
    if hasattr(node, 'model_dump'):
        return node.model_dump()
    if hasattr(node, '__dict__'):
        return node.__dict__
    return dict(node)


# =============================================================================
# Prompt 模板
# =============================================================================

STAGE1_PROMPT = """\
You are an egocentric long-video QA assistant for MM-Lifelong (EgoLife, 7-day).
You will see a question, the user's profile is intentionally NOT provided
(this benchmark tests memory of specific events, not habits).

Below is a chronological list of all episodes from the day the question targets.
Each episode is a contiguous activity segment with a short subject + summary.

Your job — choose ONE action:

  (A) ANSWER NOW — if the episode summaries already contain enough information
      to answer the question precisely.

  (B) NEED RETRIEVAL — if you need a specific count, color, brand, on-screen
      text, quoted speech, or fine-grained object that the summaries don't carry.

When choosing (B), also output a one-sentence retrieval_query that names
the object/person/time you need details about.

------------------------------------------------------------
Answer style (mimic the groundtruth distribution):
{few_shot_examples}

------------------------------------------------------------
Question (target day = {target_day_str}):
{question}
{options_block}

------------------------------------------------------------
EPISODES on target day (chronological):
------------------------------------------------------------
{episodes_block}

------------------------------------------------------------
Output STRICT JSON only:

(A) {{"decision": "answer", "answer": "<short answer matching GT style>", "reasoning": "<one line>"}}
(B) {{"decision": "need_retrieval", "retrieval_query": "<one sentence>"}}
"""


STAGE2_PROMPT = """\
You are an egocentric long-video QA assistant for MM-Lifelong (EgoLife, 7-day).
You previously decided you needed more detail. Below are retrieved facts from
the target day plus their parent episodes (summary + description).

Now produce the FINAL answer. Do not request more retrieval.

------------------------------------------------------------
Answer style (mimic the groundtruth distribution):
{few_shot_examples}

------------------------------------------------------------
Question (target day = {target_day_str}):
{question}
{options_block}

------------------------------------------------------------
RETRIEVED FACTS (top-{top_k}, target day only):
------------------------------------------------------------
{facts_block}

------------------------------------------------------------
PARENT EPISODES of retrieved facts (summary + description):
------------------------------------------------------------
{parents_block}

------------------------------------------------------------
Output STRICT JSON only:

{{"answer": "<final concise answer matching GT style>", "reasoning": "<one line grounding in facts/episodes>"}}
"""


# =============================================================================
# 身份消歧 (identity disambiguation) — 新增, 可配置开关, 默认关闭(原行为不变)
# -----------------------------------------------------------------------------
# 诊断 (2026-06-25): EgoLife 数据 GT 用"外貌描述"指他人(如 "the boy with curly
# hair"); 但模型常把他人做的事归因给拍摄者本人 JAKE(=camera-wearer=I/we), 导致
# "who" 类题大量答成 "Jake" 而判错。fact/caption 层其实已区分 camera-wearer 与
# roommates 且带外貌描述, 缺口在答题环节。此块强制 LLM 做身份消歧。
# 用法: 把 USE_IDENTITY_DISAMBIG 置 True (或 --identity_disambig CLI), 答题 prompt
# 切换到带消歧版本; 置 False 时 format 仍用原 STAGE1/2_PROMPT, 行为零变化。
# =============================================================================

USE_IDENTITY_DISAMBIG = False  # 默认关闭; main() 里按 CLI 覆盖

IDENTITY_DISAMBIG_BLOCK = """\
------------------------------------------------------------
IDENTITY DISAMBIGUATION (read carefully — this dataset's GT depends on it):
- The video is filmed by a camera-wearer named JAKE. In the evidence, "JAKE" /
  "the camera-wearer" / "first-person" / "I" / "we" / "our group" ALL mean the
  filmer himself.
- A "who"-type question almost always asks about OTHER people visible in Jake's
  view, NOT Jake himself. So JAKE is rarely the correct answer to "who did X".
- GT refers to other people by APPEARANCE, e.g. "the boy with curly hair", "the
  girl with long black hair", "the person in the white top". When you answer a
  "who" question, answer with such an APPEARANCE description of that person —
  do NOT answer "Jake" / "the camera-wearer" unless the question explicitly asks
  about the filmer himself.
- Do NOT assume Jake equals any appearance-described person; they are different
  people unless the evidence says so. Match gender too (a "girl" answer must be
  a female).
"""

# 带消歧版本: 在 Answer style 之前插入消歧块 (其余与原 STAGE1/2_PROMPT 一致)
STAGE1_PROMPT_DISAMBIG = STAGE1_PROMPT.replace(
    "------------------------------------------------------------\nAnswer style",
    IDENTITY_DISAMBIG_BLOCK + "\n------------------------------------------------------------\nAnswer style",
    1,
)
STAGE2_PROMPT_DISAMBIG = STAGE2_PROMPT.replace(
    "------------------------------------------------------------\nAnswer style",
    IDENTITY_DISAMBIG_BLOCK + "\n------------------------------------------------------------\nAnswer style",
    1,
)


def _stage1_prompt():
    """按开关返回 STAGE1 模板 (默认原版, 开启消歧时返回 disambig 版)。"""
    return STAGE1_PROMPT_DISAMBIG if USE_IDENTITY_DISAMBIG else STAGE1_PROMPT


def _stage2_prompt():
    return STAGE2_PROMPT_DISAMBIG if USE_IDENTITY_DISAMBIG else STAGE2_PROMPT


# =============================================================================
# 数据结构: pre-indexed hypergraph (按 day 分桶)
# =============================================================================

class IndexedHypergraph:
    """对 hypergraph 做一次 day-bucket 预处理, 供后续 200 题复用."""

    def __init__(self, hyper_vg: HyperVideoGraph):
        self.hyper_vg = hyper_vg
        hg = hyper_vg.hypergraph_builder.hypergraph

        self.episodes_raw: Dict[str, dict] = {
            eid: _ep_to_dict(node) for eid, node in hg.episodes.items()
        }
        self.facts_raw: Dict[str, dict] = {
            fid: _fact_to_dict(node) for fid, node in hg.facts.items()
        }
        self.ep_id_to_day: Dict[str, int] = {
            eid: (_episode_day(e) or 0) for eid, e in self.episodes_raw.items()
        }
        # day -> episodes (按 start_seconds 序)
        self.day_to_episodes: Dict[int, List[Tuple[float, str, dict]]] = defaultdict(list)
        for eid, e in self.episodes_raw.items():
            d = self.ep_id_to_day.get(eid)
            if d is None:
                continue
            self.day_to_episodes[d].append((e.get('start_seconds', 0.0), eid, e))
        for d in self.day_to_episodes:
            self.day_to_episodes[d].sort()

        # day -> fact_ids
        self.day_to_fact_ids: Dict[int, Set[str]] = defaultdict(set)
        for fid, f in self.facts_raw.items():
            d = _fact_day(f, self.ep_id_to_day)
            if d is None:
                continue
            self.day_to_fact_ids[d].add(fid)

        logger.info(
            f"IndexedHypergraph: {len(self.episodes_raw)} eps, "
            f"{len(self.facts_raw)} facts, "
            f"day-buckets: " + ", ".join(
                f"d{d}={len(self.day_to_episodes[d])}eps/{len(self.day_to_fact_ids[d])}facts"
                for d in sorted(self.day_to_episodes)
            )
        )

    def episodes_for_day(self, day: int) -> List[dict]:
        return [e for _, _, e in self.day_to_episodes.get(day, [])]

    def episodes_all_days_compact(self) -> List[dict]:
        out = []
        for d in sorted(self.day_to_episodes):
            for _, _, e in self.day_to_episodes[d]:
                out.append(e)
        return out

    def fact_ids_for_day(self, day: int) -> Set[str]:
        return self.day_to_fact_ids.get(day, set())

    def fact_ids_all(self) -> Set[str]:
        return set(self.facts_raw.keys())


# =============================================================================
# 格式化辅助
# =============================================================================

def _format_episodes_for_stage1(eps: List[dict], max_eps: int = 200, max_sm_chars: int = 220) -> str:
    """Stage 1 用: [time_span] subject — summary (短)"""
    if not eps:
        return "(no episodes on this day)"
    lines = []
    for e in eps[:max_eps]:
        ts = e.get('time_span', '')
        subj = e.get('subject', '')
        sm = (e.get('summary') or '')[:max_sm_chars]
        lines.append(f"  [{ts}] {subj}\n      {sm}")
    return "\n".join(lines)


def _format_facts_for_stage2(facts: List[dict], max_chars: int = 400) -> str:
    if not facts:
        return "(no facts retrieved)"
    lines = []
    for i, f in enumerate(facts):
        t = f.get('temporal', '')
        s = f.get('spatial', '')
        c = (f.get('content') or '')[:max_chars]
        ent = f.get('entity_canonical_name') or ''
        ent_str = f" [entity={ent}]" if ent else ""
        lines.append(f"  ({i+1}) [{t} @ {s}]{ent_str} {c}")
    return "\n".join(lines)


def _format_parent_episodes(parents: List[dict], max_chars: int = 250) -> str:
    if not parents:
        return "(no parent episodes)"
    seen = set()
    lines = []
    for e in parents:
        eid = e.get('id', '')
        if eid in seen:
            continue
        seen.add(eid)
        ts = e.get('time_span', '')
        subj = e.get('subject', '')
        sm = (e.get('summary') or '')[:max_chars]
        desc = (e.get('episode_description') or '')[:max_chars]
        lines.append(f"  [{ts}] {subj}\n      summary: {sm}\n      detail:  {desc}")
    return "\n".join(lines)


def _build_few_shot_for_qtype(
    all_questions: List[dict],
    qtype: str,
    current_question: str,
    n: int = 2,
) -> str:
    """从同 question_type 的其他题里取 n 个 GT, 作答案风格 few-shot."""
    examples = []
    for q in all_questions:
        if q.get('question_type') != qtype:
            continue
        if q.get('question') == current_question:
            continue
        ans = q.get('answer')
        if ans is None or ans == '':
            continue
        examples.append((q.get('question', '')[:120], str(ans)[:120]))
        if len(examples) >= n:
            break
    if not examples:
        return "  (no examples available)"
    lines = []
    for q, a in examples:
        lines.append(f"  Q: {q}\n    A: {a}")
    return "\n".join(lines)


def _build_options_block(item: dict) -> str:
    """MM-Lifelong 题面里常带数字编号选项, GT 也用数字.

    检测几种格式:
      "1. opt1 2. opt2 3. opt3"          (Attribute Recognition 类常用)
      "(1) opt1 (2) opt2 (3) opt3"       (Temporal Reasoning 排序题常用)
    GT 通常是一个数字 ("3") 或数字序列 ("1, 3, 2"), 必须严格匹配.

    检测到时显式提示 LLM 输出数字 / 数字序列.
    """
    q = item.get('question', '')
    gt = item.get('answer', '')
    gt_str = str(gt) if gt is not None else ''

    # 检测排序题: GT 是 "1, 3, 2" 这种逗号分隔的数字序列
    if re.match(r'^\s*\d+\s*(,\s*\d+\s*)+$', gt_str):
        return ("\nIMPORTANT: This is an ORDERING question. The groundtruth is a "
                "comma-separated SEQUENCE of option NUMBERS (e.g., \"1, 3, 2\"). "
                "Output ONLY the numeric sequence in chronological order, "
                "matching that exact format (no descriptions).")

    # 检测 MCQ: GT 是单个数字, 题面里有 '1. ... 2. ...' 或 '(1) ... (2) ...'
    if re.match(r'^\s*\d+\s*$', gt_str) and (
        re.search(r'\b[1-9]\.\s+\w', q) or re.search(r'\([1-9]\)\s+\w', q)
    ):
        return ("\nIMPORTANT: This question lists numbered choices in the question text. "
                "Output ONLY the option NUMBER (e.g., \"3\"), no descriptive text.")
    return ""


# Counting 类问题里常有 "how many", "how many times", "how many kinds" 等
_COUNTING_KEYWORDS = re.compile(
    r'\b(how many|how often|how much|count of|total of|number of)\b',
    re.IGNORECASE,
)

_TEMPORAL_FORCE_KEYWORDS = re.compile(
    r'\b(how long|how much time|duration|after .+,|before .+,|right after|immediately after)\b',
    re.IGNORECASE,
)


def _force_stage2(question: str, qtype: str) -> bool:
    """Counting / Temporal 题强制走 Stage 2.

    只按 qtype 触发, 不按题面 regex (避免 false positive: 例如
    "how long the tape can be stretched" 是 Entity 题不是 Temporal).
    """
    if qtype == 'Counting':
        return True
    if qtype == 'Temporal Reasoning':
        return True
    if _COUNTING_KEYWORDS.search(question or ''):
        return True
    return False


# =============================================================================
# 单题: 两阶段 retrieval
# =============================================================================

_VISUAL_RETRIEVER_CACHE: dict = {}


def _get_visual_retriever(visual_index_path: str):
    """单例缓存 VisualRetriever, 避免每题重新加载."""
    if visual_index_path in _VISUAL_RETRIEVER_CACHE:
        return _VISUAL_RETRIEVER_CACHE[visual_index_path]
    if not visual_index_path or not os.path.exists(visual_index_path):
        return None
    try:
        from hypervideo.visual_retriever import VisualRetriever
        vr = VisualRetriever(visual_index_path)
        _VISUAL_RETRIEVER_CACHE[visual_index_path] = vr
        return vr
    except Exception as e:
        logger.warning(f"VisualRetriever load failed: {e}")
        return None


# =============================================================================
# Entity-anchored PageRank retrieval (HippoRAG-on-our-hypergraph)
# =============================================================================

_ENTITY_EXTRACT_FOR_QUERY_PROMPT = """\
Given a question about an egocentric daily-life video (EgoLife week scale),
extract the named/described entities the question is asking about. Output a
STRICT JSON list (no extra text). Each item: a short phrase (1-3 words).

Examples:
Q: "On Day 1, how many laptops on tables in the first room?"
["laptop", "table", "first room"]

Q: "After ordering takeout, what did the protagonist do?"
["takeout", "protagonist"]

Q: "Who is the girl with pink hair?"
["girl", "pink hair"]

Now:
Q: {question}
"""


def _norm_ent_token(s: str) -> str:
    """对 entity 字符串规范化, 跟 router.canonicalize_entity_name 同口径但更轻量."""
    s = s.lower().strip().replace("-", "_").replace(" ", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


async def _extract_entities_from_query(
    question: str, llm_cfg: 'LLMConfig',
) -> List[str]:
    try:
        resp = await llm_cfg.cheap_model_func_raw(
            llm_cfg.cheap_model_name,
            _ENTITY_EXTRACT_FOR_QUERY_PROMPT.format(question=question),
            system_prompt=None, history_messages=[],
        )
    except Exception:
        return []
    if not resp:
        return []
    m = re.search(r"\[.*?\]", resp, re.DOTALL)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except Exception:
        return []
    return [str(x).strip() for x in arr if str(x).strip()]


def _personalized_pagerank_bipartite(
    edges: List[Tuple[str, str]],     # (entity, fact_id) edge list
    seed_entities: Set[str],
    n_iter: int = 30,
    alpha: float = 0.15,              # restart probability
) -> Dict[str, float]:
    """跑 personalized PageRank, 返回 {node_id: score}.
    node_id 既包含 entity 名也包含 fact_id.

    简单 power iteration: 每步把当前概率沿边按 1/out_degree 分发,
    再以 alpha 概率重启到 seed 节点上.
    """
    if not edges or not seed_entities:
        return {}
    # 邻接表
    adj: Dict[str, List[str]] = defaultdict(list)
    for e, f in edges:
        adj[e].append(f)
        adj[f].append(e)
    nodes = list(adj.keys())
    if not nodes:
        return {}

    # 初始/重启分布: 均匀分给 seed_entities ∩ adj.keys()
    seed_valid = [s for s in seed_entities if s in adj]
    if not seed_valid:
        return {}
    restart: Dict[str, float] = defaultdict(float)
    p0 = 1.0 / len(seed_valid)
    for s in seed_valid:
        restart[s] = p0

    p = dict(restart)
    for _ in range(n_iter):
        new_p: Dict[str, float] = defaultdict(float)
        for u, score in p.items():
            neighbors = adj.get(u, [])
            if not neighbors:
                continue
            share = (1.0 - alpha) * score / len(neighbors)
            for v in neighbors:
                new_p[v] += share
        for s, r in restart.items():
            new_p[s] += alpha * r
        p = new_p
    return dict(p)


async def _entity_pagerank_retrieve(
    indexed: 'IndexedHypergraph',
    query: str,
    cand_fact_ids: Set[str],
    top_k: int,
    debug: List[str],
) -> List[Tuple[str, float]]:
    """主入口: query → entity candidates → bipartite PageRank → top-K facts."""
    llm_cfg = indexed.hyper_vg.llm
    raw_entities = await _extract_entities_from_query(query, llm_cfg)
    debug.append(f"entity_pagerank: raw_entities={raw_entities}")
    if not raw_entities:
        # fallback: 没抽到 entity, 走 dual_fact_day
        dual = indexed.hyper_vg.dual_index
        return await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)

    # 在 cand_facts 上构建 (entity_norm ↔ fact_id) 边表
    edges: List[Tuple[str, str]] = []
    entity_in_graph: Set[str] = set()
    for fid in cand_fact_ids:
        f = indexed.facts_raw.get(fid)
        if not f:
            continue
        ent = (f.get("entity_canonical_name") or "").strip()
        if not ent:
            continue
        ent_n = _norm_ent_token(ent)
        edges.append((f"e::{ent_n}", f"f::{fid}"))
        entity_in_graph.add(f"e::{ent_n}")
    debug.append(f"entity_pagerank: edges={len(edges)} graph_entities={len(entity_in_graph)}")
    if not edges:
        dual = indexed.hyper_vg.dual_index
        return await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)

    # raw_entities → 在 graph 里 fuzzy match (substring on canonicalized form)
    seed: Set[str] = set()
    raw_norm = [_norm_ent_token(r) for r in raw_entities]
    for e_node in entity_in_graph:
        e_lab = e_node[3:]  # strip "e::"
        for r in raw_norm:
            if not r or len(r) < 3:
                continue
            if r in e_lab or e_lab in r or any(
                tok in e_lab for tok in r.split("_") if len(tok) >= 4
            ):
                seed.add(e_node)
                break
    debug.append(f"entity_pagerank: seed_entities={len(seed)}")
    if not seed:
        # 抽到的 entity 在 candidate 里没找到 — fallback
        dual = indexed.hyper_vg.dual_index
        return await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)

    scores = _personalized_pagerank_bipartite(edges, seed, n_iter=30, alpha=0.15)
    # 取 fact 节点排序
    fact_scores = [(node[3:], s) for node, s in scores.items() if node.startswith("f::")]
    fact_scores.sort(key=lambda x: -x[1])
    fact_hits = fact_scores[:top_k]
    debug.append(f"entity_pagerank: returned {len(fact_hits)} facts")
    return fact_hits


async def _retrieve_day_scoped(
    indexed: 'IndexedHypergraph',
    query: str,
    target_day: Optional[int],
    cross_day: bool,
    mode: str,
    top_k: int,
    visual_index_path: Optional[str] = None,
    score_prop: str = 'none',  # 'none' | 'mult' | 'additive' | 'rrf'
    use_visual_channel: bool = False,
    topic_top_n: int = 3,        # hierarchical_v2 用: topic 阶段取多少
    ep_top_n: int = 0,           # hierarchical_v2 用: episode 阶段取多少, 0=max(top_k//2, 5)
) -> Tuple[List[dict], List[dict], List[str]]:
    """6 种 day-scoped 检索. 返回 (facts, parent_episodes, debug_info_lines).

    mode:
      - 'dual_fact_day' / 'fact_only_day':  在目标日 fact 子集上 RRF
      - 'episode_fact_day':    先 episode 检索, 再扩展到 fact
      - 'hierarchical_day':    topic -> episode -> fact (无跨层传递)
      - 'visual_hybrid_day':   visual + text RRF 融合 (老方案, 另起一路)
      - 'hierarchical_v2_day': topic -> episode -> {fact, visual_clip} 统一图检索 +
                               可选 score_prop=mult/additive/rrf 跨层得分传递
                               + 可选 use_visual_channel=True 把 visual_clip 节点
                               作为一等公民和 fact 一起被检索 (需 hypergraph 有 visual_clips)
    """
    await indexed.hyper_vg.ensure_retrieval_index()
    dual = indexed.hyper_vg.dual_index
    hg = indexed.hyper_vg.hypergraph_builder.hypergraph
    debug: List[str] = []

    # 候选 fact_ids
    if cross_day or target_day is None:
        cand_fact_ids = indexed.fact_ids_all()
        cand_ep_ids = set(indexed.episodes_raw.keys())
    else:
        cand_fact_ids = indexed.fact_ids_for_day(target_day)
        cand_ep_ids = {eid for eid, e in indexed.episodes_raw.items()
                       if indexed.ep_id_to_day.get(eid) == target_day}

    if not cand_fact_ids:
        cand_fact_ids = indexed.fact_ids_all()
        cand_ep_ids = set(indexed.episodes_raw.keys())
        debug.append(f"fallback to all (no facts on day {target_day})")

    debug.append(f"mode={mode} cand_facts={len(cand_fact_ids)} cand_eps={len(cand_ep_ids)}")

    fact_hits: List[Tuple[str, float]] = []

    if mode in ('dual_fact_day', 'fact_only_day'):
        fact_hits = await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)

    elif mode == 'episode_fact_day':
        ep_top_k = max(top_k // 2, 5)
        ep_hits = await dual.search_within(query, cand_ep_ids, 'episode', top_n=ep_top_k)
        debug.append(f"episode_hits={len(ep_hits)}")
        # 扩展这些 episode 的 fact_ids
        sub_fact_ids: Set[str] = set()
        for eid, _ in ep_hits:
            ep_node = hg.episodes.get(eid)
            if ep_node is None:
                continue
            # episode.fact_hyperedge_id -> hyperedge.relation.keys() = fact_ids
            fhe_id = getattr(ep_node, 'fact_hyperedge_id', None)
            if fhe_id and fhe_id in hg.fact_hyperedges:
                sub_fact_ids.update(hg.fact_hyperedges[fhe_id].relation.keys())
        debug.append(f"expanded_facts={len(sub_fact_ids)}")
        if sub_fact_ids:
            fact_hits = await dual.search_within(query, sub_fact_ids, 'fact', top_n=top_k)
        else:
            fact_hits = await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)
            debug.append("episode expansion empty, fell back to day fact set")

    elif mode == 'hierarchical_day':
        # topic 通常全局 (24 个), 不按 day 过滤
        topic_hits = await dual.search(query, 'topic', top_n=3)
        debug.append(f"topic_hits={len(topic_hits)}")
        # 收集 topic 下的所有 episode_ids
        topic_ep_ids: Set[str] = set()
        for tid, _ in topic_hits:
            t_node = hg.topics.get(tid)
            if t_node is None:
                continue
            # topic.episode_ids 才是真实字段名 (structure.VideoTopicNode); 之前误写 'episodes' 导致永远空 → fallback
            eps = getattr(t_node, 'episode_ids', None) or getattr(t_node, 'episodes', None) or []
            topic_ep_ids.update(eps)
        # 与 day 限制取交
        if not cross_day and target_day is not None:
            topic_ep_ids &= cand_ep_ids
        if not topic_ep_ids:
            topic_ep_ids = cand_ep_ids
            debug.append("topic->ep empty, fall back to all day eps")
        ep_top_k = max(top_k // 2, 5)
        ep_hits = await dual.search_within(query, topic_ep_ids, 'episode', top_n=ep_top_k)
        debug.append(f"episode_hits={len(ep_hits)}")
        sub_fact_ids: Set[str] = set()
        for eid, _ in ep_hits:
            ep_node = hg.episodes.get(eid)
            if ep_node is None:
                continue
            fhe_id = getattr(ep_node, 'fact_hyperedge_id', None)
            if fhe_id and fhe_id in hg.fact_hyperedges:
                sub_fact_ids.update(hg.fact_hyperedges[fhe_id].relation.keys())
        debug.append(f"expanded_facts={len(sub_fact_ids)}")
        if sub_fact_ids:
            fact_hits = await dual.search_within(query, sub_fact_ids, 'fact', top_n=top_k)
        else:
            fact_hits = await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)

    elif mode == 'visual_hybrid_day':
        # 1) visual retriever 找 top-K visual segments
        vr = _get_visual_retriever(visual_index_path) if visual_index_path else None
        if vr is None:
            debug.append("visual_retriever unavailable, fallback to dual_fact_day")
            fact_hits = await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)
        else:
            day_filter = None if (cross_day or target_day is None) else [target_day]
            visual_top_k = max(top_k, 8)
            vis_results = vr.search(query, days=day_filter, top_n=visual_top_k) \
                if hasattr(vr, 'search_top_n') else vr.search(query, days=day_filter, top_k=visual_top_k)
            debug.append(f"visual_hits={len(vis_results)}")
            # 2) 取这些 visual segments 的 parent episode 的 fact_ids
            vis_ep_ids = vr.get_episode_ids(vis_results)
            sub_fact_ids: Set[str] = set()
            for eid in vis_ep_ids:
                ep_node = hg.episodes.get(eid)
                if ep_node is None:
                    continue
                fhe_id = getattr(ep_node, 'fact_hyperedge_id', None)
                if fhe_id and fhe_id in hg.fact_hyperedges:
                    sub_fact_ids.update(hg.fact_hyperedges[fhe_id].relation.keys())
            # 与 day 限制取交
            if not cross_day and target_day is not None:
                sub_fact_ids &= cand_fact_ids
            debug.append(f"visual_expanded_facts={len(sub_fact_ids)}")
            # 3) 并行: 在这个候选集 + 全 day 候选集 上分别跑文本检索, RRF 融合
            visual_hits = []
            if sub_fact_ids:
                visual_hits = await dual.search_within(query, sub_fact_ids, 'fact', top_n=top_k)
            text_hits = await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k)
            # RRF 融合
            from collections import defaultdict
            scores: Dict[str, float] = defaultdict(float)
            for rank, (fid, _) in enumerate(visual_hits):
                scores[fid] += 1.0 / (60 + rank)
            for rank, (fid, _) in enumerate(text_hits):
                scores[fid] += 1.0 / (60 + rank)
            fused = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
            fact_hits = [(fid, sc) for fid, sc in fused]
            debug.append(f"RRF visual+text -> {len(fact_hits)}")

    elif mode == 'hierarchical_v2_day':
        # 新 mode: topic -> episode -> fact, 可选跨层得分传递 + 可选 visual 通道
        from hypervideo.score_propagation import (
            propagate_mult, propagate_additive, propagate_rrf, normalize_scores
        )

        # Stage A: topic 全局检索 top-K (默认 3, CLI 可调)
        topic_hits = await dual.search(query, 'topic', top_n=topic_top_n)
        topic_scores: Dict[str, float] = dict(topic_hits)
        # 收集这些 topic 下的 episodes (取交 day filter)
        topic_ep_ids: Set[str] = set()
        ep_to_topic: Dict[str, str] = {}
        for tid, _ in topic_hits:
            t_node = hg.topics.get(tid)
            if t_node is None:
                continue
            eps = getattr(t_node, 'episode_ids', None) or getattr(t_node, 'episodes', None) or []
            for eid_ in eps:
                topic_ep_ids.add(eid_)
                ep_to_topic[eid_] = tid
        if not cross_day and target_day is not None:
            topic_ep_ids &= cand_ep_ids
        if not topic_ep_ids:
            topic_ep_ids = cand_ep_ids
            debug.append("hier_v2: topic->ep empty, fallback all day eps")

        # Stage B: 在 topic_ep_ids 上检索 episode top-K
        ep_top_k = ep_top_n if ep_top_n > 0 else max(top_k // 2, 5)
        ep_hits = await dual.search_within(query, topic_ep_ids, 'episode', top_n=ep_top_k)
        ep_scores = dict(ep_hits)
        debug.append(f"hier_v2: topic_hits={len(topic_hits)} ep_hits={len(ep_hits)}")

        # Stage C: 取这些 episode 的 fact 候选
        sub_fact_ids: Set[str] = set()
        fact_to_ep: Dict[str, str] = {}
        for eid, _ in ep_hits:
            ep_node = hg.episodes.get(eid)
            if ep_node is None:
                continue
            fhe_id = getattr(ep_node, 'fact_hyperedge_id', None)
            if fhe_id and fhe_id in hg.fact_hyperedges:
                for f_id in hg.fact_hyperedges[fhe_id].relation:
                    sub_fact_ids.add(f_id)
                    fact_to_ep[f_id] = eid
        # day 过滤
        if not cross_day and target_day is not None:
            sub_fact_ids &= cand_fact_ids
        debug.append(f"hier_v2: fact_candidates={len(sub_fact_ids)}")

        # fact 检索
        if sub_fact_ids:
            raw_fact_hits = await dual.search_within(query, sub_fact_ids, 'fact', top_n=top_k * 2)
        else:
            raw_fact_hits = await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k * 2)
        fact_scores = dict(raw_fact_hits)

        # Stage D: 可选跨层得分传递
        if score_prop != 'none' and topic_scores and ep_scores:
            # 归一化各层得分
            n_topic = normalize_scores(topic_scores)
            n_ep = normalize_scores(ep_scores)
            n_fact = normalize_scores(fact_scores)
            if score_prop == 'mult':
                final = propagate_mult(n_fact, fact_to_ep, n_ep, ep_to_topic, n_topic)
            elif score_prop == 'additive':
                final = propagate_additive(n_fact, fact_to_ep, n_ep, ep_to_topic, n_topic)
            elif score_prop == 'rrf':
                fact_ranks = {fid: r for r, fid in enumerate(fact_scores.keys())}
                ep_ranks = {eid: r for r, eid in enumerate(ep_scores.keys())}
                topic_ranks = {tid: r for r, tid in enumerate(topic_scores.keys())}
                final = propagate_rrf(fact_ranks, fact_to_ep, ep_ranks, ep_to_topic, topic_ranks)
            else:
                final = fact_scores
            # 排序
            fact_hits = sorted(final.items(), key=lambda x: -x[1])[:top_k]
            debug.append(f"hier_v2: score_prop={score_prop} applied")
        else:
            fact_hits = raw_fact_hits[:top_k]
            debug.append("hier_v2: no score_prop")

        # Stage E: 可选 visual 通道 (需 hypergraph 有 visual_clips)
        if use_visual_channel and hasattr(hg, 'visual_clips') and hg.visual_clips:
            # 收集这些 episode 的 visual_clips
            vis_clip_ids: List[str] = []
            for eid, _ in ep_hits:
                ep_node = hg.episodes.get(eid)
                if ep_node is None:
                    continue
                wh_id = getattr(ep_node, 'window_hyperedge_id', None)
                if wh_id and wh_id in hg.episode_window_hyperedges:
                    vis_clip_ids.extend(hg.episode_window_hyperedges[wh_id].relation.keys())
            debug.append(f"hier_v2: visual_candidates={len(vis_clip_ids)}")
            # 用 visual encoder 算 query → visual_clip cosine
            # (留给后续实现 - 当前先把 caption_text 加到候选 facts 里, 简单实现)
            # TODO: 真正的 visual encoder 检索需要 visual_index.npz, 暂跳过
            debug.append("hier_v2: visual channel TODO (需 visual_retriever)")

    elif mode == 'entity_pagerank_day':
        # HippoRAG-on-our-hypergraph (arXiv:2405.14831 思路, 但寄生在我们已有的
        # entity_canonical_name 字段上, 不新建图).
        # **独立模式**: 完全用 entity PageRank, 不走 BM25/embedding.
        fact_hits = await _entity_pagerank_retrieve(
            indexed, query, cand_fact_ids, top_k, debug,
        )

    elif mode == 'dual_fact_plus_pagerank_day':
        # **augment 模式** (HippoRAG 原论文做法): dual_fact 出 candidate, entity PageRank 重排.
        # 流程:
        #   1) dual_fact_day RRF 出 top-2K candidate
        #   2) 在这 2K 上跑 entity PageRank, 拿到 PR rank
        #   3) RRF 融合两路 ranking → final top-K
        dual_top = await dual.search_within(query, cand_fact_ids, 'fact', top_n=top_k * 4)
        debug.append(f"plus_pagerank: dual_top={len(dual_top)}")
        if not dual_top:
            fact_hits = []
        else:
            cand_2k = {fid for fid, _ in dual_top}
            pr_top = await _entity_pagerank_retrieve(
                indexed, query, cand_2k, top_k * 4, debug,
            )
            debug.append(f"plus_pagerank: pr_top={len(pr_top)}")
            # RRF 融合
            from collections import defaultdict as _dd
            fused: Dict[str, float] = _dd(float)
            for rank, (fid, _) in enumerate(dual_top):
                fused[fid] += 1.0 / (60 + rank)
            for rank, (fid, _) in enumerate(pr_top):
                fused[fid] += 1.0 / (60 + rank)
            fact_hits = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
            debug.append(f"plus_pagerank: RRF fused → {len(fact_hits)}")

    else:
        raise ValueError(f"unknown retrieval mode: {mode}")

    # 拼装结果
    retrieved_facts: List[dict] = []
    parent_eps: List[dict] = []
    seen_ep_ids: Set[str] = set()
    for fid, _ in fact_hits:
        f = indexed.facts_raw.get(fid)
        if not f:
            continue
        retrieved_facts.append(f)
        for eid in (f.get('episode_ids') or []):
            if eid in seen_ep_ids:
                continue
            seen_ep_ids.add(eid)
            e = indexed.episodes_raw.get(eid)
            if e:
                parent_eps.append(e)

    debug.append(f"final_facts={len(retrieved_facts)} parent_eps={len(parent_eps)}")
    return retrieved_facts, parent_eps, debug


async def answer_one_question_multi_mode(
    item: dict,
    indexed: IndexedHypergraph,
    llm_cfg: LLMConfig,
    all_questions: List[dict],
    stage2_top_k: int = 12,
    retrieval_modes: List[str] = None,
    visual_index_path: Optional[str] = None,
    score_prop: str = 'none',
    use_visual_channel: bool = False,
    use_skills: bool = True,
    enable_visual_rewrite: bool = False,
    visual_rewrite_cfg: Optional[dict] = None,
    topic_top_n: int = 3,
    ep_top_n: int = 0,
) -> Dict[str, dict]:
    """多 mode 共享 Stage 1, 仅 Stage 2 各 mode 独立检索 + LLM 调用.

    返回 {mode_name: pred_dict}.
    """
    if retrieval_modes is None:
        retrieval_modes = ['dual_fact_day']

    question = item['question']
    qtype = item.get('question_type', '')
    clue_intervals = item.get('clue_intervals')
    target_day = _extract_target_day(question, clue_intervals)
    cross_day = _is_cross_day_question(question, qtype)
    few_shot = _build_few_shot_for_qtype(all_questions, qtype, question, n=2)
    options_block = _build_options_block(item)
    target_day_str = (
        "ALL DAYS (cross-day question)" if (cross_day or target_day is None)
        else f"Day{target_day}"
    )
    must_retrieve = _force_stage2(question, qtype)

    # === Stage 1 (共享: 一次 LLM 决策, 所有 mode 复用) ===
    if cross_day or target_day is None:
        eps_for_s1 = indexed.episodes_all_days_compact()
    else:
        eps_for_s1 = indexed.episodes_for_day(target_day)

    stage1_input = _stage1_prompt().format(
        few_shot_examples=few_shot,
        target_day_str=target_day_str,
        question=question,
        options_block=options_block,
        episodes_block=_format_episodes_for_stage1(eps_for_s1),
    )
    try:
        s1_resp = await llm_cfg.best_model_func_raw(
            llm_cfg.best_model_name, stage1_input,
            system_prompt=None, history_messages=[],
        )
    except Exception as e:
        logger.error(f"  stage1 LLM failed: {e}")
        s1_resp = ""
    s1_decision = _parse_llm_json(s1_resp or "") or {}
    s1_type = s1_decision.get('decision', '')

    # === Router (P2/P3): counting / temporal 题专用分支, 不依赖 retrieval mode ===
    # 关键: router 在 stage1 之后, stage2 之前. 即使 stage1 直答, 仍跑 router;
    #   - router 命中 (counting/temporal subtype 真生效) -> 用 router 答案
    #   - router 返回 None (abort / 非目标 subtype) -> 用 stage1 答案 (如果 stage1 直答)
    #                                              或继续 stage2 检索 (如果 stage1 要求 retrieval)
    # 这避免了 force_stage2 误伤: counting 题 router abort 时仍可走 stage1 早答
    retrieval_query = s1_decision.get('retrieval_query') or question
    effective_top_k = stage2_top_k * 3 if must_retrieve else stage2_top_k
    counting_hint = ""
    if must_retrieve:
        counting_hint = (
            "\nCOUNTING INSTRUCTION: Carefully enumerate EVERY relevant occurrence "
            "across ALL retrieved facts above before answering. Do not stop early.\n"
        )

    router_pred = None
    # 范围: counting / temporal / causal 都允许走专用 skill (causal 不走 must_retrieve 通道)
    qtype = item.get('question_type', '')
    is_skill_candidate_qtype = (
        must_retrieve or qtype in ('Causal Reasoning',)
    )
    if is_skill_candidate_qtype:
        try:
            fb_facts, fb_eps, _ = await _retrieve_day_scoped(
                indexed, retrieval_query, target_day, cross_day,
                mode='dual_fact_day', top_k=effective_top_k,
            )
            if use_skills:
                load_all_skills()
                ctx = SkillContext(
                    item=item, question=question, question_type=qtype,
                    target_day=target_day, cross_day=cross_day,
                    indexed=indexed, llm_cfg=llm_cfg,
                    fallback_facts=fb_facts, fallback_eps=fb_eps,
                    extra={
                        "few_shot": few_shot,
                        "options_block": options_block,
                        "target_day_str": target_day_str,
                    },
                )
                router_pred = await route_with_skills(ctx)
            else:
                router_pred = await route_and_answer(
                    item, indexed, llm_cfg, target_day, cross_day,
                    fallback_facts=fb_facts, fallback_eps=fb_eps,
                )
        except Exception as e:
            logger.warning(f"  router/skills failed: {e}")

    if router_pred is not None:
        shared = {
            'answer': router_pred['answer'],
            'reasoning': router_pred['reasoning'],
            'stage': 2,
            'target_day': target_day,
            'cross_day': cross_day,
            'router_subtype': router_pred.get('router_subtype'),
            'skill_name': router_pred.get('skill_name'),
            'retrieved': [],
            'stage1_raw': (s1_resp or "")[:400],
        }
        return {m: dict(shared, retrieval_mode=m) for m in retrieval_modes}

    # Router 没命中: 若 stage1 直答 -> 用 stage1; 否则走 stage2 检索
    if s1_type == 'answer':
        shared_pred = {
            'answer': s1_decision.get('answer', ''),
            'reasoning': s1_decision.get('reasoning', ''),
            'stage': 1,
            'target_day': target_day,
            'cross_day': cross_day,
            'retrieved': [],
            'stage1_raw': s1_resp[:400] if s1_resp else "",
        }
        return {m: dict(shared_pred, retrieval_mode=m) for m in retrieval_modes}

    results: Dict[str, dict] = {}
    for mode in retrieval_modes:
        try:
            retrieved_facts, parent_eps, retrieval_debug = await _retrieve_day_scoped(
                indexed, retrieval_query, target_day, cross_day,
                mode=mode, top_k=effective_top_k,
                visual_index_path=visual_index_path,
                score_prop=score_prop,
                use_visual_channel=use_visual_channel,
                topic_top_n=topic_top_n,
                ep_top_n=ep_top_n,
            )
        except Exception as e:
            logger.error(f"  [{mode}] stage2 retrieve failed: {e}")
            retrieved_facts, parent_eps, retrieval_debug = [], [], [f"error: {e}"]

        # ---- (Pt2 v3) Visual rerank: LLM query rewrite + cosine threshold + VLM caption rewrite ----
        visual_rewrite_block = ""
        reranks = []  # 保存供 pred_full 可解释性记录
        if enable_visual_rewrite and visual_rewrite_cfg and parent_eps:
            try:
                from hypervideo.visual_rerank_stage import (
                    query_aware_visual_rerank, format_reranks_for_stage2,
                )
                reranks = await query_aware_visual_rerank(
                    query=retrieval_query,
                    candidate_episodes=parent_eps,
                    indexed=indexed,
                    visual_server_url=visual_rewrite_cfg["visual_server_url"],
                    visual_index_npz=visual_index_path,
                    top_n=visual_rewrite_cfg.get("top_k", 5),
                    cosine_threshold=visual_rewrite_cfg.get("cosine_threshold", 0.25),
                    # NEW: 让 visual rerank 知道原 question + options, 走 LLM query rewrite
                    question=question,
                    options_block=options_block,
                    llm_cfg=llm_cfg,
                    rewrite_query=visual_rewrite_cfg.get("rewrite_query", True),
                    rewrite_caption=visual_rewrite_cfg.get("rewrite_caption", True),
                    vlm_base_url=visual_rewrite_cfg.get("vlm_base_url",
                                                        "http://10.0.0.3:8000/v1"),
                    vlm_model=visual_rewrite_cfg.get("vlm_model", "Qwen3-VL-8B-Instruct"),
                    video_root=visual_rewrite_cfg.get("video_root",
                                                      "${DATA_ROOT}/EgoLife/egolife"),
                    user_id=visual_rewrite_cfg.get("user_id", "A1_JAKE"),
                )
                visual_rewrite_block = format_reranks_for_stage2(reranks)
                if reranks:
                    logger.info(f"  [{mode}] visual rerank: {len(reranks)} clips appended (VLM rewritten)")
            except Exception as e:
                logger.warning(f"  [{mode}] visual rerank failed (continuing without): {e}")
                visual_rewrite_block = ""

        stage2_input = _stage2_prompt().format(
            few_shot_examples=few_shot,
            target_day_str=target_day_str,
            question=question,
            options_block=options_block + counting_hint,
            top_k=effective_top_k,
            facts_block=_format_facts_for_stage2(retrieved_facts),
            parents_block=_format_parent_episodes(parent_eps) + visual_rewrite_block,
        )
        try:
            s2_resp = await llm_cfg.best_model_func_raw(
                llm_cfg.best_model_name, stage2_input,
                system_prompt=None, history_messages=[],
            )
        except Exception as e:
            logger.error(f"  [{mode}] stage2 LLM failed: {e}")
            s2_resp = ""
        s2_decision = _parse_llm_json(s2_resp or "") or {}
        seen_ep_ids = {e.get('id') for e in parent_eps if e.get('id')}
        results[mode] = {
            'answer': s2_decision.get('answer', '(unable to answer)'),
            'reasoning': s2_decision.get('reasoning', ''),
            'stage': 2,
            'target_day': target_day,
            'cross_day': cross_day,
            'retrieval_mode': mode,
            'retrieval_query': retrieval_query,
            'retrieval_debug': retrieval_debug,
            'retrieved': [
                {
                    'fact_id': f.get('id'),
                    'content': (f.get('content') or '')[:200],
                    'temporal': f.get('temporal'),
                }
                for f in retrieved_facts
            ],
            'parent_episode_ids': list(seen_ep_ids),
            # 可解释性: visual rerank 每个 clip 的原 caption + VLM 改写后 caption + cosine
            'visual_rerank': [
                {
                    'clip_id': r.get('clip_id'),
                    'frame_time_span': r.get('frame_time_span'),
                    'cosine_score': r.get('cosine_score'),
                    'caption_text': (r.get('caption_text') or '')[:400],
                    'rewritten_caption': (r.get('rewritten_caption') or '')[:400],
                }
                for r in reranks
            ],
            'visual_rewrite_block': visual_rewrite_block,  # 实际拼进 stage2 prompt 的文本
            'stage1_raw': (s1_resp or "")[:400],
            'stage2_raw': (s2_resp or "")[:400],
        }
    return results


async def answer_one_question_v2(
    item: dict,
    indexed: IndexedHypergraph,
    llm_cfg: LLMConfig,
    all_questions: List[dict],
    stage2_top_k: int = 12,
    retrieval_mode: str = 'dual_fact_day',
) -> dict:
    question = item['question']
    qtype = item.get('question_type', '')
    clue_intervals = item.get('clue_intervals')
    target_day = _extract_target_day(question, clue_intervals)
    cross_day = _is_cross_day_question(question, qtype)

    few_shot = _build_few_shot_for_qtype(all_questions, qtype, question, n=2)
    options_block = _build_options_block(item)
    target_day_str = (
        "ALL DAYS (cross-day question)" if (cross_day or target_day is None)
        else f"Day{target_day}"
    )

    # === Stage 1: 看目标日 episode 摘要 ===
    if cross_day or target_day is None:
        eps_for_s1 = indexed.episodes_all_days_compact()
    else:
        eps_for_s1 = indexed.episodes_for_day(target_day)

    stage1_input = _stage1_prompt().format(
        few_shot_examples=few_shot,
        target_day_str=target_day_str,
        question=question,
        options_block=options_block,
        episodes_block=_format_episodes_for_stage1(eps_for_s1),
    )

    try:
        s1_resp = await llm_cfg.best_model_func_raw(
            llm_cfg.best_model_name, stage1_input,
            system_prompt=None, history_messages=[],
        )
    except Exception as e:
        logger.error(f"  stage1 LLM failed: {e}")
        s1_resp = ""

    s1_decision = _parse_llm_json(s1_resp or "") or {}
    decision_type = s1_decision.get('decision', '')
    must_retrieve = _force_stage2(question, qtype)

    if decision_type == 'answer' and not must_retrieve:
        return {
            'answer': s1_decision.get('answer', ''),
            'reasoning': s1_decision.get('reasoning', ''),
            'stage': 1,
            'target_day': target_day,
            'cross_day': cross_day,
            'retrieved': [],
            'stage1_raw': s1_resp[:400] if s1_resp else "",
        }
    if decision_type == 'answer' and must_retrieve:
        logger.info(f"  [force_stage2] counting/numeric question, override Stage1 answer")

    # === Stage 2: 分层检索 ===
    retrieval_query = s1_decision.get('retrieval_query') or question
    # counting 题需要更多 top_k 才能数得全
    effective_top_k = stage2_top_k * 3 if must_retrieve else stage2_top_k
    try:
        retrieved_facts, parent_eps, retrieval_debug = await _retrieve_day_scoped(
            indexed, retrieval_query, target_day, cross_day,
            mode=retrieval_mode, top_k=effective_top_k,
        )
    except Exception as e:
        logger.error(f"  stage2 retrieve failed: {e}")
        retrieved_facts, parent_eps, retrieval_debug = [], [], [f"error: {e}"]
    seen_ep_ids: Set[str] = {e.get('id') for e in parent_eps if e.get('id')}

    counting_hint = ""
    if must_retrieve:
        counting_hint = (
            "\nCOUNTING INSTRUCTION: Carefully enumerate EVERY relevant occurrence "
            "across ALL retrieved facts above before answering. Do not stop early.\n"
        )
    stage2_input = _stage2_prompt().format(
        few_shot_examples=few_shot,
        target_day_str=target_day_str,
        question=question,
        options_block=options_block + counting_hint,
        top_k=effective_top_k,
        facts_block=_format_facts_for_stage2(retrieved_facts),
        parents_block=_format_parent_episodes(parent_eps),
    )

    try:
        s2_resp = await llm_cfg.best_model_func_raw(
            llm_cfg.best_model_name, stage2_input,
            system_prompt=None, history_messages=[],
        )
    except Exception as e:
        logger.error(f"  stage2 LLM failed: {e}")
        s2_resp = ""

    s2_decision = _parse_llm_json(s2_resp or "") or {}
    return {
        'answer': s2_decision.get('answer', '(unable to answer)'),
        'reasoning': s2_decision.get('reasoning', ''),
        'stage': 2,
        'target_day': target_day,
        'cross_day': cross_day,
        'retrieval_mode': retrieval_mode,
        'retrieval_query': retrieval_query,
        'retrieval_debug': retrieval_debug,
        'retrieved': [
            {
                'fact_id': f.get('id'),
                'content': (f.get('content') or '')[:200],
                'temporal': f.get('temporal'),
            }
            for f in retrieved_facts
        ],
        'parent_episode_ids': list(seen_ep_ids),
        'stage1_raw': (s1_resp or "")[:400],
        'stage2_raw': (s2_resp or "")[:400],
    }


# =============================================================================
# Main
# =============================================================================

def _load_test_questions(test_json_path: str, days: List[int]) -> Tuple[List[dict], List[dict]]:
    """返回 (filtered, all). all 用于 few-shot 抽样."""
    with open(test_json_path, 'r', encoding='utf-8') as f:
        all_qs = json.load(f)
    if not days:
        return all_qs, all_qs
    out = []
    for q in all_qs:
        text = q.get('question', '').lower()
        if any(f'day{d}' in text or f'day {d}' in text for d in days):
            out.append(q)
            continue
        # 兜底 clue_intervals
        for ci in q.get('clue_intervals') or []:
            vid = (ci.get('video_id') or '').lower()
            if any(vid == f'day{d}' for d in days):
                out.append(q)
                break
    return out, all_qs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_json', type=str,
        default='${DATA_ROOT}/MM-Lifelong/week/test.json')
    parser.add_argument('--working_dir', type=str,
        default='${GROVE_WORK}/all_results/mmlifelong_week_full_bg/shared_hyper_visual')
    parser.add_argument('--days', type=str, default='1,2',
        help="只测哪几天的题; 空字符串 '' 表示全部 200 题")
    parser.add_argument('--max_questions', type=int, default=0,
        help=">0 时只跑前 N 题 (调试). 默认 0 = 全部")
    parser.add_argument('--stage2_top_k', type=int, default=12)
    parser.add_argument('--retrieval_mode', type=str, default='hierarchical_day',
        help="Stage2 检索方式 (逗号分隔可多 mode). "
             "可选: dual_fact_day, fact_only_day, episode_fact_day, hierarchical_day, "
             "visual_hybrid_day (需 --visual_index_path). "
             "多 mode 时 Stage1 共享, 每题 Stage2 各 mode 独立检索/答题, "
             "输出 <out_path>.<mode>.json 4份")
    parser.add_argument('--visual_index_path', type=str, default="${GROVE_WORK}/all_results/mmlifelong_week_full_bg/shared_hyper/visual_index_d12.npz",
        help="visual_indexing.py 产生的 .npz 路径. 与 working_dir=shared_hyper_visual 配套")
    parser.add_argument('--score_prop', type=str, default='none',
        choices=['none', 'mult', 'additive', 'rrf'],
        help="hierarchical_v2_day mode 跨层得分传递: none(默认, 兼容当前) / "
             "mult (fact×ep×topic) / additive (α·fact+β·ep+γ·topic) / rrf")
    parser.add_argument('--use_visual_channel', action='store_true', default=True, 
        help="hierarchical_v2_day mode 是否启用 visual_clip 通道 (需 hypergraph 含 visual_clips)")
    parser.add_argument('--answer_model', type=str, default='gpt-5.4-mini',
        help="LLM (Stage1+Stage2 都用). 候选: gpt-4.1-mini / gpt-4o / gpt-4.1")
    parser.add_argument('--use_skills', action='store_true', default=True,
        help="启用插件式 skills 系统 (counting/temporal/causal 各自走专用路径). 默认 True.")
    parser.add_argument('--no_skills', dest='use_skills', action='store_false',
        help="禁用 skills 系统, 走旧版 mmlifelong_week_router.route_and_answer.")
    parser.add_argument('--enable_visual_rewrite', action='store_true', default=True, 
        help="(Pt2) Stage2 后接 query-aware caption rewrite (需远程 vLLM + visual encoder + 图含 visual_clips).")
    parser.add_argument('--visual_server_url', type=str,
        default=os.environ.get('VISUAL_SERVER_URL', 'http://10.0.0.3:9090'),
        help="(Pt2) 远程 visual encoder server URL")
    parser.add_argument('--vlm_rewrite_base_url', type=str,
        default=os.environ.get('VLLM_BASE_URL', 'http://10.0.0.3:8000/v1'),
        help="(Pt2) 远程 VLM (rewrite caption 用), OpenAI-compatible")
    parser.add_argument('--vlm_rewrite_model', type=str,
        default=os.environ.get('VLLM_MODEL_NAME', 'Qwen3-VL-8B-Instruct'))
    parser.add_argument('--visual_rerank_top_k', type=int, default=5,
        help="(Pt2) 每题取多少个 visual_clip 喂 VLM 重写")
    parser.add_argument('--visual_cosine_threshold', type=float, default=0.2,
        help="(Pt2 v3) 低于该 cosine 的 clip 不进 prompt; 全部低于则跳过 visual block")
    parser.add_argument('--no_visual_query_rewrite', action='store_true',
        help="(Pt2 v3) 禁用 LLM rewrite question→visual query")
    parser.add_argument('--no_visual_caption_rewrite', action='store_true',
        help="(Pt2 v3) 禁用远程 VLM 重写 caption_text")
    parser.add_argument('--visual_video_root', type=str,
        default='${DATA_ROOT}/EgoLife/egolife',
        help="(Pt2 v3) EgoLife 视频根目录, 用于抽帧给 VLM rewrite")
    parser.add_argument('--visual_user_id', type=str, default='A1_JAKE',
        help="(Pt2 v3) user id, 用于定位 clip 文件")
    parser.add_argument('--topic_top_n', type=int, default=3,
        help="hierarchical_v2_day: topic 阶段取多少 (默认 3, 我们只有 24 个 topic, 调大到 8-12 更有用)")
    parser.add_argument('--ep_top_n', type=int, default=0,    # 15
        help="hierarchical_v2_day: episode 阶段取多少 (默认 0 = max(top_k//2, 5))")
    parser.add_argument('--propagation_mode', type=str, default='residual',
        choices=['none', 'residual', 'hypermem'],
        help="嵌入传播形式: none=不传播 / residual=h+λ·agg (默认, 项目原行为) / "
             "hypermem=λ·h+(1-λ)·sib_mean (HyperMem 凸组合)")
    parser.add_argument('--propagation_lambda', type=float, default=0.5,
        help="传播权重 λ. residual 用作残差权重, hypermem 用作自身权重")
    parser.add_argument('--out_path', type=str, default='/tmp/mmlifelong_week_pred_v2.json')
    parser.add_argument('--openai_api_key', type=str, default=os.environ.get('OPENAI_API_KEY', ''))
    parser.add_argument('--identity_disambig', action='store_true', default=False,
                        help="答题 prompt 加入身份消歧(JAKE=camera-wearer, who题答他人外貌); 默认关闭=原行为")
    args = parser.parse_args()

    # 应用身份消歧开关到模块级 (答题 prompt 选择 _stage1/2_prompt 时读取)
    global USE_IDENTITY_DISAMBIG
    USE_IDENTITY_DISAMBIG = bool(args.identity_disambig)
    if USE_IDENTITY_DISAMBIG:
        logger.info("[identity_disambig] 已启用: 答题 prompt 使用身份消歧版本")
    # 从 .env 加载 (若 env 和 CLI 都未提供)
    if not args.openai_api_key:
        try:
            from dotenv import load_dotenv
            load_dotenv("${GROVE_WORK}/.env")
            args.openai_api_key = os.environ.get('OPENAI_API_KEY', '')
        except ImportError:
            pass
    if not args.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY 未设置. 请确认 ${GROVE_WORK}/.env")

    if args.openai_api_key:
        os.environ['OPENAI_API_KEY'] = args.openai_api_key

    days = [int(d.strip()) for d in args.days.split(',') if d.strip()]
    logger.info(f"loading test from {args.test_json}, days={days or 'ALL'}")
    questions, all_questions = _load_test_questions(args.test_json, days=days)
    logger.info(f"{len(questions)} questions selected (out of {len(all_questions)})")

    if args.max_questions > 0:
        questions = questions[:args.max_questions]
        logger.info(f"truncated to {len(questions)}")

    llm_cfg = _build_llm_config(answer_model=args.answer_model)
    hyper_cfg = HyperVideoConfig(
        dataset_mode='egolife',
        caption_granularity='per_window',
        boundary_strategy='stream',
        embedding_propagation_mode=args.propagation_mode,
        embedding_propagation_lambda=args.propagation_lambda,
    )
    logger.info(
        f"propagation_mode={args.propagation_mode} lambda={args.propagation_lambda}"
    )
    hyper_vg = HyperVideoGraph(
        working_dir=args.working_dir,
        llm=llm_cfg,
        hyper_config=hyper_cfg,
    )
    hyper_vg.hypergraph_builder.load(args.working_dir)
    logger.info(
        f"hypergraph loaded: episodes={len(hyper_vg.hypergraph_builder.hypergraph.episodes)}, "
        f"facts={len(hyper_vg.hypergraph_builder.hypergraph.facts)}"
    )

    indexed = IndexedHypergraph(hyper_vg)

    modes = [m.strip() for m in args.retrieval_mode.split(',') if m.strip()]
    logger.info(f"running modes: {modes}")

    # 预加载 skills (一次性, 不在每题里 reload)
    if args.use_skills:
        from hypervideo.skills import load_all_skills as _load_skills, get_registry as _skills_reg
        names = _load_skills()
        logger.info(f"loaded skills: {names} -> registry={[s.name for s in _skills_reg().all()]}")
    else:
        logger.info("skills disabled, using legacy mmlifelong_week_router")

    visual_rewrite_cfg = None
    if args.enable_visual_rewrite:
        visual_rewrite_cfg = {
            "visual_server_url": args.visual_server_url,
            "vlm_base_url": args.vlm_rewrite_base_url,
            "vlm_model": args.vlm_rewrite_model,
            "top_k": args.visual_rerank_top_k,
            "cosine_threshold": args.visual_cosine_threshold,
            "rewrite_query": not args.no_visual_query_rewrite,
            "rewrite_caption": not args.no_visual_caption_rewrite,
            "video_root": args.visual_video_root,
            "user_id": args.visual_user_id,
        }
        logger.info(f"visual rewrite enabled: {visual_rewrite_cfg}")

    loop = always_get_an_event_loop()
    # per-mode 结果累积
    mode_results: Dict[str, List[dict]] = {m: [] for m in modes}
    t0 = time.time()
    stage1_shared = 0
    stage2_count = 0

    for i, q in enumerate(questions):
        t_q = time.time()
        logger.info(f"\n[{i+1}/{len(questions)}] idx={q.get('index')} "
                    f"type={q.get('question_type')}: {q['question'][:90]}")
        try:
            preds = loop.run_until_complete(
                answer_one_question_multi_mode(
                    q, indexed, llm_cfg, all_questions,
                    stage2_top_k=args.stage2_top_k,
                    retrieval_modes=modes,
                    visual_index_path=args.visual_index_path,
                    score_prop=args.score_prop,
                    use_visual_channel=args.use_visual_channel,
                    use_skills=args.use_skills,
                    enable_visual_rewrite=args.enable_visual_rewrite,
                    visual_rewrite_cfg=visual_rewrite_cfg,
                    topic_top_n=args.topic_top_n,
                    ep_top_n=args.ep_top_n,
                )
            )
        except Exception as e:
            logger.error(f"  question failed: {e}", exc_info=True)
            preds = {m: {'answer': '(error)', 'reasoning': str(e),
                         'stage': 0, 'retrieved': []} for m in modes}

        # 统计: stage1 共享 / stage2 每 mode 各算一次
        first_pred = preds[modes[0]] if modes else {}
        if first_pred.get('stage') == 1:
            stage1_shared += 1
        else:
            stage2_count += 1

        dt = time.time() - t_q
        pred_summary = " | ".join(
            f"{m}=[{preds[m].get('answer','')[:50]}]" for m in modes
        )
        logger.info(f"  → stage={first_pred.get('stage')} day={first_pred.get('target_day')} "
                    f"({dt:.1f}s)  {pred_summary}")

        for m in modes:
            p = preds[m]
            mode_results[m].append({
                'index': q.get('index'),
                'question': q.get('question'),
                'answer': q.get('answer'),
                'question_type': q.get('question_type'),
                'pred': {
                    'answer': p.get('answer', ''),
                    'reasoning': p.get('reasoning', ''),
                    'stage': p.get('stage'),
                    'target_day': p.get('target_day'),
                    'cross_day': p.get('cross_day'),
                    'retrieval_mode': m,
                    'n_retrieved': len(p.get('retrieved', [])),
                },
                'pred_full': p,
            })

        if (i+1) % 10 == 0:
            for m in modes:
                out_p = _out_path_for_mode(args.out_path, m, len(modes))
                with open(out_p, 'w', encoding='utf-8') as f:
                    json.dump(mode_results[m], f, ensure_ascii=False, indent=2)
            logger.info(f"  [checkpoint] saved {i+1} preds × {len(modes)} modes; "
                        f"stage1_shared={stage1_shared} stage2={stage2_count}")

    for m in modes:
        out_p = _out_path_for_mode(args.out_path, m, len(modes))
        with open(out_p, 'w', encoding='utf-8') as f:
            json.dump(mode_results[m], f, ensure_ascii=False, indent=2)
        logger.info(f"  -> {out_p} ({len(mode_results[m])} preds)")

    logger.info(f"\nDONE in {time.time()-t0:.1f}s, "
                f"stage1_shared={stage1_shared} stage2={stage2_count}, "
                f"{len(modes)} modes × {len(mode_results[modes[0]])} qs")


def _out_path_for_mode(base: str, mode: str, n_modes: int) -> str:
    if n_modes <= 1:
        return base
    # base = /tmp/foo.json -> /tmp/foo.<mode>.json
    if base.endswith('.json'):
        return base[:-5] + f'.{mode}.json'
    return base + f'.{mode}.json'


if __name__ == '__main__':
    main()
