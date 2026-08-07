"""
OVO-Bench 推理检索入口 — 使用 HyperVideoGraph 的层次检索替代原 VDB/KG 检索

镜像 ovobench_retrieval.py 的功能，但使用三层超图（Topic→Episode→Fact）
替代原有的 streaming_videorag_query。

流程：
  1. 从 working_dir 加载已经构建好的 hypergraph.json（由
     ovobench_hyper_processing.py 生成）+ streaming_checkpoint.json 里的
     min/second captions
  2. REALTIME 任务（STU/OJR/ATR/ACR/OCR/FPD）：直接用 recent + global
     captions 回答，不走检索
  3. BACKWARD 任务（EPM/ASI/HLD）：最多 2 轮迭代，
     LLM 请求检索时调用 HyperVideoGraph.retrieve(query, time_span)

建图与推理检索是分开的两个阶段，本脚本仅做推理，不涉及 caption 生成。
"""

# Pre-import nano_vectordb before transformers locks libstdc++ (see mmlifelong_week_retrieval_v2.py)
import torch  # noqa: F401
try:
    import nano_vectordb as _nvdb_preload  # noqa: F401
except Exception:
    pass

import os
import sys
import argparse
import asyncio
import json
import logging
import re
import time
from dataclasses import asdict
from typing import List, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    _pre_parser = argparse.ArgumentParser(add_help=False)
    _pre_parser.add_argument('--cuda', type=str, default='1')
    _pre_args, _ = _pre_parser.parse_known_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = _pre_args.cuda

from videorag._llm import (
    LLMConfig, openai_embedding, bge_m3_embedding,
    gpt_4o_mini_complete,
)
from videorag._utils import always_get_an_event_loop

from hypervideo.hyper_video_graph import HyperVideoGraph
from hypervideo.config import HyperVideoConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 全局 hyper_config 单例 (由 main() set 或 env var 默认), 让 forward / json_eval / 其它 import 此模块的脚本共用
_hyper_config_singleton: HyperVideoConfig = None  # type: ignore


def get_hyper_config() -> HyperVideoConfig:
    """返回当前 process 的 HyperVideoConfig.

    优先级: main() 显式 set > env var > 默认 (residual, λ=0.5).
    env var: HYPERVIDEO_PROPAGATION_MODE / HYPERVIDEO_PROPAGATION_LAMBDA.
    """
    global _hyper_config_singleton
    if _hyper_config_singleton is None:
        _hyper_config_singleton = HyperVideoConfig(
            embedding_propagation_mode=os.environ.get("HYPERVIDEO_PROPAGATION_MODE", "residual"),
            embedding_propagation_lambda=float(
                os.environ.get("HYPERVIDEO_PROPAGATION_LAMBDA", "0.5")
            ),
        )
    return _hyper_config_singleton


# ==================== 任务分类 ====================
# Real-Time Visual Perception：直接使用 recent captions 回答
REALTIME_TASKS = {"STU", "OJR", "ATR", "ACR", "OCR", "FPD"}
# Backward Tracing：可能需要从超图检索历史事实
BACKWARD_TASKS = {"EPM", "ASI", "HLD"}


# ==================== LLM 配置 ====================

gpt5_2_llm_config1 = LLMConfig(
    embedding_func_raw=bge_m3_embedding,
    embedding_model_name="BAAI/bge-m3",
    embedding_dim=1024,
    embedding_max_token_size=8192,
    embedding_batch_num=32,
    embedding_func_max_async=16,
    query_better_than_threshold=0.2,

    best_model_func_raw=gpt_4o_mini_complete,
    # default: gpt-4.1-mini (org-verified, 同 mmlifelong); --answer_model 可改成 gpt-5.4-nano / gpt-5.4-mini
    best_model_name=os.environ.get("HYPERVIDEO_ANSWER_MODEL", "gpt-4.1-mini"),
    best_model_max_token_size=32768,
    best_model_max_async=16,

    cheap_model_func_raw=gpt_4o_mini_complete,
    cheap_model_name="gpt-4o-mini",
    cheap_model_max_token_size=32768,
    cheap_model_max_async=16,
)

gpt5_2_llm_config2 = LLMConfig(
    embedding_func_raw=openai_embedding,
    embedding_model_name="text-embedding-3-small",
    embedding_dim=1536,
    embedding_max_token_size=8192,
    embedding_batch_num=32,
    embedding_func_max_async=16,
    query_better_than_threshold=0.2,

    best_model_func_raw=gpt_4o_mini_complete,
    best_model_name=os.environ.get("HYPERVIDEO_ANSWER_MODEL", "gpt-4.1-mini"),
    best_model_max_token_size=32768,
    best_model_max_async=16,

    cheap_model_func_raw=gpt_4o_mini_complete,
    cheap_model_name="gpt-4o-mini",
    cheap_model_max_token_size=32768,
    cheap_model_max_async=16,
)


# ==================== Prompt 模板（复用 ovobench_retrieval.py） ====================

OVOBENCH_REALTIME_PROMPT = """
You are an egocentric video question-answering assistant
designed for the OVO-Bench real-time visual perception tasks.

This is a TRAINING-FREE, DIRECT-ANSWER reasoning process.

You are given real-time egocentric video captions:
- RECENT_CAPTIONS: detailed second-level captions from the LAST 10 SECONDS of the video (the moment the question is asked).
- GLOBAL_CAPTIONS: minute-level summaries covering the entire video up to the current moment.

You must answer the question directly based on the provided captions.
No retrieval is allowed.

------------------------------------------------------------
Task Types You Handle
------------------------------------------------------------
- STU (Spatial-Temporal Understanding): spatial layout, positions, temporal order of visible events
- OJR (Object Relationship): relationships between visible objects/people
- ATR (Attribute Recognition): colors, shapes, sizes, materials of visible objects
- ACR (Action Recognition): what actions are currently happening or just happened
- OCR (Text Recognition): reading text, signs, labels visible in the scene
- FPD (Future Prediction): predicting what will happen next based on current visual context

------------------------------------------------------------
Reasoning Requirements
------------------------------------------------------------
- Focus primarily on RECENT_CAPTIONS for real-time perception questions.
- Use GLOBAL_CAPTIONS for additional context when needed.
- Ground all reasoning in the provided captions.
- Do NOT invent objects, actions, or states not mentioned in captions.
- Choose the option most consistent with available evidence.

------------------------------------------------------------
Output Format (STRICT)
------------------------------------------------------------

{
  "answer": "<exact option text>",
  "reasoning": "<concise explanation grounded in captions>"
}

Output ONLY the JSON object. No additional text.
"""

OVOBENCH_BACKWARD_RETRIEVAL_PROMPT = """
You are an egocentric video question-answering decision assistant
designed for the OVO-Bench backward tracing tasks.

This process uses a three-layer semantic hypergraph
(Topic → Episode → Fact) built from the video's captions.

You are given:
- ALL_EPISODE_SUMMARIES: chronological list of every episode's title + summary
  for the entire video so far (a global skeleton of what has happened).
- NEARBY_EPISODES: the most recent N episodes near the question time, with full
  summary AND description (more visual / textual detail than ALL_EPISODE_SUMMARIES).
- RETRIEVED_CONTEXT: facts / episode details retrieved from the hypergraph
  in previous rounds (empty in Round 1).

------------------------------------------------------------
Task Types
------------------------------------------------------------
- EPM (Episodic Memory): past events, who / what / where earlier in the video
- ASI (Action Sequence Inference): sequence / order of past actions
- HLD (Historical Location/Detail): where objects were, what happened earlier

------------------------------------------------------------
Decision Rules
------------------------------------------------------------

UP TO TWO retrievals are allowed (Round 1 → optional retrieval → Round 2 →
optional retrieval → Round 3 must answer). The current round and remaining
retrievals are stated in ROUND_STATUS.

NON-FINAL ROUND (you may answer OR request retrieval)

You should ANSWER immediately whenever the visual evidence already in
ALL_EPISODE_SUMMARIES + NEARBY_EPISODES + (any RETRIEVED_CONTEXT) is sufficient
to pick exactly one option:
- A specific event / action / object mentioned in an episode covers the question.
- Exactly one option is consistent with that evidence.
- For ASI ordering / HLD location questions, the relevant episodes ALREADY
  describe the events and ordering with enough detail.

Only request retrieval when the existing evidence is genuinely insufficient
(e.g. the question targets a fine detail / count / object that is NOT mentioned
in any episode summary, nearby description, or already-retrieved fact).

DO NOT request retrieval just to "be safe" — direct answer is preferred when
the evidence supports it. Do not waste retrieval rounds on questions that
the episode summaries already answer.

FINAL ROUND (no retrieval allowed — you MUST answer)

You MUST output one of the listed options:

- DEFAULT: pick the option that is most consistent with the available
  evidence (episode summaries + nearby details + retrieved facts). It is
  acceptable to make a best guess from partial evidence — do not refuse
  to answer just because evidence is incomplete.
- UNABLE OPTION: only choose an option meaning "Unable to answer" / "Cannot
  be determined" when BOTH:
    1. The option list literally contains such a choice, AND
    2. The visual evidence is genuinely insufficient — i.e. no episode, no
       nearby description, and no retrieved fact mentions the queried entity
       / action / detail at all.
  If even one piece of evidence weakly supports a concrete option, prefer
  that concrete option over the unable option.
- Never fabricate new evidence.

------------------------------------------------------------
Retrieval Query Requirements (only when decision = need_retrieval)
------------------------------------------------------------

- Output ONE concise English sentence as the retrieval query.
- Must specify:
  • The temporal segment or event you need
  • The specific object / person / action / count being asked about
  • Include the answer options in parentheses so the retriever can prioritise

------------------------------------------------------------
Output Format (STRICT)
------------------------------------------------------------

Answer:
{
  "decision": "answer",
  "answer": "<exact option text>",
  "reasoning": "<concise grounding in episode summaries / retrieved facts>"
}

Need Retrieval (only allowed in NON-FINAL rounds):
{
  "decision": "need_retrieval",
  "retrieval_query": "<one-sentence retrieval query including options>"
}

Output ONLY the JSON object. No additional text.
"""


# ==================== 工具函数 ====================

def _parse_llm_json(response: str) -> dict:
    """从 LLM 响应中提取 JSON（处理 markdown 代码块）"""
    if not response:
        return None
    cleaned = response.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:-1]) if len(lines) > 2 else cleaned
    m = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def _extract_option_letter(text: str, options: list = None) -> str:
    """提取选项字母 A/B/C/D/E（与 ovobench_retrieval.py 一致）"""
    if not text:
        return None
    text = text.strip()
    labels = "ABCDEFGHIJ"

    m = re.match(r'^[(\s]*([A-Ea-e])[).\s:,\-]', text)
    if m:
        return m.group(1).upper()
    if len(text) == 1 and text.upper() in labels:
        return text.upper()
    m = re.match(r'^([A-Ea-e])[.:\s)\-]', text)
    if m:
        return m.group(1).upper()

    if options:
        text_lower = text.lower().strip()
        text_clean = re.sub(r'^[(\s]*[A-Ea-e][).\s:,\-]+\s*', '', text_lower).strip()
        for i, opt in enumerate(options):
            if i >= len(labels):
                break
            opt_lower = opt.lower().strip()
            if text_lower == opt_lower or text_clean == opt_lower:
                return labels[i]
            prefixed = f"{labels[i].lower()}. {opt_lower}"
            if text_lower == prefixed or text_lower.startswith(prefixed):
                return labels[i]
        for i, opt in enumerate(options):
            if i >= len(labels):
                break
            opt_lower = opt.lower().strip()
            if len(opt_lower) > 3 and (opt_lower in text_lower or text_clean in opt_lower):
                return labels[i]
    return None


def _time_span_to_seconds(time_span: str) -> float:
    """解析 '1-00:03:20-00:03:30' 返回结束秒数"""
    parts = time_span.split("-", 1)
    if len(parts) < 2:
        return 0.0
    time_part = parts[1]
    times = time_part.split("-")
    if len(times) < 2:
        return 0.0
    try:
        h, m, s = times[1].split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)
    except (ValueError, IndexError):
        return 0.0


def _get_last_n_seconds_captions(second_captions: list, n_seconds: int = 10) -> list:
    """取视频最后 n_seconds 的 second_captions"""
    if not second_captions:
        return []
    last_end = _time_span_to_seconds(second_captions[-1].get('time_span', ''))
    threshold = last_end - n_seconds
    result = [
        cap for cap in second_captions
        if _time_span_to_seconds(cap.get('time_span', '')) > threshold
    ]
    return result if result else [second_captions[-1]]


def _format_captions(captions: list) -> str:
    """将 caption dict list 格式化为文本"""
    return "\n".join(
        f"[{i+1}] Time: {cap.get('time_span', 'N/A')}\n{cap.get('caption', '')}"
        for i, cap in enumerate(captions)
    )


def _format_options(options: list) -> str:
    """选项列表 → 标注文本 (A. xxx, B. xxx, ...)"""
    labels = "ABCDEFGHIJ"
    return "\n".join(
        f"{labels[i] if i < len(labels) else str(i)}. {opt}"
        for i, opt in enumerate(options)
    )


def _gt_to_letter(gt_index: int) -> str:
    """gt 索引 → 字母"""
    labels = "ABCDEFGHIJ"
    if gt_index is not None and 0 <= gt_index < len(labels):
        return labels[gt_index]
    return None


# ==================== 实时任务 ====================

def _handle_realtime_task(
    question: str,
    options_text: str,
    recent_captions_text: str,
    global_captions_text: str,
    llm_config: LLMConfig,
) -> dict:
    """直接回答，不走检索"""
    full_prompt = f"""{OVOBENCH_REALTIME_PROMPT}

------------------------------------------------------------
QUESTION
------------------------------------------------------------
{question}

------------------------------------------------------------
OPTIONS
------------------------------------------------------------
{options_text}

------------------------------------------------------------
RECENT_CAPTIONS (last ~10 seconds)
------------------------------------------------------------
{recent_captions_text}

------------------------------------------------------------
GLOBAL_CAPTIONS
------------------------------------------------------------
{global_captions_text}
"""
    try:
        response = asyncio.run(llm_config.best_model_func_raw(
            llm_config.best_model_name,
            full_prompt,
            system_prompt=None,
            history_messages=[],
        ))
        logger.info(f"  LLM response: {str(response)[:200]}...")
        parsed = _parse_llm_json(response) if isinstance(response, str) else response
        if parsed is None:
            parsed = {"answer": "", "reasoning": str(response)}
    except Exception as e:
        logger.error(f"  LLM 调用失败: {e}")
        parsed = {"answer": "", "reasoning": str(e)}

    return {
        'answer': parsed.get('answer', ''),
        'reasoning': parsed.get('reasoning', ''),
        'round': 0,
        'mode': 'realtime_direct',
        'retrieved_context': [],
        'retrieval_history': [{"mode": "realtime_direct", **parsed}],
    }


# ==================== RT 任务专属 prompt（超图检索 v2） ====================

OVOBENCH_RT_RETRIEVAL_PROMPT = """
You are an egocentric video question-answering decision assistant
designed for the OVO-Bench REAL-TIME visual perception tasks.

This is a real-time perception task: the question is asked at a specific moment
of an ongoing egocentric video stream. Your goal is to answer based PRIMARILY
on what the camera-wearer is seeing right now (RECENT_CAPTIONS), augmented by
older context if needed.

You are given:
- RECENT_CAPTIONS: detailed second-level captions from the LAST ~10 SECONDS of
  the video (the moment the question is asked). THIS IS THE PRIMARY EVIDENCE
  for real-time perception questions.
- GLOBAL_CAPTIONS: minute-level summaries covering the entire video so far
  (coarse global context).
- ALL_EPISODE_SUMMARIES: chronological list of every episode's title + summary
  (a hypergraph-derived skeleton of what has happened so far).
- NEARBY_EPISODES: the most recent N episodes near the question time, with full
  summary AND description (more visual / textual detail).
- RETRIEVED_CONTEXT: facts / episode details retrieved from the hypergraph in
  earlier rounds (empty in Round 1).

------------------------------------------------------------
Task Types (RT — Real-Time Perception)
------------------------------------------------------------
- STU (Spatial-Temporal Understanding): spatial layout, positions, temporal
  order of events visible NOW
- OJR (Object Relationship): relationships between visible objects/people NOW
- ATR (Attribute Recognition): colors, shapes, sizes, materials of objects NOW
- ACR (Action Recognition): what actions are currently happening or just
  happened
- OCR (Text Recognition): reading text, signs, labels visible in the scene NOW
- FPD (Future Prediction): predicting what will happen next based on the
  current visual context

------------------------------------------------------------
Decision Rules
------------------------------------------------------------

UP TO TWO retrievals are allowed (Round 1 → optional retrieval → Round 2 →
optional retrieval → Round 3 must answer). The current round and remaining
retrievals are stated in ROUND_STATUS.

NON-FINAL ROUND (you may answer OR request retrieval)

You should ANSWER immediately whenever RECENT_CAPTIONS already contains the
information needed to pick exactly one option:
- For STU / OJR / ATR / ACR / OCR / FPD, the relevant evidence almost always
  appears in the LAST FEW SECONDS of captions (RECENT_CAPTIONS).
- Episodes and retrieved facts describe the PAST, which is rarely needed for
  these tasks. Use them only as supporting context.

Only request retrieval when ALL of the following hold:
1. RECENT_CAPTIONS is genuinely insufficient (the queried entity / action /
   detail is not visible at all in the last ~10 seconds), AND
2. The question explicitly references something earlier in the video (e.g.
   "earlier I saw…", "the box from before…", "compared to the previous room"),
   AND
3. ALL_EPISODE_SUMMARIES + NEARBY_EPISODES + (any RETRIEVED_CONTEXT) does not
   already cover that earlier reference.

DO NOT request retrieval just to "be safe" — for RT tasks, direct answer from
RECENT_CAPTIONS is strongly preferred. Most retrievals will hurt because the
hypergraph aggregates over the WHOLE video and tends to surface unrelated past
episodes.

FINAL ROUND (no retrieval allowed — you MUST answer)

You MUST output one of the listed options:
- DEFAULT: pick the option that is most consistent with RECENT_CAPTIONS first,
  then GLOBAL_CAPTIONS / episode summaries / retrieved facts.
- It is acceptable to make a best guess from partial evidence — do not refuse
  to answer just because evidence is incomplete.
- UNABLE OPTION: only choose "Unable to answer" / "Cannot be determined" when
  BOTH:
    1. The option list literally contains such a choice, AND
    2. NO caption (recent or global), no episode, no retrieved fact mentions
       the queried entity / action / detail at all.
  If even one piece of evidence weakly supports a concrete option, prefer that
  concrete option over the unable option.
- Never fabricate new evidence.

------------------------------------------------------------
Retrieval Query Requirements (only when decision = need_retrieval)
------------------------------------------------------------

- Output ONE concise English sentence as the retrieval query.
- Must specify:
  • The temporal segment or event you need (usually an EARLIER moment, since
    RECENT_CAPTIONS already covers the present)
  • The specific object / person / action / count being asked about
  • Include the answer options in parentheses so the retriever can prioritise

------------------------------------------------------------
Output Format (STRICT)
------------------------------------------------------------

Answer:
{
  "decision": "answer",
  "answer": "<exact option text>",
  "reasoning": "<concise grounding in RECENT_CAPTIONS / episode summaries / retrieved facts>"
}

Need Retrieval (only allowed in NON-FINAL rounds):
{
  "decision": "need_retrieval",
  "retrieval_query": "<one-sentence retrieval query including options>"
}

Output ONLY the JSON object. No additional text.
"""


# ==================== 回溯任务（超图检索） ====================

def _build_episode_blocks(hyper_vg, current_time_span: str, near_n: int = 3):
    """从 hypergraph 取 episode 列表，按 end_seconds 排序。
    返回 (all_summaries_text, near_detail_text):
    - all_summaries_text: 全部 episode 的 [time_span] subject - summary（可能很长但仅 summary）
    - near_detail_text: 最近 near_n 个 episode 的 summary + description（更详细）
    """
    from hypervideo.types import parse_frame_time_to_seconds

    eps_dict = hyper_vg.hypergraph_builder.hypergraph.episodes
    cutoff_sec = None
    if current_time_span:
        cutoff_sec = parse_frame_time_to_seconds(current_time_span, "end")

    # 仅取 cutoff 之前 episode
    eps = []
    for eid, ep in eps_dict.items():
        if cutoff_sec is not None and ep.end_seconds > cutoff_sec:
            continue
        eps.append(ep)
    eps.sort(key=lambda e: e.end_seconds)

    def _ep_subject(ep):
        return getattr(ep, 'subject', None) or getattr(ep, 'title', None) or ''

    def _ep_summary(ep):
        return getattr(ep, 'summary', '') or ''

    def _ep_desc(ep):
        return (
            getattr(ep, 'episode_description', None)
            or getattr(ep, 'description', '')
            or ''
        )

    all_lines = []
    for ep in eps:
        ts = getattr(ep, 'time_span', '')
        subj = _ep_subject(ep)
        summ = _ep_summary(ep)
        line = f"[{ts}] {subj}"
        if summ:
            line += f" — {summ}"
        all_lines.append(line)
    all_text = "\n".join(all_lines) if all_lines else "(no episodes)"

    near = eps[-near_n:] if eps else []
    near_lines = []
    for ep in near:
        ts = getattr(ep, 'time_span', '')
        subj = _ep_subject(ep)
        summ = _ep_summary(ep)
        desc = _ep_desc(ep)
        block = f"[{ts}] {subj}"
        if summ:
            block += f"\n  summary: {summ}"
        if desc:
            block += f"\n  description: {desc}"
        near_lines.append(block)
    near_text = "\n\n".join(near_lines) if near_lines else "(no nearby episodes)"
    return all_text, near_text


OVOBENCH_FULL_DUMP_PROMPT = """
You are an egocentric video question-answering assistant for OVO-Bench
backward tasks (EPM / ASI / HLD).

You are given the COMPLETE three-layer semantic hypergraph
(Topic → Episode → Fact) of the video so far, dumped in full:
- ALL_EPISODES: chronological list of every episode with both summary AND
  description.
- ALL_FACTS: chronological list of every fact (atomic event), each tagged with
  its temporal position.

You must answer the question in ONE shot — no retrieval is allowed.

------------------------------------------------------------
Decision Rules
------------------------------------------------------------

- Carefully scan ALL_EPISODES + ALL_FACTS for evidence about the question.
- Pick the option that is most consistent with the evidence.
- DEFAULT: prefer a concrete option even from partial evidence.
- UNABLE OPTION: only choose "Unable to answer" / "Cannot be determined"
  when BOTH:
    1. The option list literally contains such a choice, AND
    2. No episode, no fact, no caption mentions the queried entity / action /
       detail at all.
  If even one piece of evidence weakly supports a concrete option, prefer
  that concrete option over the unable option.
- Never fabricate evidence.

------------------------------------------------------------
Output Format (STRICT)
------------------------------------------------------------

{
  "answer": "<exact option text>",
  "reasoning": "<concise grounding citing the relevant episode/fact>"
}

Output ONLY the JSON object. No additional text.
"""


def _build_full_hypergraph_dump(hyper_vg, current_time_span: str):
    """构造完整 hypergraph dump：ALL_EPISODES (summary+description) + ALL_FACTS。
    用于纯 B 无检索 baseline。
    """
    from hypervideo.types import parse_frame_time_to_seconds

    eps_dict = hyper_vg.hypergraph_builder.hypergraph.episodes
    facts_dict = hyper_vg.hypergraph_builder.hypergraph.facts
    cutoff_sec = None
    if current_time_span:
        cutoff_sec = parse_frame_time_to_seconds(current_time_span, "end")

    # ALL_EPISODES：完整 summary + description
    eps = []
    for ep in eps_dict.values():
        if cutoff_sec is not None and ep.end_seconds > cutoff_sec:
            continue
        eps.append(ep)
    eps.sort(key=lambda e: e.end_seconds)

    ep_blocks = []
    for ep in eps:
        ts = getattr(ep, 'time_span', '')
        subj = getattr(ep, 'subject', None) or getattr(ep, 'title', None) or ''
        summ = getattr(ep, 'summary', '') or ''
        desc = (
            getattr(ep, 'episode_description', None)
            or getattr(ep, 'description', '')
            or ''
        )
        block = f"[{ts}] {subj}"
        if summ:
            block += f"\n  summary: {summ}"
        if desc:
            block += f"\n  description: {desc}"
        ep_blocks.append(block)
    all_eps_text = "\n\n".join(ep_blocks) if ep_blocks else "(no episodes)"

    # ALL_FACTS：按时间排序，全部内容
    facts = []
    for f in facts_dict.values():
        # 时间过滤通过 episode 关联：如果 fact 的所有 episode 都在 cutoff 之后，跳过
        eids = getattr(f, 'episode_ids', None) or []
        if cutoff_sec is not None and eids:
            in_window = False
            for eid in eids:
                ep = eps_dict.get(eid)
                if ep and ep.end_seconds <= cutoff_sec:
                    in_window = True
                    break
            if not in_window:
                continue
        facts.append(f)

    def _fact_sort_key(f):
        tmp = getattr(f, 'temporal', '') or ''
        # parse_frame_time_to_seconds 接受 "DAY1-HH:MM:SS" 或 "1-HH:MM:SS"，单一时间点也能解析为 start
        try:
            return parse_frame_time_to_seconds(tmp, "start")
        except Exception:
            return 0.0

    facts.sort(key=_fact_sort_key)

    fact_lines = []
    for f in facts:
        tmp = getattr(f, 'temporal', '') or '?'
        cont = getattr(f, 'content', '') or ''
        spat = getattr(f, 'spatial', '') or ''
        line = f"[{tmp}] {cont}"
        if spat:
            line += f" (loc: {spat})"
        fact_lines.append(line)
    all_facts_text = "\n".join(fact_lines) if fact_lines else "(no facts)"

    return all_eps_text, all_facts_text


def _handle_backward_full_dump(
    question: str,
    options_text: str,
    global_captions_text: str,
    second_captions: list,
    llm_config: LLMConfig,
    hyper_vg: HyperVideoGraph,
) -> dict:
    """纯 B baseline：dump 全部 episode (summary+description) + 全部 fact，
    一次性给 LLM 答题，无检索。"""
    current_time_span = ""
    if second_captions:
        current_time_span = second_captions[-1].get('time_span', '')

    all_eps_text, all_facts_text = _build_full_hypergraph_dump(
        hyper_vg, current_time_span,
    )

    full_prompt = f"""{OVOBENCH_FULL_DUMP_PROMPT}

------------------------------------------------------------
QUESTION
------------------------------------------------------------
{question}

------------------------------------------------------------
OPTIONS
------------------------------------------------------------
{options_text}

------------------------------------------------------------
ALL_EPISODES (every episode in the video so far, summary + description)
------------------------------------------------------------
{all_eps_text}

------------------------------------------------------------
ALL_FACTS (every fact in the video so far, chronologically)
------------------------------------------------------------
{all_facts_text}
"""

    try:
        response = asyncio.run(llm_config.best_model_func_raw(
            llm_config.best_model_name,
            full_prompt,
            system_prompt=None,
            history_messages=[],
        ))
        logger.info(f"    LLM response: {str(response)[:200]}...")
        parsed = _parse_llm_json(response) if isinstance(response, str) else response
        if parsed is None:
            parsed = {"answer": "", "reasoning": str(response)}
    except Exception as e:
        logger.error(f"    LLM 调用失败: {e}")
        parsed = {"answer": "", "reasoning": str(e)}

    return {
        'answer': parsed.get('answer', ''),
        'reasoning': parsed.get('reasoning', ''),
        'round': 1,
        'mode': 'backward_full_dump_no_retrieval',
        'retrieved_context': [],
        'retrieval_history': [{"mode": "full_dump_no_retrieval", **parsed}],
    }


def _handle_rt_with_retrieval(
    question: str,
    options_text: str,
    recent_captions_text: str,
    global_captions_text: str,
    second_captions: list,
    llm_config: LLMConfig,
    hyper_vg: HyperVideoGraph,
    max_rounds: int = 2,
    near_n: int = 5,
    retrieval_mode: str = "hierarchical",
) -> dict:
    """RT 任务专属检索路径 (v2):
    在 backward 路径基础上, 额外提供 RECENT_CAPTIONS + GLOBAL_CAPTIONS,
    使用 OVOBENCH_RT_RETRIEVAL_PROMPT (强调 RECENT_CAPTIONS 为主, 检索为辅).
    最多 max_rounds 轮迭代; 空检索结果时跳过 retrieved_context (不污染 prompt).
    """
    retrieved_contexts = []
    retrieval_history = []

    current_time_span = ""
    if second_captions:
        current_time_span = second_captions[-1].get('time_span', '')

    all_eps_text, nearby_eps_text = _build_episode_blocks(
        hyper_vg, current_time_span, near_n=near_n,
    )

    loop = always_get_an_event_loop()

    for round_idx in range(1, max_rounds + 1):
        logger.info(f"    [RT-Backward] Round {round_idx}/{max_rounds}")

        retrieved_text = ""
        if retrieved_contexts:
            retrieved_text = "\n\n".join(
                f"[Retrieved {i+1}]\n{ctx}"
                for i, ctx in enumerate(retrieved_contexts)
            )

        retrievals_left = max_rounds - round_idx
        if round_idx >= max_rounds:
            round_marker = (
                f"FINAL ROUND ({round_idx}/{max_rounds}) — you MUST output an "
                "answer. No more retrieval allowed."
            )
        else:
            round_marker = (
                f"Round {round_idx}/{max_rounds} — {retrievals_left} retrieval(s) "
                "remaining. Answer if RECENT_CAPTIONS suffices, else request "
                "retrieval (only when question references EARLIER moments)."
            )

        full_prompt = f"""{OVOBENCH_RT_RETRIEVAL_PROMPT}

------------------------------------------------------------
ROUND_STATUS
------------------------------------------------------------
{round_marker}

------------------------------------------------------------
QUESTION
------------------------------------------------------------
{question}

------------------------------------------------------------
OPTIONS
------------------------------------------------------------
{options_text}

------------------------------------------------------------
RECENT_CAPTIONS (last ~10 seconds, primary evidence for RT tasks)
------------------------------------------------------------
{recent_captions_text}

------------------------------------------------------------
GLOBAL_CAPTIONS (minute-level coarse global summaries)
------------------------------------------------------------
{global_captions_text}

------------------------------------------------------------
ALL_EPISODE_SUMMARIES (chronological hypergraph skeleton)
------------------------------------------------------------
{all_eps_text}

------------------------------------------------------------
NEARBY_EPISODES (last {near_n} episodes near question time, full detail)
------------------------------------------------------------
{nearby_eps_text}

------------------------------------------------------------
RETRIEVED_CONTEXT (facts retrieved from hypergraph in earlier rounds)
------------------------------------------------------------
{retrieved_text if retrieved_text else "None (no retrieval performed yet)"}
"""
        try:
            response = asyncio.run(llm_config.best_model_func_raw(
                llm_config.best_model_name,
                full_prompt,
                system_prompt=None,
                history_messages=[],
            ))
            logger.info(f"    LLM response: {str(response)[:200]}...")
            decision = _parse_llm_json(response) if isinstance(response, str) else response
            if decision is None:
                logger.error(f"    JSON 解析失败: {response}")
                decision = {"decision": "error", "error": str(response)}
        except Exception as e:
            logger.error(f"    LLM 调用失败: {e}")
            decision = {"decision": "error", "error": str(e)}

        decision['round'] = round_idx
        retrieval_history.append(decision)
        d = decision.get('decision', '')

        def _build_result(answer, reasoning):
            return {
                'answer': answer,
                'reasoning': reasoning,
                'round': round_idx,
                'mode': f'rt_backward_{retrieval_mode}',
                'retrieved_context': retrieved_contexts.copy(),
                'retrieval_history': retrieval_history,
            }

        if d in ('answer', 'forced_answer'):
            logger.info(f"    Round {round_idx}: 直接回答 (decision={d})")
            return _build_result(
                decision.get('answer', ''),
                decision.get('reasoning', ''),
            )

        elif d == 'need_retrieval':
            if round_idx >= max_rounds:
                logger.warning(f"    Round {round_idx}: 已达最大轮次, 强制回答")
                return _build_result(
                    decision.get('answer', options_text.split('\n')[0] if options_text else ''),
                    'Max retrieval rounds reached, answering with available info',
                )

            retrieval_query = decision.get('retrieval_query', '')
            logger.info(f"    Round {round_idx}: 需要检索, query: {retrieval_query}")

            try:
                retrieval_result = loop.run_until_complete(
                    hyper_vg.retrieve(
                        retrieval_query, current_time_span, mode=retrieval_mode,
                    )
                )
                retrieved_text_ctx = hyper_vg.format_retrieval_for_llm(retrieval_result)

                # v2: 空检索 fallback —— 不把 "No relevant" 字符串塞回 prompt,
                # 让 LLM 在下一轮直接基于 RECENT_CAPTIONS 答 (相当于 fallback 到 realtime).
                ctx_len = len(retrieved_text_ctx) if retrieved_text_ctx else 0
                empty_retrieval = (
                    not retrieved_text_ctx
                    or ctx_len < 100
                    or "No relevant" in retrieved_text_ctx
                )
                logger.info(
                    f"    Hyper retrieval: topics={len(retrieval_result.topics)}, "
                    f"episodes={len(retrieval_result.episodes)}, "
                    f"facts={len(retrieval_result.facts)}, "
                    f"ctx_len={ctx_len}, empty={empty_retrieval}"
                )
                if empty_retrieval:
                    logger.info(
                        f"    Round {round_idx}: 空检索, 不污染上下文, 下一轮强制基于 RECENT_CAPTIONS 答"
                    )
                    decision['empty_retrieval'] = True
                    # 不 append 到 retrieved_contexts —— 下一轮 RETRIEVED_CONTEXT 仍空,
                    # prompt 提示 "None (no retrieval performed yet)", LLM 会回到 RECENT_CAPTIONS.
                else:
                    retrieved_contexts.append(retrieved_text_ctx)

            except Exception as e:
                logger.error(f"    Retrieval failed: {e}")
                # 失败也不污染上下文
                decision['retrieval_error'] = str(e)

        else:
            logger.error(f"    未知 decision: {d}")
            if round_idx >= max_rounds:
                return _build_result(
                    options_text.split('\n')[0] if options_text else '',
                    'Max rounds reached with unknown decision',
                )

    logger.warning("    所有检索轮次完成但未得到答案")
    return {
        'answer': options_text.split('\n')[0] if options_text else '',
        'reasoning': 'Retrieval completed without clear answer',
        'round': max_rounds,
        'mode': f'rt_backward_{retrieval_mode}',
        'retrieved_context': retrieved_contexts.copy(),
        'retrieval_history': retrieval_history,
    }


def _handle_backward_task(
    question: str,
    options_text: str,
    global_captions_text: str,
    second_captions: list,
    llm_config: LLMConfig,
    hyper_vg: HyperVideoGraph,
    max_rounds: int = 3,
    near_n: int = 5,
    retrieval_mode: str = "hierarchical",
) -> dict:
    """最多 max_rounds 轮迭代：LLM 决策 → 超图检索 → LLM 再决策"""
    retrieved_contexts = []
    retrieval_history = []

    # 当前时间（用于时间过滤）：取最后一条 second_caption 的 time_span
    current_time_span = ""
    if second_captions:
        current_time_span = second_captions[-1].get('time_span', '')

    # 构建 episode 块（一次构建，两轮共享）
    all_eps_text, nearby_eps_text = _build_episode_blocks(
        hyper_vg, current_time_span, near_n=near_n,
    )

    loop = always_get_an_event_loop()

    for round_idx in range(1, max_rounds + 1):
        logger.info(f"    [Backward] Round {round_idx}/{max_rounds}")

        retrieved_text = ""
        if retrieved_contexts:
            retrieved_text = "\n\n".join(
                f"[Retrieved {i+1}]\n{ctx}"
                for i, ctx in enumerate(retrieved_contexts)
            )

        retrievals_left = max_rounds - round_idx  # 0 在最后一轮
        if round_idx >= max_rounds:
            round_marker = (
                f"FINAL ROUND ({round_idx}/{max_rounds}) — you MUST output an "
                "answer. No more retrieval allowed."
            )
        else:
            round_marker = (
                f"Round {round_idx}/{max_rounds} — {retrievals_left} retrieval(s) "
                "remaining. You may answer if evidence suffices, otherwise request "
                "retrieval."
            )

        full_prompt = f"""{OVOBENCH_BACKWARD_RETRIEVAL_PROMPT}

------------------------------------------------------------
ROUND_STATUS
------------------------------------------------------------
{round_marker}

------------------------------------------------------------
QUESTION
------------------------------------------------------------
{question}

------------------------------------------------------------
OPTIONS
------------------------------------------------------------
{options_text}

------------------------------------------------------------
ALL_EPISODE_SUMMARIES (chronological skeleton, every episode in the video so far)
------------------------------------------------------------
{all_eps_text}

------------------------------------------------------------
NEARBY_EPISODES (last {near_n} episodes near the question time, with full detail)
------------------------------------------------------------
{nearby_eps_text}

------------------------------------------------------------
RETRIEVED_CONTEXT (facts retrieved from hypergraph in earlier rounds)
------------------------------------------------------------
{retrieved_text if retrieved_text else "None (first round)"}
"""
        try:
            response = asyncio.run(llm_config.best_model_func_raw(
                llm_config.best_model_name,
                full_prompt,
                system_prompt=None,
                history_messages=[],
            ))
            logger.info(f"    LLM response: {str(response)[:200]}...")
            decision = _parse_llm_json(response) if isinstance(response, str) else response
            if decision is None:
                logger.error(f"    JSON 解析失败: {response}")
                decision = {"decision": "error", "error": str(response)}
        except Exception as e:
            logger.error(f"    LLM 调用失败: {e}")
            decision = {"decision": "error", "error": str(e)}

        decision['round'] = round_idx
        retrieval_history.append(decision)
        d = decision.get('decision', '')

        def _build_result(answer, reasoning):
            return {
                'answer': answer,
                'reasoning': reasoning,
                'round': round_idx,
                'mode': 'backward_hyper_retrieval',
                'retrieved_context': retrieved_contexts.copy(),
                'retrieval_history': retrieval_history,
            }

        if d in ('answer', 'forced_answer'):
            logger.info(f"    Round {round_idx}: 直接回答 (decision={d})")
            return _build_result(
                decision.get('answer', ''),
                decision.get('reasoning', ''),
            )

        elif d == 'need_retrieval':
            if round_idx >= max_rounds:
                logger.warning(f"    Round {round_idx}: 已达最大轮次，强制回答")
                return _build_result(
                    decision.get('answer', options_text.split('\n')[0] if options_text else ''),
                    'Max retrieval rounds reached, answering with available info',
                )

            retrieval_query = decision.get('retrieval_query', '')
            logger.info(f"    Round {round_idx}: 需要检索，query: {retrieval_query}")

            try:
                # 调用 HyperVideoGraph 的三阶段层次检索
                retrieval_result = loop.run_until_complete(
                    hyper_vg.retrieve(
                        retrieval_query, current_time_span, mode=retrieval_mode,
                    )
                )
                retrieved_text_ctx = hyper_vg.format_retrieval_for_llm(retrieval_result)

                if not retrieved_text_ctx:
                    retrieved_text_ctx = (
                        "No relevant facts or episodes found in the hypergraph."
                    )
                logger.info(
                    f"    Hyper retrieval done: topics={len(retrieval_result.topics)}, "
                    f"episodes={len(retrieval_result.episodes)}, "
                    f"facts={len(retrieval_result.facts)}, "
                    f"ctx_len={len(retrieved_text_ctx)}"
                )
                retrieved_contexts.append(retrieved_text_ctx)

            except Exception as e:
                logger.error(f"    Retrieval failed: {e}")
                retrieved_contexts.append(f"Retrieval failed: {str(e)}")

        else:
            logger.error(f"    未知 decision: {d}")
            if round_idx >= max_rounds:
                return _build_result(
                    options_text.split('\n')[0] if options_text else '',
                    'Max rounds reached with unknown decision',
                )

    logger.warning("    所有检索轮次完成但未得到答案")
    return {
        'answer': options_text.split('\n')[0] if options_text else '',
        'reasoning': 'Retrieval completed without clear answer',
        'round': max_rounds,
        'mode': 'backward_hyper_retrieval',
        'retrieved_context': retrieved_contexts.copy(),
        'retrieval_history': retrieval_history,
    }


# ==================== 单样本处理 ====================

def process_single_question(video_data: dict, args) -> dict:
    """处理一条 OVO-Bench 样本：加载超图 → 根据任务类型路由"""
    question_id = video_data['id']
    task = video_data['task']
    question = video_data['question']
    options = video_data['options'] or []
    gt_index = video_data.get('gt')

    options_text = _format_options(options)
    gt_letter = _gt_to_letter(gt_index)

    working_dir = (
        f"{args.working_dir_root}/"
        f"{args.datasets_type}_hyper{args.dir_suffix}/{question_id}_{args.caption_model_name}"
    )
    # realtime 图分散在两个 qaware 目录(视频名各自不全, 合并才覆盖全 837)。
    # 若主目录无实质图, 到 OVO_RT_FALLBACK_DIRS(逗号分隔目录名)合并查找。(2026-06-26 加, 兼容 rtb 同口径)
    def _ok(p):
        hp = os.path.join(p, "hypergraph.json")
        return os.path.exists(hp) and os.path.getsize(hp) > 1000
    if not _ok(working_dir):
        import os as _os
        for _sub in (_os.environ.get("OVO_RT_FALLBACK_DIRS", "") or "").split(","):
            _sub = _sub.strip()
            if not _sub:
                continue
            _wd = f"{args.working_dir_root}/{_sub}/{question_id}_{args.caption_model_name}"
            if _ok(_wd):
                working_dir = _wd
                break

    def _err_result(msg, err_code):
        return {
            'question_id': question_id,
            'task': task,
            'question': question,
            'options': options,
            'answer': '',
            'reasoning': msg,
            'gt': gt_index,
            'gt_letter': gt_letter,
            'pred_letter': None,
            'is_correct': None,
            'error': err_code,
        }

    if not os.path.exists(working_dir):
        logger.warning(f"  Working dir 不存在: {working_dir}")
        return _err_result(f'Working dir not found: {working_dir}', 'working_dir_not_found')

    # HyperMem 风格建图产出 frame_captions.json（帧级 caption + 窗口描述）
    fc_path = os.path.join(working_dir, "frame_captions.json")
    if not os.path.exists(fc_path):
        logger.error(f"  frame_captions 不存在: {fc_path}")
        return _err_result(
            f'frame_captions not found: {fc_path}', 'frame_captions_not_found'
        )

    with open(fc_path, 'r', encoding='utf-8') as f:
        fc_data = json.load(f)

    # 帧级 caption 作为 second_captions 等价物
    second_captions = fc_data.get('frame_captions', [])
    # 窗口描述作为 min_captions 等价物（粒度更粗的全局视角）
    min_captions = fc_data.get('window_descriptions', [])
    global_captions_text = _format_captions(min_captions)

    # 建图固定使用 openai text-embedding-3-small, 这里保持一致
    llm_config = gpt5_2_llm_config2

    # ---- 路由到任务处理 ----
    rt_use_retrieval = getattr(args, "rt_use_retrieval", False)
    if task in REALTIME_TASKS and not rt_use_retrieval:
        recent = _get_last_n_seconds_captions(second_captions, n_seconds=10)
        recent_text = _format_captions(recent)
        logger.info(
            f"  [Realtime] task={task}, recent={len(recent)}, min={len(min_captions)}"
        )
        result = _handle_realtime_task(
            question=question,
            options_text=options_text,
            recent_captions_text=recent_text,
            global_captions_text=global_captions_text,
            llm_config=llm_config,
        )

    elif task in REALTIME_TASKS and rt_use_retrieval:
        # v2: RT task 走 RT 专属检索路径 (_handle_rt_with_retrieval),
        # prompt 强调 RECENT_CAPTIONS 为主, 检索为辅; 空检索不污染上下文.
        hyper_vg = HyperVideoGraph(working_dir=working_dir, llm=llm_config, hyper_config=get_hyper_config())
        stats = hyper_vg.hypergraph_builder.hypergraph.get_stats()
        logger.info(
            f"  [RT-Retrieval-v2] task={task} mode={getattr(args, 'retrieval_mode', 'hierarchical')} "
            f"hyper_stats={stats}"
        )
        recent = _get_last_n_seconds_captions(second_captions, n_seconds=10)
        recent_text = _format_captions(recent)
        if stats.get("topics", 0) == 0 and stats.get("episodes", 0) == 0:
            logger.warning(f"  超图为空, 回退到 realtime 直接回答 (id={question_id})")
            result = _handle_realtime_task(
                question=question, options_text=options_text,
                recent_captions_text=recent_text,
                global_captions_text=global_captions_text, llm_config=llm_config,
            )
            result['mode'] = 'rt_fallback_realtime_empty_graph'
        else:
            result = _handle_rt_with_retrieval(
                question=question,
                options_text=options_text,
                recent_captions_text=recent_text,
                global_captions_text=global_captions_text,
                second_captions=second_captions,
                llm_config=llm_config,
                hyper_vg=hyper_vg,
                max_rounds=args.max_rounds,
                retrieval_mode=getattr(args, "retrieval_mode", "hierarchical"),
            )

    elif task in BACKWARD_TASKS:
        # 加载超图
        hyper_vg = HyperVideoGraph(working_dir=working_dir, llm=llm_config, hyper_config=get_hyper_config())
        stats = hyper_vg.hypergraph_builder.hypergraph.get_stats()
        logger.info(
            f"  [Backward] task={task}, second={len(second_captions)}, "
            f"min={len(min_captions)}, hyper_stats={stats}"
        )

        if stats.get("topics", 0) == 0:
            logger.warning(
                f"  超图为空，回退到 realtime 直接回答模式 (id={question_id})"
            )
            recent = _get_last_n_seconds_captions(second_captions, n_seconds=10)
            result = _handle_realtime_task(
                question=question,
                options_text=options_text,
                recent_captions_text=_format_captions(recent),
                global_captions_text=global_captions_text,
                llm_config=llm_config,
            )
            result['mode'] = 'backward_fallback_realtime'
        elif getattr(args, "no_retrieval", False):
            result = _handle_backward_full_dump(
                question=question,
                options_text=options_text,
                global_captions_text=global_captions_text,
                second_captions=second_captions,
                llm_config=llm_config,
                hyper_vg=hyper_vg,
            )
        elif getattr(args, "use_skills", False) and task in ("ASI", "HLD", "EPM"):
            # 类型化 skill (从 mmlifelong 验证的原语迁移): ASI=锚定方向扫描,
            # HLD=前提验证, EPM=锚定时刻±窗口。默认关闭, 原路径不变。
            # skill 返回 None = 自检退位 (锚定置信不足等) -> 回落原 baseline 路径
            from hypervideo.ovobench_skills import (
                handle_asi_skill, handle_hld_skill, handle_epm_skill_v2)
            _skill_fn = {"ASI": handle_asi_skill, "HLD": handle_hld_skill,
                         "EPM": handle_epm_skill_v2}[task]
            result = _skill_fn(
                question=question,
                options_text=options_text,
                global_captions_text=global_captions_text,
                second_captions=second_captions,
                llm_config=llm_config,
                hyper_vg=hyper_vg,
                retrieval_mode=getattr(args, "retrieval_mode", "hierarchical"),
            )
            if result is None:
                result = _handle_backward_task(
                    question=question,
                    options_text=options_text,
                    global_captions_text=global_captions_text,
                    second_captions=second_captions,
                    llm_config=llm_config,
                    hyper_vg=hyper_vg,
                    max_rounds=args.max_rounds,
                    retrieval_mode=getattr(args, "retrieval_mode", "hierarchical"),
                )
        else:
            result = _handle_backward_task(
                question=question,
                options_text=options_text,
                global_captions_text=global_captions_text,
                second_captions=second_captions,
                llm_config=llm_config,
                hyper_vg=hyper_vg,
                max_rounds=args.max_rounds,
                retrieval_mode=getattr(args, "retrieval_mode", "hierarchical"),
            )

    else:
        logger.warning(f"  未知任务类型: {task}, 回退到 realtime 模式")
        recent = _get_last_n_seconds_captions(second_captions, n_seconds=10)
        result = _handle_realtime_task(
            question=question,
            options_text=options_text,
            recent_captions_text=_format_captions(recent),
            global_captions_text=global_captions_text,
            llm_config=llm_config,
        )

    # ---- 评估 ----
    pred_letter = _extract_option_letter(str(result.get('answer', '')), options=options)
    is_correct = (
        pred_letter is not None and gt_letter is not None and pred_letter == gt_letter
    )
    result.update({
        'question_id': question_id,
        'task': task,
        'question': question,
        'options': options,
        'gt': gt_index,
        'gt_letter': gt_letter,
        'pred_letter': pred_letter,
        'is_correct': is_correct,
    })
    return result


# ==================== 结果保存 ====================

def save_output_results(output_results: dict, output_path: str):
    """保存结果 + 每任务/每类别准确率统计"""
    global_correct = 0
    global_total = 0
    task_stats = {}

    for qid_str, r in output_results.items():
        if qid_str == "__global_summary__":
            continue
        if r.get('is_correct') is None:
            continue
        task = r.get('task', 'unknown')
        if task not in task_stats:
            task_stats[task] = {'correct': 0, 'total': 0}
        task_stats[task]['total'] += 1
        global_total += 1
        if r.get('is_correct'):
            task_stats[task]['correct'] += 1
            global_correct += 1

    for task in task_stats:
        s = task_stats[task]
        s['accuracy'] = s['correct'] / s['total'] if s['total'] > 0 else 0.0
        s['category'] = 'realtime' if task in REALTIME_TASKS else 'backward'

    category_stats = {}
    for task, s in task_stats.items():
        cat = s['category']
        if cat not in category_stats:
            category_stats[cat] = {'correct': 0, 'total': 0}
        category_stats[cat]['correct'] += s['correct']
        category_stats[cat]['total'] += s['total']
    for cat in category_stats:
        c = category_stats[cat]
        c['accuracy'] = c['correct'] / c['total'] if c['total'] > 0 else 0.0

    output_results["__global_summary__"] = {
        "total_questions": global_total,
        "total_correct": global_correct,
        "accuracy": global_correct / global_total if global_total > 0 else 0.0,
        "per_task": task_stats,
        "per_category": category_stats,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_results, f, ensure_ascii=False, indent=2)

    if global_total > 0:
        logger.info(
            f"已保存结果到 {output_path} "
            f"(total={global_total}, correct={global_correct}, "
            f"accuracy={global_correct/global_total:.2%})"
        )
    else:
        logger.info(f"已保存结果到 {output_path} (暂无结果)")

    for task in sorted(task_stats.keys()):
        s = task_stats[task]
        logger.info(f"  {task} ({s['category']}): {s['correct']}/{s['total']} = {s['accuracy']:.2%}")


# ==================== 主入口 ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OVO-Bench HyperVideo 推理与评估（基于三层超图检索）"
    )
    parser.add_argument(
        "--data_path", type=str,
        default="${DATA_ROOT}/OVO-Bench/data/ovo_bench_filtered.json",
    )
    parser.add_argument(
        "--video_path", type=str,
        default="${DATA_ROOT}/OVO-Bench_extracted/chunked_videos",
    )
    parser.add_argument(
        "--output_path", type=str,
        default="${DATA_ROOT}/GST_VIDEORAG/output_results_ovobench_hyper.json",
    )
    parser.add_argument("--caption_model_name", type=str, default="qwenvl_3_8b_instruct")
    parser.add_argument("--max_rounds", type=int, default=3)
    parser.add_argument(
        "--no_retrieval", action="store_true",
        help="纯 B baseline: dump 全部 episode+fact 一次答题，不走超图检索",
    )
    parser.add_argument(
        "--retrieval_mode", type=str, default="hierarchical",
        choices=["hierarchical", "fact_only", "episode_fact"],
        help="超图检索层级: hierarchical(默认 topic→ep→fact) / fact_only(直接全局 fact) / episode_fact(跳 topic)",
    )
    parser.add_argument(
        "--rt_use_retrieval", action="store_true",
        help="对 RT task (STU/OJR/ATR/ACR/OCR/FPD) 也启用 _handle_backward_task 走超图检索. "
             "默认 False (RT 走原 _handle_realtime_task 不检索, 兼容旧实验)",
    )
    parser.add_argument(
        "--use_skills", action="store_true",
        help="backward 的 ASI/HLD 走类型化 skill (ASI=锚定后向扫描, HLD=前提验证, "
             "见 ovobench_skills.py). 默认 False, 原 _handle_backward_task 路径不变",
    )
    parser.add_argument('--cuda', type=str, default='1')
    parser.add_argument('--datasets_type', type=str, default="ovobench")
    parser.add_argument(
        '--only_ids', type=str, default=None,
        help="仅处理指定 id，逗号分隔，如 '12,34,56'",
    )
    parser.add_argument(
        '--working_dir_root', type=str,
        default="${DATA_ROOT}/GST_VIDEORAG/all_results",
        help="hypergraph working dir 根路径，V2 应传 ${GROVE_WORK}/all_results",
    )
    parser.add_argument(
        '--dir_suffix', type=str, default="",
        help="hypergraph 目录后缀（如 '_v2'），与 datasets_type 拼接：{datasets_type}_hyper{dir_suffix}",
    )
    parser.add_argument(
        '--answer_model', type=str, default='gpt-5.4-mini',
        help="LLM 推理模型. 候选: gpt-4.1-mini (default, 同 mmlifelong), "
             "gpt-5.4-nano, gpt-5.4-mini. paper 用 gpt-5-mini 需 org verification",
    )
    parser.add_argument(
        '--propagation_mode', type=str, default='residual',
        choices=['residual', 'hypermem', 'none'],
        help="嵌入传播: residual=h+λ·agg (默认, 项目原行为, paper-aligned) / "
             "hypermem=λ·h+(1-λ)·sib_mean / none=不传播 baseline",
    )
    parser.add_argument(
        '--propagation_lambda', type=float, default=0.5,
        help="propagation 的 λ 系数. residual: h+λ·agg, hypermem: λ·h+(1-λ)·sib",
    )
    args = parser.parse_args()

    # 把 model + propagation 设置应用到 module-level config + 子进程 env (供 forward / json_eval / 其它 import 复用)
    os.environ["HYPERVIDEO_ANSWER_MODEL"] = args.answer_model
    os.environ["HYPERVIDEO_PROPAGATION_MODE"] = args.propagation_mode
    os.environ["HYPERVIDEO_PROPAGATION_LAMBDA"] = str(args.propagation_lambda)
    gpt5_2_llm_config1.best_model_name = args.answer_model
    gpt5_2_llm_config2.best_model_name = args.answer_model
    # hyper_config 单例 (get_hyper_config() 从 env 读 — env 已 set ↑, 第一次调用就会拿到正确值)
    logger.info(f"[args] answer_model={args.answer_model} propagation_mode={args.propagation_mode} lambda={args.propagation_lambda}")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda
    logger.info(f"CUDA_VISIBLE_DEVICES={args.cuda}")

    # 从 .env 加载 OPENAI_API_KEY (不再硬编码 key)
    try:
        from dotenv import load_dotenv
        load_dotenv("${GROVE_WORK}/.env")
    except ImportError:
        pass
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY 未设置. 请确认 ${GROVE_WORK}/.env 有 OPENAI_API_KEY=sk-...")

    with open(args.data_path, "r", encoding="utf-8") as f:
        all_questions = json.load(f)
    logger.info(f"共加载 {len(all_questions)} 条样本")

    # 可选 id 过滤
    if args.only_ids:
        wanted = {s.strip() for s in args.only_ids.split(',') if s.strip()}
        all_questions = [q for q in all_questions if str(q['id']) in wanted]
        logger.info(f"按 --only_ids 过滤后剩余 {len(all_questions)} 条")

    # 断点续传
    output_results = {}
    if os.path.exists(args.output_path):
        try:
            with open(args.output_path, 'r', encoding='utf-8') as f:
                output_results = json.load(f)
            logger.info(f"加载已有结果: {len(output_results)} 条 ({args.output_path})")
        except Exception as e:
            logger.warning(f"加载旧结果失败: {e}, 从头开始")
            output_results = {}

    _ERROR_PATTERNS = (
        "RetryError", "RateLimitError", "APIError", "TimeoutError",
        "ConnectionError", "Retrieval failed", "checkpoint_not_found",
        "working_dir_not_found",
    )

    def _is_error_result(r: dict) -> bool:
        for field in ("reasoning", "error"):
            v = r.get(field)
            if isinstance(v, str):
                for pat in _ERROR_PATTERNS:
                    if pat in v:
                        return True
        return False

    t_all = time.time()
    processing_times = []
    total_q = len(all_questions)

    for loop_idx, video_data in enumerate(all_questions):
        qid = video_data['id']
        qid_str = str(qid)
        task = video_data.get('task', '?')

        # 跳过已成功处理的（除非有错误）
        if qid_str in output_results and qid_str != "__global_summary__":
            existing = output_results[qid_str]
            if existing.get('is_correct') is not None and not _is_error_result(existing):
                logger.info(
                    f"[{loop_idx+1}/{total_q}] id={qid} task={task} 已完成，跳过"
                )
                continue
            else:
                logger.info(
                    f"[{loop_idx+1}/{total_q}] id={qid} task={task} 有错误，重新处理"
                )

        t0 = time.time()
        logger.info(f"[{loop_idx+1}/{total_q}] Processing id={qid} task={task}")
        logger.info(f"  Q: {video_data['question']}")

        try:
            result = process_single_question(video_data, args)
            output_results[qid_str] = result
            dt = time.time() - t0
            processing_times.append(dt)
            logger.info(
                f"[{loop_idx+1}/{total_q}] id={qid} done | time={dt:.1f}s | "
                f"pred={result.get('pred_letter')} gt={result.get('gt_letter')} | "
                f"correct={result.get('is_correct')} | "
                f"mode={result.get('mode')} round={result.get('round')}"
            )
            if (loop_idx + 1) % 10 == 0:
                save_output_results(output_results, args.output_path)
        except Exception as e:
            dt = time.time() - t0
            logger.error(f"[{loop_idx+1}/{total_q}] id={qid} 失败: {e} (time={dt:.1f}s)")
            output_results[qid_str] = {
                'question_id': qid,
                'task': task,
                'question': video_data['question'],
                'options': video_data.get('options', []),
                'answer': '',
                'reasoning': str(e),
                'gt': video_data.get('gt'),
                'gt_letter': _gt_to_letter(video_data.get('gt')),
                'pred_letter': None,
                'is_correct': None,
                'error': str(e),
            }

    # 最终保存
    save_output_results(output_results, args.output_path)

    total_time = time.time() - t_all
    gs = output_results.get("__global_summary__", {})
    logger.info(f"\n{'=' * 80}")
    logger.info(f"OVO-Bench HyperVideo 推理完成!")
    logger.info(f"{'=' * 80}")
    logger.info(f"  总耗时: {total_time:.1f}s ({total_time/60:.2f} min)")
    logger.info(f"  Total: {gs.get('total_questions', 0)}")
    logger.info(f"  Correct: {gs.get('total_correct', 0)}")
    logger.info(f"  Accuracy: {gs.get('accuracy', 0):.2%}")
    if processing_times:
        logger.info(
            f"  Avg: {sum(processing_times)/len(processing_times):.2f}s/question"
        )
        logger.info(f"  Fastest: {min(processing_times):.2f}s")
        logger.info(f"  Slowest: {max(processing_times):.2f}s")
    logger.info(f"  Results: {args.output_path}")

    per_task = gs.get('per_task', {})
    if per_task:
        logger.info("\nPer-task breakdown:")
        for task in sorted(per_task.keys()):
            s = per_task[task]
            logger.info(
                f"  {task} ({s.get('category', '?')}): "
                f"{s['correct']}/{s['total']} = {s.get('accuracy', 0):.2%}"
            )

    per_cat = gs.get('per_category', {})
    if per_cat:
        logger.info("\nPer-category breakdown:")
        for cat in sorted(per_cat.keys()):
            c = per_cat[cat]
            logger.info(f"  {cat}: {c['correct']}/{c['total']} = {c.get('accuracy', 0):.2%}")
    logger.info(f"{'=' * 80}\n")
