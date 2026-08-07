"""Episode 级 counting / ordering 验证脚本 (新增方法, 不改动原 entity_aware_count).

核心思路 (用户提出):
  对于聚焦某一物体/事件的聚合类问题 (counting / ordering), 不在细粒度 fact 上
  统计 (entity_canonical_name 同义噪声严重 + 时间重复难去重), 而是:

    1. LLM 从问题中抽取目标 event/entity + 同义变体 (同一物体在不同 caption 里名称可能不同)
    2. Episode 级检索: 在目标日 episode 子集上用 (event + 变体) 做 BM25+embedding RRF,
       召回 top-N 候选 episode  —— episode 边界天然去重
    3. 逐候选 episode 验证该事件是否真的发生:
         - verify_mode=text : LLM 看 episode 的 frame_captions 文本判 yes/no
         - verify_mode=vlm  : Qwen3-VL 看 episode window 抽出的真实视频帧判 yes/no
    4. count = 验证为 yes 的 episode 数 (instance 计数), 或对 distinct 实例聚合

  ordering 题: 各事件分别 episode 检索 -> 取 episode.start_seconds 排序 (episode 自带时间戳)

与原 entity_aware_count (fact 级, 见 mmlifelong_week_router.py) 完全独立, 作为可选方法对比。

用法示例:
  python -m hypervideo.mmlifelong_count_episodic \
    --working_dir ${GROVE_WORK}/all_results/mmlifelong_week_full_bg/shared_hyper \
    --days 1,2,3 --verify_mode text --top_n_episodes 12 \
    --answer_model gpt-5-mini \
    --out_path ${DATA_ROOT}/claude_logs/count_episodic_text.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from typing import Dict, List, Optional, Tuple

# 复用原脚本的加载 / 工具 (只 import, 不修改)
from hypervideo.mmlifelong_week_retrieval_v2 import (
    IndexedHypergraph,
    _build_llm_config,
    _extract_target_day,
    _is_cross_day_question,
    _parse_llm_json,
)
from hypervideo.hyper_video_graph import HyperVideoGraph
from hypervideo.config import HyperVideoConfig
from videorag._utils import always_get_an_event_loop

# 从 .env 加载 key (避免硬编码)
try:
    from dotenv import load_dotenv
    load_dotenv("${GROVE_WORK}/.env")
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# =============================================================================
# Prompt
# =============================================================================

EVENT_EXTRACT_PROMPT = """\
You are analyzing a counting/ordering question about an egocentric long video.
Extract the target the question wants to count or order.

Question: {question}

Output STRICT JSON:
{{
  "target_event": "<a short canonical phrase of the event/object to count, e.g. 'interact with salesperson', 'laptop on table'>",
  "synonyms": ["<alternative wording 1>", "<alternative wording 2>", "..."],
  "count_unit": "event" | "instance" | "kind",
  "retrieval_query": "<a keyword-rich query to find relevant episodes, combine target + synonyms>"
}}

Notes:
- count_unit='event': counting how many TIMES an action/event happened (e.g. 'how many times did X talk to Y').
- count_unit='instance': counting how many physical instances of an object exist at a moment.
- count_unit='kind': counting how many DISTINCT categories/types.
- synonyms: the SAME object/event may be described with different words across captions; list 2-5 likely variants.
Output ONLY the JSON.
"""

# 单个 episode 文本验证: 该 episode 是否包含目标事件 + 该 episode 内发生了几次
EPISODE_TEXT_VERIFY_PROMPT = """\
You are verifying whether a specific event occurs within ONE episode of an egocentric video.

Target event to detect: "{target_event}"
Synonyms / variants: {synonyms}

Episode description:
{episode_description}

Frame-level captions in this episode (chronological):
{frame_captions}

Decide whether the target event ACTUALLY occurs in this episode (be strict: the captions
must concretely show it, not merely be loosely related).

Output STRICT JSON:
{{
  "occurs": true | false,
  "occurrences_in_episode": <integer, how many DISTINCT times the event happens within this episode; 0 if not occurs; usually 1>,
  "evidence": "<one short sentence quoting the supporting caption, or 'none'>"
}}
Output ONLY the JSON.
"""

# 最终计数审核: 给出每个被判 yes 的 episode, 让 LLM 给最终答案 (处理边界/去重)
FINAL_COUNT_PROMPT = """\
You are answering a counting question about an egocentric long video.

Question: {question}

We retrieved candidate episodes and verified each one for the target event "{target_event}".
Verified positive episodes (each with its time and occurrence count):
{verified_block}

Total positive episodes: {n_episodes}
Sum of within-episode occurrences: {sum_occ}

Give the final numeric answer to the question. Use episode-level counting unless the
question clearly asks for sub-episode occurrences. Be concise.

Output STRICT JSON:
{{"answer": "<the final answer, typically a single integer>", "reasoning": "<one sentence>"}}
Output ONLY the JSON.
"""

# VLM (Qwen3-VL) 对单个 episode window 抽帧后判 yes/no
VLM_VERIFY_PROMPT = """\
You are shown {n_frames} frames sampled from one short segment of an egocentric (first-person) video.

Question context: does this segment show the following event/object?
Target: "{target_event}"
(variants: {synonyms})

Answer STRICT JSON:
{{"occurs": true | false, "what_you_see": "<one short sentence>"}}
Only output the JSON. Judge ONLY from the frames; if unclear, answer false.
"""


# =============================================================================
# 时间解析 + 抽帧
# =============================================================================

def _fc_get(fc, key, default=''):
    """frame_caption 可能是 dict 或 FrameCaption 对象, 统一取字段."""
    if isinstance(fc, dict):
        return fc.get(key, default)
    return getattr(fc, key, default)


def _parse_time_span_to_inday(time_span: str) -> Optional[Tuple[int, float, float]]:
    """解析 episode time_span -> (day, start_inday_sec, end_inday_sec).

    支持两种格式:
      '1-11:09:42-11:09:59'           (day-HH:MM:SS-HH:MM:SS)
      'DAY1-11:09:42-DAY1-11:09:47'   (frame_time_span 风格)
    """
    if not time_span:
        return None
    # 提取所有 HH:MM:SS
    hms = re.findall(r'(\d{1,2}):(\d{2}):(\d{2})', time_span)
    daym = re.search(r'(?:DAY|day)?\s*(\d+)\b', time_span)
    if not hms or not daym:
        return None
    day = int(daym.group(1))
    def to_sec(t):
        return int(t[0]) * 3600 + int(t[1]) * 60 + int(t[2])
    start = to_sec(hms[0])
    end = to_sec(hms[-1]) if len(hms) > 1 else start + 5
    return day, float(start), float(end)


def _extract_episode_frames_b64(ep: dict, video_root: str, user_id: str,
                                n_frames: int = 4) -> List[str]:
    """对一个 episode 抽 n_frames 帧 (base64). 复用 visual_indexing 的定位/抽帧."""
    from hypervideo.visual_indexing import (
        _find_clip_for_episode, _extract_frames_b64_at_timestamps,
    )
    ts = ep.get('time_span', '')
    parsed = _parse_time_span_to_inday(ts)
    if not parsed:
        return []
    day, start_inday, end_inday = parsed
    clip_info = _find_clip_for_episode(video_root, user_id, day, int(start_inday))
    if not clip_info:
        return []
    clip_path, clip_start = clip_info
    duration = max(1.0, end_inday - start_inday)
    # episode 内均匀采样 n_frames 个绝对 in-day 秒, 转成相对 clip 的秒
    rel_ts = []
    for i in range(n_frames):
        abs_sec = start_inday + (i + 0.5) * duration / n_frames
        rel = abs_sec - clip_start
        if 0 <= rel <= 30:
            rel_ts.append(rel)
    if not rel_ts:
        rel_ts = [max(0.0, start_inday - clip_start)]
    return _extract_frames_b64_at_timestamps(clip_path, rel_ts)


def _vlm_verify(frames_b64: List[str], target_event: str, synonyms: List[str],
                vlm_base_url: str, vlm_model: str) -> Optional[dict]:
    """调 Qwen3-VL 判断这组帧是否含目标事件."""
    if not frames_b64:
        return None
    from openai import OpenAI
    client = OpenAI(base_url=vlm_base_url, api_key="EMPTY")
    content = [{"type": "text", "text": VLM_VERIFY_PROMPT.format(
        n_frames=len(frames_b64), target_event=target_event,
        synonyms=", ".join(synonyms) or "none")}]
    for b in frames_b64:
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
    try:
        resp = client.chat.completions.create(
            model=vlm_model,
            messages=[{"role": "user", "content": content}],
            temperature=0.0, timeout=60, max_tokens=200,
        )
        txt = (resp.choices[0].message.content or "").strip()
        return _parse_llm_json(txt)
    except Exception as e:
        logger.warning(f"  VLM verify failed: {e}")
        return None


# =============================================================================
# 核心: episode 级 counting
# =============================================================================

async def episodic_count(
    question: str,
    target_day: Optional[int],
    cross_day: bool,
    indexed: IndexedHypergraph,
    llm_cfg,
    top_n_episodes: int,
    verify_mode: str,          # 'text' | 'vlm'
    video_root: str,
    user_id: str,
    vlm_base_url: str,
    vlm_model: str,
    n_frames: int = 4,
) -> dict:
    """返回 {answer, reasoning, target_event, candidates, verified, debug}."""
    debug: List[str] = []

    # 1. LLM 抽取 target event + 同义词 + 检索 query
    extract_resp = await llm_cfg.cheap_model_func_raw(
        llm_cfg.cheap_model_name,
        EVENT_EXTRACT_PROMPT.format(question=question),
        system_prompt=None, history_messages=[],
    )
    spec = _parse_llm_json(extract_resp or "") or {}
    target_event = spec.get('target_event', '').strip()
    synonyms = spec.get('synonyms', []) or []
    retrieval_query = spec.get('retrieval_query', '').strip() or target_event or question
    if not target_event:
        return {'answer': '', 'reasoning': 'extract failed', 'target_event': '',
                'candidates': [], 'verified': [], 'debug': ['event extract failed']}
    debug.append(f"target='{target_event}' syn={synonyms} unit={spec.get('count_unit')}")

    # 2. episode 级检索 (目标日子集内)
    await indexed.hyper_vg.ensure_retrieval_index()
    dual = indexed.hyper_vg.dual_index
    if cross_day or target_day is None:
        cand_ep_ids = set(indexed.episodes_raw.keys())
    else:
        cand_ep_ids = {eid for eid, e in indexed.episodes_raw.items()
                       if indexed.ep_id_to_day.get(eid) == target_day}
    if not cand_ep_ids:
        cand_ep_ids = set(indexed.episodes_raw.keys())
        debug.append(f"fallback all eps (none on day {target_day})")
    ep_hits = await dual.search_within(retrieval_query, cand_ep_ids, 'episode',
                                       top_n=top_n_episodes)
    debug.append(f"cand_eps={len(cand_ep_ids)} ep_hits={len(ep_hits)}")

    # 3. 逐 episode 验证
    verified = []
    for eid, score in ep_hits:
        ep = indexed.episodes_raw.get(eid)
        if not ep:
            continue
        ep_desc = (ep.get('episode_description') or ep.get('summary') or '')[:1200]
        fcs = ep.get('frame_captions', []) or []
        fc_text = "\n".join(
            f"  [{_fc_get(fc,'frame_time_span')}] {_fc_get(fc,'caption')[:300]}"
            for fc in fcs[:12]
        ) or "(no frame captions)"

        if verify_mode == 'vlm':
            frames = _extract_episode_frames_b64(ep, video_root, user_id, n_frames)
            vres = _vlm_verify(frames, target_event, synonyms, vlm_base_url, vlm_model)
            occurs = bool(vres and vres.get('occurs'))
            occ_n = 1 if occurs else 0
            evidence = (vres or {}).get('what_you_see', '')
            extra = {'n_frames': len(frames)}
        else:  # text
            vprompt = EPISODE_TEXT_VERIFY_PROMPT.format(
                target_event=target_event,
                synonyms=", ".join(synonyms) or "none",
                episode_description=ep_desc,
                frame_captions=fc_text,
            )
            vresp = await llm_cfg.cheap_model_func_raw(
                llm_cfg.cheap_model_name, vprompt,
                system_prompt=None, history_messages=[],
            )
            vres = _parse_llm_json(vresp or "") or {}
            occurs = bool(vres.get('occurs'))
            occ_n = int(vres.get('occurrences_in_episode', 0) or 0) if occurs else 0
            evidence = vres.get('evidence', '')
            extra = {}

        if occurs:
            verified.append({
                'episode_id': eid, 'time_span': ep.get('time_span', ''),
                'start_seconds': ep.get('start_seconds', 0.0),
                'score': round(float(score), 4),
                'occurrences_in_episode': max(1, occ_n),
                'evidence': evidence, **extra,
            })

    n_eps = len(verified)
    sum_occ = sum(v['occurrences_in_episode'] for v in verified)
    debug.append(f"verified_eps={n_eps} sum_occ={sum_occ}")

    # 4. 最终计数审核 (LLM 看 verified episode 决定最终数字)
    verified_block = "\n".join(
        f"  - [{v['time_span']}] occ={v['occurrences_in_episode']} evidence: {v['evidence'][:120]}"
        for v in verified
    ) or "(none verified)"
    final_resp = await llm_cfg.best_model_func_raw(
        llm_cfg.best_model_name,
        FINAL_COUNT_PROMPT.format(
            question=question, target_event=target_event,
            verified_block=verified_block, n_episodes=n_eps, sum_occ=sum_occ,
        ),
        system_prompt=None, history_messages=[],
    )
    final = _parse_llm_json(final_resp or "") or {}
    answer = str(final.get('answer', n_eps)).strip()
    reasoning = final.get('reasoning', '')

    return {
        'answer': answer, 'reasoning': reasoning, 'target_event': target_event,
        'synonyms': synonyms, 'n_episodes': n_eps, 'sum_occ': sum_occ,
        'verified': verified, 'debug': debug,
    }


# =============================================================================
# 评测 (counting GT 是数字 / 数字序列)
# =============================================================================

def _extract_numbers(s: str) -> List[int]:
    return [int(x) for x in re.findall(r'-?\d+', str(s))]


def _count_correct(pred: str, gt: str) -> bool:
    """counting 判对: pred 抽出的数字集合 == gt 数字集合 (顺序无关, 处理 '4, 2')."""
    pn = _extract_numbers(pred)
    gn = _extract_numbers(gt)
    if not gn:
        return False
    if len(gn) == 1:
        return len(pn) >= 1 and gn[0] in pn
    return sorted(pn) == sorted(gn)


# =============================================================================
# main
# =============================================================================

def _load_counting_questions(test_json: str, days: List[int],
                             qtype: str = "Counting") -> List[dict]:
    with open(test_json) as f:
        qs = json.load(f)

    def days_of(q):
        ds = set()
        for ci in q.get('clue_intervals', []):
            v = (ci.get('video_id') or '').lower()
            m = re.match(r'day\s*(\d+)', v)
            if m:
                ds.add(int(m.group(1)))
        return ds

    out = []
    dayset = set(days) if days else None
    for q in qs:
        if qtype and q.get('question_type') != qtype:
            continue
        qd = days_of(q)
        if dayset is not None:
            if not qd or not qd <= dayset:
                continue
        out.append(q)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_json", default="${DATA_ROOT}/MM-Lifelong/week/test.json")
    p.add_argument("--working_dir",
                   default="${GROVE_WORK}/all_results/mmlifelong_week_full_bg/shared_hyper")
    p.add_argument("--days", default="1,2,3")
    p.add_argument("--question_type", default="Counting")
    p.add_argument("--max_questions", type=int, default=0)
    p.add_argument("--top_n_episodes", type=int, default=12)
    p.add_argument("--verify_mode", default="text", choices=["text", "vlm"])
    p.add_argument("--n_frames", type=int, default=4)
    p.add_argument("--answer_model", default="gpt-5-mini")
    p.add_argument("--propagation_mode", default="residual")
    p.add_argument("--propagation_lambda", type=float, default=0.5)
    p.add_argument("--video_root", default="${DATA_ROOT}/EgoLife/egolife")
    p.add_argument("--user_id", default="A1_JAKE")
    p.add_argument("--vlm_base_url", default="http://10.0.0.3:8000/v1")
    p.add_argument("--vlm_model", default="Qwen3-VL-8B-Instruct")
    p.add_argument("--out_path", default="${DATA_ROOT}/claude_logs/count_episodic.json")
    args = p.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY 未设置 (检查 .env)")

    days = [int(d) for d in args.days.split(',') if d.strip()]
    questions = _load_counting_questions(args.test_json, days, args.question_type)
    if args.max_questions > 0:
        questions = questions[:args.max_questions]
    logger.info(f"{len(questions)} '{args.question_type}' questions on days={days}")

    llm_cfg = _build_llm_config(answer_model=args.answer_model)
    hyper_cfg = HyperVideoConfig(
        dataset_mode='egolife', caption_granularity='per_window',
        boundary_strategy='stream',
        embedding_propagation_mode=args.propagation_mode,
        embedding_propagation_lambda=args.propagation_lambda,
    )
    hyper_vg = HyperVideoGraph(working_dir=args.working_dir, llm=llm_cfg,
                              hyper_config=hyper_cfg)
    hyper_vg.hypergraph_builder.load(args.working_dir)
    indexed = IndexedHypergraph(hyper_vg)

    loop = always_get_an_event_loop()
    results = []
    t0 = time.time()
    for i, q in enumerate(questions):
        question = q['question']
        gt = q.get('answer', '')
        target_day = _extract_target_day(question, q.get('clue_intervals'))
        cross_day = _is_cross_day_question(question, q.get('question_type', ''))
        logger.info(f"\n[{i+1}/{len(questions)}] idx={q.get('index')} day={target_day} "
                    f"cross={cross_day}: {question[:90]} | GT={gt}")
        try:
            res = loop.run_until_complete(episodic_count(
                question, target_day, cross_day, indexed, llm_cfg,
                top_n_episodes=args.top_n_episodes, verify_mode=args.verify_mode,
                video_root=args.video_root, user_id=args.user_id,
                vlm_base_url=args.vlm_base_url, vlm_model=args.vlm_model,
                n_frames=args.n_frames,
            ))
        except Exception as e:
            logger.error(f"  failed: {e}", exc_info=True)
            res = {'answer': '', 'reasoning': f'error: {e}', 'verified': [], 'debug': []}

        correct = _count_correct(res.get('answer', ''), gt)
        logger.info(f"  -> pred={res.get('answer')} GT={gt} correct={correct} "
                    f"(verified_eps={res.get('n_episodes')}) target='{res.get('target_event')}'")
        results.append({
            'index': q.get('index'), 'question': question, 'gt': gt,
            'question_type': q.get('question_type'),
            'target_day': target_day, 'cross_day': cross_day,
            'pred': res.get('answer'), 'correct': correct,
            'reasoning': res.get('reasoning'), 'target_event': res.get('target_event'),
            'n_episodes': res.get('n_episodes'), 'sum_occ': res.get('sum_occ'),
            'verified': res.get('verified'), 'debug': res.get('debug'),
        })

    n = len(results)
    c = sum(1 for r in results if r['correct'])
    summary = {
        'method': f'episodic_count_{args.verify_mode}',
        'answer_model': args.answer_model, 'days': days,
        'question_type': args.question_type,
        'top_n_episodes': args.top_n_episodes,
        'total': n, 'correct': c, 'accuracy': c / n if n else 0.0,
        'elapsed_sec': round(time.time() - t0, 1),
    }
    out = {'summary': summary, 'results': results}
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    logger.info("\n" + "=" * 70)
    logger.info(f"METHOD: episodic_count ({args.verify_mode})  model={args.answer_model}")
    logger.info(f"  Counting acc: {c}/{n} = {c/n*100:.2f}%" if n else "  no questions")
    logger.info(f"  elapsed: {summary['elapsed_sec']}s -> {args.out_path}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
