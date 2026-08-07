"""ESTP-cq (Conversational Context) 推理 (2026-07-21, 流式触发版).

【口径修正】cq 与 sq 一样考【时机】(validScoreF1)。看 EWO 输出实证:
  - user@1.0 提问 -> assistant@4.0 才触发(不是提问时刻, 是事件发生时);
  - 一个 user 问常触发【多个】assistant answer(事件每次发生都触发, EWO 平均 assist 5.9 轮);
  - 评分逐 QA: GT=1行, pred=N列(该问触发的所有 answer), validScoreF1 考触发准度+内容。

因此协议 = v10 的 proactive 流式判定, 但问题由 user 在某 time 给定:
  对每个 user turn(在 time t_ask 提问):
    从 t_ask 起沿视频流逐窗(BLK5=5s窗)判定, 图截断到窗尾(只用过去信息):
      "当前窗是否是回答此问题的时机?" -> 触发(带秒级锚点) 或 等待;
    触发过的答案进【本题历史】(防重复); 多轮之间前轮 Q&A 也进【对话历史】(指代解析)。

满足用户约束: (1)通用图(estp_cq_hyper 非 q-aware); (2)多轮上下文(前轮 Q&A 喂历史)。

用法:
  cd ${GROVE_ROOT}
  env -u OPENAI_BASE_URL OPENAI_API_KEY=$KEY3 \
    ESTP_HYPER_ROOT=${GROVE_WORK}/all_results/estp_cq_hyper \
    python -m hypervideo.estp_cq_inference --answer_model gpt-5-mini \
    --shard 0/8 --output ${DATA_ROOT}/claude_logs/estp_cq_sh0.json
"""
from __future__ import annotations
import argparse, asyncio, json, os
from typing import List, Dict, Optional

from hypervideo.estp_streaming_inference import (
    HYPER_ROOT as _DEFAULT_ROOT, _load_clip_assets, _item_clip_range,
    StreamingHyperGraphView, _timespan_end_sec, _llm, _parse_json, _model_ts_to_sec,
)
import hypervideo.estp_streaming_inference as E

CQ_DATA = os.environ.get(
    "ESTP_CQ_DATA", "${DATA_ROOT}/ESTP-IT/ESTP-Bench/estp_dataset/estp_bench_cq.json")
EVAL_MODEL_KEY = os.environ.get("ESTP_CQ_EVAL_KEY", "EWO_hyper")
BLK = int(os.environ.get("ESTP_CQ_BLK", "5"))     # 每 5 条 1s caption 打包成一窗(=5s)
GAP = float(os.environ.get("ESTP_CQ_GAP", "8"))   # 同一问两次触发的最小间隔(s)


def _dialog_history(prev_turns: List[dict]) -> str:
    if not prev_turns:
        return "(this is the first question in the conversation)"
    lines = []
    for t in prev_turns:
        lines.append(f"[{t['time']:.0f}s] User asked: {t['question']}")
        for a in t["answers"]:
            lines.append(f"[{a['t']:.0f}s] You answered: {a['answer']}")
    return "\n".join(lines)


CQ_PROMPT = """You are a first-person streaming AI assistant living in the camera-wearer's smart glasses. Earlier, at {t_ask}s, the wearer asked you a STANDING question. You keep watching the live video; the stream has now reached the window below. Decide whether THIS window is the right moment to answer that question (the asked event / object / state is happening or visible NOW), or to keep WAITING. You may use ONLY information at or before the window end.

STANDING QUESTION (asked at {t_ask}s):
{question}

------------------------------------------------------------
CURRENT WINDOW (first-person dense caption, ends at {t_win}s)
------------------------------------------------------------
{window}

------------------------------------------------------------
RETRIEVED MEMORY (hypergraph, past-only up to now; states / positions / events)
------------------------------------------------------------
{memory}

------------------------------------------------------------
CONVERSATION SO FAR (earlier Q&A — resolve pronouns / references from here)
------------------------------------------------------------
{history}

------------------------------------------------------------
YOU ALREADY ANSWERED THIS QUESTION AT (do NOT repeat the same moment)
------------------------------------------------------------
{already}

Rules:
- Many cq questions are "remind me WHEN ..." / "when does X happen" — answer AT the second the event actually occurs in the stream, not when it was asked.
- If the current window clearly shows the asked event/object/state -> ANSWER, and give the exact second (from a caption timestamp in the window) as "timestamp".
- If the event may recur, you may answer again at each NEW occurrence (but never re-report a moment already listed above).
- If the asked evidence is NOT in this window yet -> WAIT.
Reply STRICT JSON, one of:
  {{"decision":"answer","answer":"<concise second-person sentence>","timestamp":"<HH:MM:SS within the window>"}}
  {{"decision":"wait"}}"""


REFLECT_PROMPT = """You are a first-person AI assistant continuously accompanying the camera-wearer through a long procedural task (cooking, assembling, etc.). At {t_ask}s the wearer asked a REFLECTIVE question (about dependencies / summary / goals / metrics / evaluation of their work). Such questions are answered NOT once, but by CONTINUOUSLY commenting on each meaningful sub-step as it happens through the rest of the task. You are now at the window below; decide whether THIS window contains a meaningful sub-step to comment on (relative to the question), or nothing new.

REFLECTIVE QUESTION (asked at {t_ask}s):
{question}

------------------------------------------------------------
CURRENT WINDOW (first-person dense caption, ends at {t_win}s)
------------------------------------------------------------
{window}

------------------------------------------------------------
RETRIEVED MEMORY (hypergraph, past-only; the task steps done so far)
------------------------------------------------------------
{memory}

------------------------------------------------------------
CONVERSATION SO FAR
------------------------------------------------------------
{history}

------------------------------------------------------------
YOU ALREADY COMMENTED AT (do NOT repeat the same point)
------------------------------------------------------------
{already}

Rules:
- If this window shows a NEW meaningful sub-step relevant to the question (a step completed, a dependency, something to evaluate/summarize) -> ANSWER with one sentence tying that step to the question, and give the exact second as "timestamp".
- Keep answers grounded in the perception/memory; each answer covers a DIFFERENT step (never repeat a point above).
- If nothing meaningful/new in this window -> WAIT.
Reply STRICT JSON, one of:
  {{"decision":"answer","answer":"<one concise second-person sentence>","timestamp":"<HH:MM:SS within the window>"}}
  {{"decision":"wait"}}"""


def _windows(view_caps: List[dict], t_from: float) -> List[dict]:
    """把 t_from 之后的 1s caption 打包成 BLK 秒一窗。"""
    caps = sorted([c for c in view_caps if _timespan_end_sec(c.get("time_span", "")) >= t_from - 1e-6],
                  key=lambda c: _timespan_end_sec(c.get("time_span", "")))
    wins = []
    for bi in range(0, len(caps), BLK):
        grp = caps[bi:bi + BLK]
        if not grp:
            continue
        lines = "\n".join(f"[{g.get('time_span','')}] {str(g.get('caption',''))}" for g in grp)
        t_win = _timespan_end_sec(grp[-1].get("time_span", ""))
        wins.append({"t_win": t_win, "text": lines})
    return wins


async def _answer_question(hg, fc, cb, question: str, t_ask: float, ce: float,
                           prev_turns: List[dict], reflect: bool = False) -> List[dict]:
    """一个 user 问 -> 流式判定, 返回该问触发的所有 answer(带秒级锚点)。
    reflect=True(Task Relative Context 反思题): 一个问持续输出密集多回合(GT 平均18回合),
    用更小 GAP + 反思 prompt, 每个新完成的子步骤都可关联回答。"""
    all_caps = sorted(fc, key=lambda c: _timespan_end_sec(c.get("time_span", "")))
    wins = _windows(all_caps, t_ask)
    answers: List[dict] = []
    hist = _dialog_history(prev_turns)
    gap = 4.0 if reflect else GAP  # 反思题密集触发
    for w in wins:
        t_win = w["t_win"]
        if answers and t_win - answers[-1]["t"] < gap:
            continue
        view = StreamingHyperGraphView(hg, fc, cb, t_win)
        try:
            mem = (view.tool_search_facts(question, top_n=5) + "\n"
                   + view.tool_search_entities(question, top_n=3))
        except Exception:
            mem = "(retrieval unavailable)"
        already = "\n".join(f"[{a['t']:.0f}s] {a['answer'][:60]}" for a in answers) or "(none yet)"
        tmpl = REFLECT_PROMPT if reflect else CQ_PROMPT
        prompt = tmpl.format(
            t_ask=f"{t_ask:.0f}", question=question, t_win=f"{t_win:.0f}",
            window=w["text"][:1400], memory=mem[:1200], history=hist, already=already)
        resp = await _llm(prompt, [])
        obj = _parse_json(resp)
        if not obj or obj.get("decision") != "answer":
            continue
        ans = (obj.get("answer") or "").strip()
        if not ans:
            continue
        t_anchor = _model_ts_to_sec(obj.get("timestamp", ""), t_win)
        if t_anchor > t_win + 1e-6 or t_anchor < t_ask - 1e-6:
            t_anchor = t_win
        answers.append({"t": t_anchor, "answer": ans})
    return answers


async def infer_one_cq_clip(uid: str, seg: str, item: dict) -> Optional[dict]:
    rng = _item_clip_range(item)
    if rng is None:
        return None
    cs, ce = rng
    assets = _load_clip_assets(uid, cs, ce)
    if assets is None:
        return None
    hg, fc, cb = assets[0], assets[1], assets[2]

    conv = item.get("conversation", [])
    # role 大小写兼容: Object Relative Context 用小写 user/assistant,
    # Task Relative Context 用大写 User/Assistant, 都要处理。
    user_turns = [c for c in conv if str(c.get("role", "")).lower() == "user"]
    user_turns.sort(key=lambda c: c.get("time", 0.0))

    # Task Relative Context = 反思题(dependencies/summary/metrics/goals),
    # 一个问触发密集多回合(GT 平均 18 回合); 放宽 GAP 让它多触发。
    ttype = str(item.get("Task Type", "")).strip()
    is_reflect = (ttype == "Task Relative Context")

    prev_turns: List[dict] = []
    pred_msgs: List[dict] = []
    for uc in user_turns:
        q = uc.get("content", "")
        t_ask = float(uc.get("time", cs))
        answers = await _answer_question(hg, fc, cb, q, t_ask, ce, prev_turns,
                                         reflect=is_reflect)
        pred_msgs.append({"role": "user", "content": q, "time": t_ask})
        for a in answers:
            pred_msgs.append({"role": "assistant", "content": a["answer"],
                              "start_time": a["t"], "end_time": a["t"] + 1.0, "time": a["t"]})
        prev_turns.append({"question": q, "time": t_ask, "answers": answers})

    out = dict(item)
    out[EVAL_MODEL_KEY] = pred_msgs
    return out


async def _run(clips: List[tuple], out_path: str):
    out: List[dict] = []
    if os.path.exists(out_path):
        try:
            out = json.load(open(out_path))
        except Exception:
            out = []
    done = {(r.get("_uid"), r.get("_seg"), r.get("_qi")) for r in out}
    sem = asyncio.Semaphore(int(os.environ.get("ESTP_CQ_CONC", "6")))

    async def _one(uid, seg, qi, item):
        if (uid, seg, qi) in done:
            return None
        async with sem:
            r = await infer_one_cq_clip(uid, seg, item)
        if r is not None:
            r["_uid"] = uid; r["_seg"] = seg; r["_qi"] = qi
        return r

    tasks = [_one(uid, seg, qi, item) for (uid, seg, qi, item) in clips]
    for i, coro in enumerate(asyncio.as_completed(tasks)):
        r = await coro
        if r is not None:
            out.append(r)
        if (i + 1) % 10 == 0:
            json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=2)
            print(f"[{i+1}/{len(clips)}] 已存 {len(out)} 条", flush=True)
    json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=2)
    print(f"=== cq 推理完成: {len(out)} 条 -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer_model", default="gpt-5-mini")
    ap.add_argument("--shard", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    E._ovo.gpt5_2_llm_config2.best_model_name = args.answer_model
    E._ovo.gpt5_2_llm_config1.best_model_name = args.answer_model
    root = os.environ.get("ESTP_HYPER_ROOT", _DEFAULT_ROOT)
    E.HYPER_ROOT = root

    data = json.load(open(CQ_DATA))
    clips = []
    for uid, segd in data.items():
        for seg, items in segd.items():
            for qi, item in enumerate(items):
                rng = _item_clip_range(item)
                if rng is None:
                    continue
                cs, ce = int(round(rng[0])), int(round(rng[1]))
                if os.path.isfile(os.path.join(root, f"{uid}_{cs}_{ce}_qwen_vllm", "hypergraph.json")):
                    clips.append((uid, seg, qi, item))
    if args.shard:
        i, k = (int(x) for x in args.shard.split("/"))
        clips = [c for j, c in enumerate(clips) if j % k == i]
    if args.limit > 0:
        clips = clips[: args.limit]
    print(f"待推理 cq clip(已建图): {len(clips)}")
    asyncio.run(_run(clips, args.output))


if __name__ == "__main__":
    main()
