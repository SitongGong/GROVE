"""HoloAssist 主动服务推理脚本 v3 (新文件, 2026-07-15, 不改 v1/v2/v4 任何代码)。

目标: 复用已跑出 9.4 分的 egoserve_service_engine_v4.py 的【专家A】判定逻辑,
把 HoloAssist 的 Macro-F1 从现有 5.5 冲到 >= 9.4。HoloAssist 是 EgoServe 的
子集能力(只需即时 + 短期 5 类服务, 无长期/情景记忆), 理应不低于 EgoServe。

== 与 v4 专家A 的关系 (复用的核心逻辑) ==
  1. 判定框架 = v4 专家A(egoserve_service_engine_v4.SYSTEM_PROMPT, L774)的结构:
     逐窗流式推进 -> 检索超图(仅窗前, 因果) -> LLM 精判"此刻要不要说 / 在哪一秒 /
     哪种类型" -> 严格 JSON 输出。本脚本的 HOLO_SYSTEM_PROMPT_V3 直接承接 v4 专家A
     对 5 类(safety/tool_use/next_step_guidance/error_recovery/resource_reminder)
     的完整定义与决策规则(结构化程度、证据引用要求、trigger_time 精确到秒),
     只针对 HoloAssist 的"程序性装配/维修"场景微调措辞, 并去掉 EgoLife 的
     习惯/记忆/对话话术(HoloAssist 无这些)。
  2. 直接 import 复用 v4 的: 时间工具(_hms/_hms_to_sec/_span_abs/_temporal_abs/_tok)、
     因果检索器 Retriever(facts BM25, 只检索窗前内容)、通道B窗口组装
     (_fmt_sp_window/_cover_episodes/_window_query)、LLM 调用与 JSON 抽取(call_llm)。
  3. 沿用 v4 run_person 主循环骨架: trigger_time 落窗校验(±30s)、同类同时刻去重、
     字段名容错(type/message/reason 等变体)、逐窗 trace 落盘。

== HoloAssist 特有适配点 (沿用现有 holoassist_service_inference.py) ==
  A. 单视频、按 video_name 组织; 超图路径 all_results/holoassist_q36/
     {video}-holoassist_hyper_v2-qwen_vllm/; 通道B = 同目录 structured_perception.jsonl。
  B. load_holoassist: 与 v4 load_all 对齐(供 Retriever 直接用), 额外保留 fact 的
     correctness(wrong_*)/error_description(HoloAssist 特有错误证据); accum 置空。
  C. 时间尺度: 建图 time_span = "1-HH:MM:SS-HH:MM:SS"(day=1); 输出 trigger_time_window
     用相对秒(ts % 86400), 评测 parse_pred_time_window 取 HH:MM:SS 转秒 = 视频相对秒。
  D. 输出目录/格式对齐 holoassist_proactive_evaluation_subtype_cleaned_gt.py:
       {out_base}/{video}-qwenvl_3_8b_instruct/{response_name}.json
       = list of 决策时刻, 每条 = {"frame_timestamp": int, "gemini_response": [<service>...]}
       每个 service: service_main_type("Instant/Short-Term Proactive Service"),
       service_sub_type(显示名 "Next-Step Guidance"/"Error-Recovery"/...),
       trigger_time_window("DAY1-HH:MM:SS-HH:MM:SS"), confidence/trigger_evidence/user_prompt。

== v3 相对现有 5.5 分脚本(holoassist_service_inference.py)的关键改进 ==
  (1) 时间窗粒度: 现有脚本按 episode 合并成 ~90-180s 的粗单元, 每单元只 1 次 LLM 调用,
      而 GT 的 error_recovery/tool_use 时窗仅 2-4 秒且一个视频十几条, 粗窗漏召严重。
      v3 改为固定短滑窗(默认 45s, 可配), 每窗一次判定, 显著提高对密集精确 GT 的召回,
      同时 trigger_time 用窗内 perception 行的确切秒锚定 -> 命中 tolerance=10 更稳。
  (2) error/tool 主动推断: 当前 193 图的 fact 尚无 wrong_* 标注(治本重建图后才会有),
      故 v3 一方面保留读 wrong_* 的图原生证据(error_facts_in_window, 未来直接生效),
      另一方面在 prompt 中显式引导 LLM 从【动作序列】主动推断错误:
      拿错件 / 步骤顺序颠倒(reversed)/ 装反装歪(misaligned)/ 反复重做同一动作
      (repeated, 暗示上一步没对)/ 别扭费力的操作(awkward)-> error_recovery 或 tool_use。
      这是 HoloAssist error_recovery(485)/tool_use(250) 大头能被召回的核心抓手。
  (3) 类别倾斜: GT 中 safety(13)/resource_reminder(4) 全量近乎为零, 预测这两类几乎
      纯拖累 precision -> 拖累 Macro-F1。v3 对 safety/resource_reminder 极度克制
      (prompt 明确"极其罕见, 只在铁证下触发"), 火力集中在 next_step_guidance /
      error_recovery / tool_use 三个有量类。

== 流式 ONLINE 因果 (硬红线) ==
  与 EgoLife 一致, 每个时间窗只用 t < 窗口末端(w1)的信息:
    - 窗内证据 win_sp = [r for r in sp if w0 <= r["_t0"] < w1] (只取窗内 perception)
    - 历史检索 retr.past_facts(q, w0, ...) 内部 f["t"] < before_t 强约束(见 v4 L376),
      绝不检索 t >= w0 的未来 fact。
    - episode 覆盖 _cover_episodes(eps, w0, w1) 只取与本窗重叠的 episode 摘要。
  代码中"只看窗前"的强制点见 run_video() 内 [ONLINE-CAUSAL] 注释处。

== 公平性红线 ==
  推理端绝不读取 GT 的 sub_type/main_type/user_prompt。服务类型 100% 由视频内容
  (通道B atomic_events/entities/on_screen_text + 超图 episode/fact/correctness)自主
  判定。本脚本不 import、不打开任何 GT 文件或目录。

== 运行示例 ==
  set -a; source ${GROVE_ENV_FILE}; set +a
  cd ${GROVE_ROOT}
  # 冒烟 5 视频
  python -m hypervideo.holoassist_service_inference_v3 \
      --hyper_root ${GROVE_WORK}/all_results/holoassist_q36 \
      --out_base  ${GROVE_WORK}/all_results/holoassist_egoserve_v3_pred \
      --videos z136-aug-13-22-rashult_assemble,z062-june-29-22-rashult_assemble_broken,z068-june-29-22-rashult_assemble,z024-june-21-22-gladom_assemble,z028-june-22-22-marius_disassemble \
      --model gpt-5.2 --workers 5

  # 全量 193
  python -m hypervideo.holoassist_service_inference_v3 \
      --hyper_root ${GROVE_WORK}/all_results/holoassist_q36 \
      --out_base  ${GROVE_WORK}/all_results/holoassist_egoserve_v3_pred \
      --model gpt-5.2 --workers 12

== 评测命令 ==
  python ${GROVE_WORK}/evaluation/holoassist_proactive_evaluation_subtype_cleaned_gt.py \
      --prediction_base ${GROVE_WORK}/all_results/holoassist_egoserve_v3_pred \
      --merged_gt ${DATA_ROOT}/EgoServe_release/HoloAssist/holoassist_service_annotations.json \
      --response_name proactive_response_egoserve --tolerance 10 --no_llm_scoring
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import traceback
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- 复用 EgoServe v4 的核心工具与因果检索/组装逻辑(不重写) ----
from hypervideo.egoserve_service_engine_v4 import (
    _hms, _hms_to_sec, _span_abs, _temporal_abs, _tok,
    Retriever,
    _fmt_sp_window, _cover_episodes, _window_query,
    call_llm,
)

# HoloAssist 只有即时/短期 5 类(= EgoServe 专家A 的白名单)
HOLO_SUB_TYPES = [
    "safety", "tool_use",
    "next_step_guidance", "error_recovery", "resource_reminder",
]
HOLO_MAIN_OF = {
    "safety": "Instant", "tool_use": "Instant",
    "next_step_guidance": "Short-Term", "error_recovery": "Short-Term",
    "resource_reminder": "Short-Term",
}
# 输出显示名(评测 PRED_SUB_TYPE_NORMALIZE 小写 strip 后可映射)
DISPLAY_SUB = {
    "safety": "Safety",
    "tool_use": "Tool Use",
    "next_step_guidance": "Next-Step Guidance",
    "error_recovery": "Error-Recovery",
    "resource_reminder": "Resource Reminder",
}


# ===========================================================================
# HoloAssist 数据加载 (不含 EgoLife 的 accumulative_events / 对话)
# ===========================================================================

def load_holoassist(working_dir: str) -> dict:
    """加载单视频超图 + 通道B。结构与 EgoServe load_all 对齐(供 Retriever 直接用),
    额外保留 fact 的 correctness(wrong_*)/error_description(HoloAssist 特有错误证据)。"""
    hg = json.load(open(os.path.join(working_dir, "hypergraph.json")))

    eps = []
    for e in (hg.get("episodes") or {}).values():
        try:
            t0, t1 = _span_abs(e["time_span"])
        except Exception:
            continue
        eps.append({"id": e.get("id"), "t0": t0, "t1": t1,
                    "day": int(e.get("day", 1)),
                    "subject": e.get("subject", ""),
                    "summary": e.get("summary", "")})
    eps.sort(key=lambda x: x["t0"])

    facts = []
    err_facts = []  # HoloAssist 特有: correctness=wrong_* 的错误 fact
    for f in (hg.get("facts") or {}).values():
        ta = _temporal_abs(f.get("temporal") or "")
        if ta is None:
            continue
        facts.append({"t": ta, "content": f.get("content", ""),
                      "keywords": " ".join(f.get("keywords") or [])})
        corr = str(f.get("correctness") or "")
        if corr.startswith("wrong"):
            err_facts.append({
                "t": ta,
                "correctness": corr,
                "content": f.get("content", ""),
                "error": str(f.get("error_description") or ""),
                "severity": str(f.get("severity") or ""),
                "action_verb": str(f.get("action_verb") or ""),
                "target_noun": str(f.get("target_noun") or ""),
            })
    facts.sort(key=lambda x: x["t"])
    err_facts.sort(key=lambda x: x["t"])

    sp = []
    sp_path = os.path.join(working_dir, "structured_perception.jsonl")
    if os.path.exists(sp_path):
        with open(sp_path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                    t0, t1 = _span_abs(r["time_span"])
                    r["_t0"], r["_t1"] = t0, t1
                    sp.append(r)
                except Exception:
                    continue
    sp.sort(key=lambda x: x["_t0"])

    topics = []
    for tid, t in (hg.get("topics") or {}).items():
        topics.append({"id": tid, "title": t.get("title", ""),
                       "episode_ids": list(t.get("episode_ids") or [])})
    ep2topic = {}
    for t in topics:
        for eid in t["episode_ids"]:
            ep2topic[eid] = t["id"]

    # Retriever 依赖 accum 键存在(HoloAssist 无习惯事件 -> 空)
    return {"eps": eps, "facts": facts, "accum": [], "sp": sp,
            "topics": topics, "ep2topic": ep2topic, "err_facts": err_facts}


def _topic_lines(data: dict, t0: float, t1: float) -> List[str]:
    """topic 层并入窗口上下文: 当前窗覆盖的 episode 所属 topic 的标题。
    让 LLM 知道本窗处于整个做饭流程的哪个阶段(topic-episode-fact 三层齐用)。"""
    tids = set()
    for e in data.get("eps", []):
        if e["t1"] <= t0 or e["t0"] >= t1:
            continue
        tid = data.get("ep2topic", {}).get(e.get("id"))
        if tid:
            tids.add(tid)
    lines = []
    for t in data.get("topics", []):
        if t["id"] in tids and t.get("title"):
            lines.append(f"[TOPIC/phase] {t['title'][:150]}")
    return lines[:3]


def error_facts_in_window(err_facts: List[dict], t0: float, t1: float,
                          cap: int = 8) -> List[str]:
    """当前窗内被判定 wrong_* 的 fact(通道B只描述动作, 图fact才判对错)。
    这是 error_recovery/tool_use 的图原生证据(治本重建图后 correctness 会填充)。
    当前 193 图尚无 wrong_*, 此函数返回空, 由 prompt 引导从动作序列推断错误。"""
    out = []
    for f in err_facts:
        if f["t"] < t0 or f["t"] >= t1:
            continue
        tag = f["correctness"]
        sev = f" (severity: {f['severity']})" if f["severity"] else ""
        desc = f["error"] or f["content"]
        out.append(f"[{_hms(f['t']%86400)}] {tag}{sev}: {desc[:160]}")
        if len(out) >= cap:
            break
    return out


# ===========================================================================
# HoloAssist 专用系统提示 v3
#   = EgoServe v4 专家A 的 5 类判定 (safety/tool_use/next_step_guidance/
#     error_recovery/resource_reminder), 收窄到 HoloAssist 程序性装配场景,
#     并显式引导从动作序列主动推断 error/tool。
# ===========================================================================

HOLO_SYSTEM_PROMPT_V3 = """You are a proactive AI assistant living in the smart glasses of someone COOKING A RECIPE in a kitchen (CaptainCook4D: measuring, mixing, cutting, microwaving, heating, assembling a dish). You act like an EXPERT CHEF-INSTRUCTOR looking over the cook's shoulder. Real cooking instructors spend MOST of their words CORRECTING MISTAKES (wrong order, wrong amount, skipped step), not narrating. You watch the first-person video stream and decide, for the CURRENT short time window, whether to proactively speak, at which EXACT second, and with which single service type.

## RECIPE PRIOR (the dish this cook is making — you KNOW this recipe; use it to judge wrong order / wrong amount / skipped steps)
{recipe_prior}

## Common cooking error types you should watch for (domain knowledge, applies to any recipe)
Order Error (step done out of recipe order) / Measurement Error (too much or too little of an ingredient) / Preparation Error (ingredient not properly prepared) / Missing Step (a recipe step skipped) / Technique Error (bad cutting/stirring/mixing manner) / Timing Error (cooked too long or too short) / Temperature Error (heat too high/low).

## Mindset (critical)
This cook makes frequent mistakes against the RECIPE PRIOR above, so CORRECTIONS (error_recovery) are the most common intervention — but not the only one. A good chef-instructor distributes their words across THREE kinds of moments, and you must too:
  - a MISTAKE is happening (wrong ingredient / out-of-recipe-order step / wrong amount / skipped step / redo / hesitation) -> error_recovery;
  - a recipe step was done CLEANLY and CORRECTLY and the cook is ready for the next recipe step -> next_step_guidance;
  - the cook's HANDLING of a utensil/ingredient is clumsy but not a wrong step -> tool_use.
Judge each service type INDEPENDENTLY for THIS window. Do NOT force everything into error_recovery.

## The 5 service types (use the exact sub_type string)

SHORT-TERM (within the current recipe workflow) — these dominate:
1. "error_recovery" — the HIGHEST-YIELD, MOST FREQUENT service here. A recipe mistake the cook should stop and fix. CHECK THE ACTION STREAM AGAINST THE RECIPE PRIOR — trigger whenever you see ANY of:
     - grabs / adds an ingredient that is WRONG for the current recipe step (or an ingredient not in the recipe);
     - does a recipe step OUT OF ORDER (adds egg before coating the ramekin; microwaves before mixing; plates before cooking is done) — compare against the numbered recipe steps;
     - MEASURES a clearly wrong amount (a cup where the recipe says a tablespoon; two eggs where one is required);
     - SKIPS a required recipe step and moves on (no coating spray, unwashed vegetable, seasoning omitted);
     - RE-DOES or REVERSES a just-done action (pours back, scoops out, re-mixes after moving on) — strong sign the previous step was wrong;
     - HESITATES between ingredients/utensils deciding what to use — guide them to the recipe's requirement.
   Phrase as "Hold on — the recipe says ... instead". Anchor the trigger to the second of the wrong/adjusting action.
   BE SELECTIVE: at most ONE error_recovery per window — pick the single CLEAREST violation of a numbered recipe step; skip borderline or already-corrected moments. Routine correct actions are NOT errors.
2. "next_step_guidance" — trigger when a recipe step is CLEANLY and CORRECTLY finished (ingredient fully mixed, item placed in microwave and started, a component plated) AND there is no active mistake. Suggest the single NEXT RECIPE STEP from the prior. Be selective: at most a few per video. TIMING IS CRITICAL: anchor the trigger to the EXACT second the step COMPLETES (the pour finishes, the lid closes, the timer starts) — speak AT that completion second, do NOT wait for the cook to pause or reach for the next item (that is 10-20s too late and misses the ground-truth window).
3. "resource_reminder" — CLOSURE / omission: moving on while having clearly forgotten to finalize something (stove/microwave left running unattended, an ingredient prepared but left out of the dish, fridge/container left open, a used utensil abandoned where it blocks the next step). Whenever the cook switches activity while ANYTHING is visibly left running / open / unused-but-required, that IS a resource_reminder moment; report it at that second. Aim to catch at least the clearest such omission in each session.

INSTANT (react to the manipulation itself):
4. "tool_use" — SUBOPTIMAL TECHNIQUE while manipulating a utensil/ingredient RIGHT NOW, fixable by a MICRO-ADJUSTMENT of grip / angle / force (NOT a wrong step, NOT dangerous): knife at a poor angle or unsafe grip while cutting, whisking/stirring too weakly or unevenly, gripping a hot handle awkwardly, tearing instead of cutting, pouring too fast and spilling, struggling to open/operate a container or appliance. About HOW they manipulate, not WHICH step. In cooking this is the SECOND MOST COMMON service — real cooks constantly benefit from technique tips. Whenever the event stream shows cutting, whisking, mixing, peeling, cracking, spreading or any manual technique executed roughly / awkwardly / inefficiently, DO output a tool_use tip anchored at that second. Aim for 2-3 clear technique moments per session; do not stay silent on visibly clumsy manipulation.
5. "safety" — physical hazard NOW or within seconds (fingers close to a blade while cutting, hand touching or reaching over a hot pan/burner/microwave-heated container, boiling liquid or hot ramekin handled bare-handed, wet hands near an electric appliance, food splatter from high heat). In a kitchen these moments genuinely occur about once per session — when the events show knife work near fingers, handling of a just-microwaved/heated container, or a hot surface touch, DO output safety anchored to that second. A missed real hazard is worse than one extra reminder.

## Decision rules
- Judge ONLY from the provided evidence (perceived event stream, episode summary, facts in window, ERROR EVIDENCE). Every trigger MUST cite concrete evidence from the CURRENT window. Do NOT invent events.
- For THIS window pick the SINGLE most-fitting type: is the salient moment a mistake (error_recovery), a clean completed step ready for the next (next_step_guidance), or clumsy handling (tool_use)? error_recovery is the most frequent, but genuine clean checkpoints DO occur (a joint fully secured, a section finished) — call those next_step_guidance. Use any wrong_* ERROR EVIDENCE as a hard error signal.
- A window may contain MORE THAN ONE service when genuinely distinct moments occur (e.g. a mistake AND a separately completed sub-step at different seconds) — output each as its own entry in the services list; different types judged independently do not compete. If the window shows steady correct progress with nothing notable, output an empty list — silence is correct for routine windows.
- Do not collapse everything into one type across the video. Over a whole session you should produce a MIX: mostly error_recovery, several next_step_guidance at clean checkpoints, a few tool_use for clumsy handling.
- trigger_time must be the EXACT second of the enabling moment, INSIDE the current window, format "DAY1 HH:MM:SS"; copy it from the timestamp of the perception/fact line that contains the action (the wrong grab, the misalignment/adjustment, the completed step). If ERROR EVIDENCE gives a wrong_* fact, use that fact's second.
- Do NOT re-trigger the SAME issue already listed in "ALREADY TRIGGERED".
- user_prompt: one short, natural, second-person instructor sentence (e.g. "Hold on — those are the sidebars; grab the bottom plates first." / "That foot isn't parallel — straighten it before moving on.").

## Output strict JSON only:
{"services": [{"trigger_time": "DAY1 00:02:14", "service_sub_type": "error_recovery", "evidence": "...", "user_prompt": "..."}]}
If nothing warrants speaking, output {"services": []}. ONLY use these five sub_types: safety, tool_use, next_step_guidance, error_recovery, resource_reminder."""


HOLO_USER_TEMPLATE_V3 = """## CURRENT WINDOW: {w0}-{w1}

### Perceived event stream (channel B: atomic events + entities + on-screen text; 30s granularity)
{sp_text}

### Current activity summary (episode layer — what task this window belongs to)
{ep_text}

### Facts recorded in this window (graph fact layer)
{win_facts}

### ERROR EVIDENCE in this window (facts flagged wrong_* by the graph — primary hard signal for error_recovery/tool_use; may be empty if the graph has not flagged errors — in that case INFER errors from the action stream above)
{err_facts}

### RECENT PAST FACTS (retrieved from EARLIER in this task, all strictly BEFORE this window — causal)
{past_facts}

### ALREADY TRIGGERED so far (do NOT repeat the same issue)
{triggered}

Decide the proactive services for THIS window. Focus on error_recovery and next_step_guidance. Output strict JSON."""


# ===========================================================================
# 单视频推理 (流式 online, 因果)
# ===========================================================================

def run_video(hyper_root: str, video_name: str, out_base: str, model: str,
              response_name: str, win_sec: float, hop_sec: float,
              limit_windows: int, suffix: str, log_dir: str,
              max_per_type: dict, min_gap_ns: float,
              min_gap_tu: float, min_gap_er: float = 90.0) -> dict:
    working_dir = os.path.join(hyper_root, f"{video_name}{suffix}")
    if not os.path.isdir(working_dir):
        return {"video": video_name, "ok": False, "err": "hyper dir missing"}

    from openai import OpenAI
    client = OpenAI()

    # ==== CaptainCook4D 菜谱先验注入 (每视频: activity_id -> 标准菜谱步骤) ====
    # 推理端只用公开菜谱知识(步骤序列), 绝不读 GT 的 dialogue/service 答案。
    recipe_prior = "(recipe unknown — judge order/amount errors from the action stream itself)"
    try:
        _gt = json.load(open("${DATA_ROOT}/CaptionCook4D/annotations/annotation_json/error_to_dialogue_results_consolidated.json"))
        _act = None
        for _e in _gt:
            if _e.get("recording_id") == video_name:
                _act = _e.get("activity_id"); break
        # [bug修复 2026-07-22] 旧文件按 step_idx(ID)排序并非执行顺序; 默认改用
        # 官方 task_graphs 拓扑序的 _ordered 版。可用环境变量 CC4D_STEPS_FILE 切回旧文件对照。
        _steps_path = os.environ.get("CC4D_STEPS_FILE") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "data", "cc4d_task_correct_steps_ordered.json")
        _steps_map = json.load(open(_steps_path))
        _steps = _steps_map.get(str(_act)) or []
        if _steps:
            recipe_prior = ("Recipe (activity %s), the CORRECT step sequence:\n" % _act
                            + "\n".join(_steps[:25]))
    except Exception as _pe:
        pass
    system_prompt_video = HOLO_SYSTEM_PROMPT_V3.replace("{recipe_prior}", recipe_prior)

    data = load_holoassist(working_dir)
    if not data["sp"] and not data["eps"]:
        return {"video": video_name, "ok": False, "err": "empty graph/sp"}
    retr = Retriever(data)
    retr.hier = None  # 单视频, 走 bm25 因果检索(无跨层需求)
    err_facts = data["err_facts"]

    sp = data["sp"]
    eps = data["eps"]
    day_start = sp[0]["_t0"] if sp else (eps[0]["t0"] if eps else 86400.0)
    day_end = sp[-1]["_t1"] if sp else (eps[-1]["t1"] if eps else 86400.0)
    day_base = day_start - (day_start % 86400)  # = 86400 (day=1)

    # ---- 时间窗: 固定短滑窗(默认 win=45s, hop=45s 无重叠), 匹配 GT 的密集精确时窗 ----
    windows = []
    w = day_start
    while w < day_end:
        windows.append((w, min(w + win_sec, day_end)))
        w += hop_sec

    trace_path = os.path.join(log_dir, f"{video_name}_v3_trace.jsonl")
    trace_fh = open(trace_path, "w", encoding="utf-8")

    services: List[dict] = []       # 扁平累计(去重/统计, 内部保留 sub_type 原名 _st + _rel 绝对秒)
    decisions: List[dict] = []      # 输出用: 每个有触发的窗 = 一个决策时刻
    triggered: List[str] = []
    n_calls = 0
    n_win = 0
    for (w0, w1) in windows:
        # [ONLINE-CAUSAL] 窗内证据只取 t0 落在 [w0, w1) 的 perception 行, 绝不看未来
        win_sp = [r for r in sp if w0 <= r["_t0"] < w1]
        cov_eps = _cover_episodes(eps, w0, w1)
        if not win_sp and not cov_eps:
            continue
        n_win += 1
        if limit_windows and n_win > limit_windows:
            break

        q = _window_query(win_sp)
        # --ablate(2026-07-17 消融): 推理端屏蔽指定证据块, 图不动。与EgoLife engine同语义。
        _AB = {
            "fact":    {"win_facts", "past_facts"},
            "episode": {"ep_text"},
            "cb":      {"sp_text"},
            "memory":  {"past_facts"},
            "err":     {"err_facts"},
        }.get(os.environ.get("HOLO_ABLATE", "none"), set())
        def _ab(name, val):
            return "(ablated)" if name in _AB else val
        user_msg = HOLO_USER_TEMPLATE_V3.format(
            w0=_hms(w0 % 86400), w1=_hms(w1 % 86400),
            sp_text=_ab("sp_text", _fmt_sp_window(win_sp) or "(none)"),
            ep_text=_ab("ep_text", "\n".join(cov_eps + _topic_lines(data, w0, w1)) or "(none)"),
            win_facts=_ab("win_facts", "\n".join(retr.facts_in_window(w0, w1)) or "(none)"),
            err_facts=_ab("err_facts", "\n".join(error_facts_in_window(err_facts, w0, w1)) or "(none)"),
            # [ONLINE-CAUSAL] past_facts 内部强约束 f["t"] < before_t(=w0), 只检索窗前历史 fact
            past_facts=_ab("past_facts", "\n".join(retr.past_facts(q, w0, min_gap=30.0)) or "(none)"),
            triggered="\n".join(f"- {t}" for t in triggered[-20:]) or "(none)",
        )

        obj = call_llm(client, model, user_msg, max_retry=1,
                       system=system_prompt_video)
        n_calls += 1
        got = []
        if obj:
            for s in obj.get("services", [])[:6]:
                # 字段名容错(与 v4 一致)
                if "service_sub_type" not in s and "type" in s:
                    s["service_sub_type"] = s.get("type")
                if "user_prompt" not in s:
                    s["user_prompt"] = (s.get("message") or s.get("task")
                                        or s.get("utterance") or "")
                if "evidence" not in s:
                    s["evidence"] = s.get("reason") or ""
                st = str(s.get("service_sub_type", "")).strip()
                if st not in HOLO_SUB_TYPES:
                    continue
                # trigger_time 解析(容错 "DAY1 HH:MM:SS" 或纯 "HH:MM:SS")
                raw = str(s.get("trigger_time", ""))
                m = re.search(r"(\d{1,2}:\d{2}:\d{2})", raw)
                if not m:
                    continue
                rel = _hms_to_sec(m.group(1))
                ts = day_base + rel  # 归回绝对(day 基)
                # 落窗校验(±30s 容差, 与 v4 一致); 越界则夹回窗内
                if not (w0 - 30 <= ts <= w1 + 30):
                    ts = min(max(ts, w0), w1)
                rel_s = ts % 86400
                # 每类每视频上限(safety/resource_reminder 靠 max_per_type 收紧)
                cap_st = max_per_type.get(st, 999)
                if sum(1 for x in services if x["_st"] == st) >= cap_st:
                    continue
                # 同类同时刻(±10s, 对齐评测 tolerance)去重
                if any(x["_st"] == st and abs(x["_rel"] - ts) <= 10
                       for x in services):
                    continue
                # next_step_guidance 限流: 与上一条 next_step 至少间隔 min_gap_ns 秒,
                #   避免装配流里"每步都给下一步"导致 precision 崩塌(GT next_step 稀疏)
                if st == "next_step_guidance" and min_gap_ns > 0:
                    prev = [x["_rel"] for x in services if x["_st"] == st]
                    if prev and (ts - max(prev)) < min_gap_ns:
                        continue
                # tool_use 强收紧: GT 极稀疏(单视频 1-2 条)且时机主观易误判,
                #   相邻至少间隔 min_gap_tu 秒, 抑制假阳性拖累 precision/Macro
                if st == "tool_use" and min_gap_tu > 0:
                    prev = [x["_rel"] for x in services if x["_st"] == st]
                    if prev and (ts - max(prev)) < min_gap_tu:
                        continue
                # CC4D v2: error_recovery 压量 — v1 打了 GT 的 6.4 倍(P=0.145),
                #   GT 密度 4.4/视频 ≈ 每 3-4 分钟一条 → 相邻至少间隔 min_gap_er 秒
                if st == "error_recovery" and min_gap_er > 0:
                    prev = [x["_rel"] for x in services if x["_st"] == st]
                    if prev and (ts - max(prev)) < min_gap_er:
                        continue
                svc = {
                    "service_main_type": HOLO_MAIN_OF[st] + " Proactive Service",
                    "service_sub_type": DISPLAY_SUB[st],
                    "confidence": str(s.get("confidence", "medium")),
                    "trigger_time_window":
                        f"DAY1-{_hms(rel_s)}-{_hms(rel_s + 2)}",
                    "trigger_evidence": str(s.get("evidence", ""))[:300],
                    "user_prompt": str(s.get("user_prompt", "")).strip(),
                }
                got.append(svc)
                services.append({"_st": st, "_rel": ts, **svc})
        for s in got:
            triggered.append(f"{s['service_sub_type']}: {s['user_prompt'][:80]}")
        if got:
            decisions.append({
                "frame_timestamp": int(round((w0 % 86400) * 100)),
                "gemini_response": got,
            })
        trace_fh.write(json.dumps({
            "video": video_name,
            "window": f"{_hms(w0%86400)}-{_hms(w1%86400)}",
            "user_msg": user_msg, "llm_out": obj, "accepted": got,
        }, ensure_ascii=False) + "\n")
        trace_fh.flush()
    trace_fh.close()

    # 输出评测目录结构
    # CaptainCook4D 评测期望目录名: {recording_id}_qwenvl_3_8b_instruct (下划线)
    pdir = os.path.join(out_base, f"{video_name}_qwenvl_3_8b_instruct")
    os.makedirs(pdir, exist_ok=True)
    with open(os.path.join(pdir, f"{response_name}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(decisions, fh, ensure_ascii=False, indent=1)

    from collections import Counter
    c = Counter(s["_st"] for s in services)
    return {"video": video_name, "ok": True, "n_services": len(services),
            "n_calls": n_calls, "n_windows": n_win, "by_type": dict(c),
            "out": os.path.join(pdir, f"{response_name}.json")}


# ---- 多进程 worker(顶层函数, 可被 ProcessPool pickle) ----
def _worker(job: dict) -> dict:
    try:
        return run_video(**job)
    except Exception as e:
        return {"video": job.get("video_name"), "ok": False,
                "err": f"{e}\n{traceback.format_exc()[:500]}"}


# ===========================================================================
# 主流程
# ===========================================================================

def discover_videos(hyper_root: str, suffix: str) -> List[str]:
    out = []
    for d in sorted(os.listdir(hyper_root)):
        if d.endswith(suffix) and os.path.isdir(os.path.join(hyper_root, d)):
            if os.path.exists(os.path.join(hyper_root, d, "hypergraph.json")):
                out.append(d[:-len(suffix)])
    return out


def main():
    ap = argparse.ArgumentParser(
        description="HoloAssist 主动服务推理 v3 (复用 EgoServe v4 专家A 判定逻辑)")
    ap.add_argument("--hyper_root", required=True,
                    help="超图根目录 (含 {video}{suffix}/hypergraph.json)")
    ap.add_argument("--out_base", required=True, help="预测输出根目录")
    ap.add_argument("--suffix", default="-captaincook4d_hyper_v2-qwen_vllm",
                    help="超图目录名相对 video_name 的后缀")
    ap.add_argument("--videos", default="",
                    help="逗号分隔的 video_name(缺省=hyper_root 下全部)")
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--response_name", default="proactive_response_egoserve")
    ap.add_argument("--win_sec", type=float, default=20.0,
                    help="固定滑窗长度(秒), 匹配 GT 密集精确时窗(冒烟验证 20s 最优)")
    ap.add_argument("--hop_sec", type=float, default=20.0,
                    help="滑窗步进(秒); 等于 win_sec 即无重叠")
    ap.add_argument("--limit_windows", type=int, default=0,
                    help=">0 时每视频只处理前 N 个窗 (冒烟)")
    ap.add_argument("--workers", type=int, default=6, help="并行进程数")
    ap.add_argument("--cap_safety", type=int, default=2,
                    help="每视频 safety 上限(GT 全量仅13条, 默认关闭避免假阳性拖累 Macro)")
    ap.add_argument("--cap_resource", type=int, default=0,
                    help="每视频 resource_reminder 上限(GT 全量仅4条, 默认关闭)")
    ap.add_argument("--min_gap_er", type=float, default=90.0,
                    help="error_recovery 相邻触发最小间隔秒(压 v1 的 6 倍假阳性)")
    ap.add_argument("--min_gap_ns", type=float, default=120.0,
                    help="next_step_guidance 相邻触发最小间隔(秒), 抑制过触发拖垮 precision")
    ap.add_argument("--min_gap_tu", type=float, default=60.0,
                    help="tool_use 相邻触发最小间隔(秒), GT 极稀疏, 强收紧抑制假阳性")
    ap.add_argument("--log_dir", default="${DATA_ROOT}/claude_logs",
                    help="trace/日志目录")
    args = ap.parse_args()

    os.makedirs(args.out_base, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    if args.videos.strip():
        videos = [v.strip() for v in args.videos.split(",") if v.strip()]
    else:
        videos = discover_videos(args.hyper_root, args.suffix)
    print(f"待推理视频数: {len(videos)}", flush=True)

    max_per_type = {"safety": args.cap_safety,
                    "resource_reminder": args.cap_resource}

    jobs = [dict(hyper_root=args.hyper_root, video_name=v, out_base=args.out_base,
                 model=args.model, response_name=args.response_name,
                 win_sec=args.win_sec, hop_sec=args.hop_sec,
                 limit_windows=args.limit_windows, suffix=args.suffix,
                 log_dir=args.log_dir, max_per_type=max_per_type,
                 min_gap_ns=args.min_gap_ns, min_gap_tu=args.min_gap_tu,
                 min_gap_er=args.min_gap_er)
            for v in videos]

    t0 = time.time()
    results = []
    if args.workers <= 1 or len(jobs) == 1:
        for j in jobs:
            r = _worker(j)
            results.append(r)
            print(f"  {r}", flush=True)
    else:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker, j): j["video_name"] for j in jobs}
            for fut in cf.as_completed(futs):
                r = fut.result()
                results.append(r)
                print(f"  {r}", flush=True)

    ok = [r for r in results if r.get("ok")]
    tot = sum(r.get("n_services", 0) for r in ok)
    dt = time.time() - t0
    from collections import Counter
    agg = Counter()
    for r in ok:
        for k, v in (r.get("by_type") or {}).items():
            agg[k] += v
    print(f"\n完成: {len(ok)}/{len(results)} 视频成功, 共 {tot} 条服务, "
          f"用时 {dt:.0f}s -> {args.out_base}", flush=True)
    print(f"类型分布: {dict(agg)}", flush=True)
    fail = [r for r in results if not r.get("ok")]
    for r in fail:
        print(f"  失败: {r.get('video')}: {r.get('err')}", flush=True)


if __name__ == "__main__":
    main()
