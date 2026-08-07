"""通道B: 结构化感知 (Structured Perception) —— caption 之外的第二信息通道。

背景 (2026-07-05 用户定稿方案):
  MM-Lifelong 三个 split 的第一大类都是 Counting, day/week 的 counting 多为
  "局部片段内枚举" (桌上 8 台笔记本 / 扫码 9 次)。episode/topic 摘要必然丢这种
  精确数字, 且自然语言 caption 写没写到某个实体不可控。
  解法 (对齐 MemDreamer 实体/微事件节点思想): 建图时对每个窗口的同一批帧再调一次
  VLM, 输出**结构化 JSON**(实体清单+原子动作+逐字OCR), 独立于 caption 存储。
  计数题 => 检索时对原子事件/实体记录聚合, 不依赖 caption 措辞;
  caption 漏记 => 结构化通道仍有记录 (补救通道)。

行为契约:
  - 每个 caption 窗口成功后调 extract_window(同帧, 同 time_span), 结果 append 到
    working_dir/structured_perception.jsonl (线程安全)。
  - resume 安全: 启动时读已有 jsonl 的 time_span 集合, 抽过的窗口直接跳过。
  - 任何失败只 warn 不抛, 绝不影响 caption 主通道。
  - 默认关闭: mmlifelong_processing --enable_structured_perception 开启;
    不开启时原 pipeline 行为完全不变 (本模块不被 import 也可运行)。
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# ======================================================================
# Prompts (按 dataset_type 选)。占位符用 {token} 形式但以 str.replace 填充,
# 避免 .format 对 JSON 花括号的转义地狱。
# ======================================================================

# week / EgoLife 第一人称
SP_PROMPT_FIRSTPERSON = """You are a structured visual inventory recorder for a first-person daily-life video (camera-wearer POV, shared house with roommates).
You see {num_frames} frames sampled at {interval_sec}s intervals covering wall-clock {abs_start} to {abs_end}.

Return ONE JSON object with EXACTLY these three keys, IN THIS ORDER:

1. "atomic_events": every discrete action visible in these frames, however trivial (each sip = one drink event, each phone glance = one check_phone event):
   {"subject": "I" for the camera-wearer, or "<person descriptor or name>",
    "action": "<ONE short verb phrase. Examples — NOT an exhaustive list, record EVERY distinct action you see, listed or not: drink / eat / sit_down / stand_up / pick_up / put_down / open / close / hand_over / point_at / talk_to / check_phone / pay / scan_qr / swap_memory_card / take_photo / answer_phone / go_upstairs / go_downstairs / write / throw / crack_egg / wipe / plug_in / ...>",
    "object": "<what the action applies to>",
    "detail": "<one short clause of context>"}
   Empty list only if truly nothing happens.

2. "on_screen_text": every readable piece of text, VERBATIM, original language preserved (Chinese/English): signs, labels, brand logos, phone/laptop screens, menus, whiteboards, clothing prints. Empty list if none.

3. "entities": PEOPLE and MOVABLE things visible across these frames — objects, food, devices, containers, decorations, bags, tools. EXCLUDE fixed architecture (walls, floors, doors, windows, ceilings, built-in counters and their parts). One record per DISTINCT entity or homogeneous group — merge identical items into ONE record carrying the exact count; NEVER output two records with the same name+location. AT MOST 30 entity records — prioritize people, hand-held items, tabletop items:
   {"name": "<specific name: 'silver laptop' not 'device', 'strawberry cake' not 'food'>",
    "type": "person|object|food|device|furniture|animal",
    "count": <EXACT integer — count carefully even when large (12, 15, 24...); only write "30+" when truly more than 30>,
    "attributes": "<color/material/state; for a person: hair + top + bottom + accessories>",
    "location": "<on dining table / in my hand / background shelf / ...>"}
   Exact integer counts are the WHOLE POINT: never 'some'/'several'.

Strictly factual — never invent. If a count is uncertain, give your best exact integer and append '?' to attributes.
Output ONLY the JSON object, MINIFIED (single line, no indentation), no prose, no code fences."""

# day / 黑神话 游戏实况 (第三人称)
SP_PROMPT_GAME = """You are a structured visual inventory recorder for a third-person game playthrough video (Black Myth: Wukong, Chinese UI).
You see {num_frames} frames sampled at {interval_sec}s intervals covering video time {abs_start} to {abs_end}.

Return ONE JSON object with EXACTLY these three keys, IN THIS ORDER:

1. "atomic_events": every discrete gameplay action visible in these frames:
   {"subject": "player",
    "action": "<ONE short verb phrase; use the game's OWN term when the UI shows it (Chinese verbatim, e.g. 腾云 / 定身 / 安身). Examples — NOT an exhaustive list, record EVERY distinct action you see, listed or not: defeat / hit / get_hit / dodge / cast_spell / transform / drink_gourd / meditate / pick_up_item / unlock_ability / open_chest / open_map / ride_cloud / crack_whip / die / respawn / enter_area / talk_to_npc / level_up / equip>",
    "object": "<target: enemy name / item name / spell name (Chinese verbatim when from UI)>",
    "detail": "<one short clause: which spell, what item, cause of death, ...>"}
   Each kill / each spell cast / each gourd sip / each pickup = ONE separate event. These events are counted later — completeness matters more than elegance. On-screen BUTTON PROMPTS reveal the current action (e.g. 腾云 = mounting the somersault cloud) — use them.

2. "on_screen_text": EVERY readable UI text VERBATIM in Chinese: location labels (e.g. 黑风山), chapter title cards (e.g. 第二回), boss HP-bar names, item pickup toasts, quest text, dialogue subtitles, skill names, AND ALL NUMERIC COUNTERS/READOUTS (currency 灵蕴 totals, item quantities, damage numbers, prices, skill points). Numbers on screen are answer evidence — never skip them. Empty list if none.

3. "entities": distinct visible game entities across these frames — enemies, NPCs, items, spells, weapons, AND interactable scene objects (chests, shrines, altars, traps, rolling hazards, doors). EXCLUDE only pure background scenery. Merge identical enemies into ONE record carrying the exact count; NEVER output two records with the same name. AT MOST 30 entity records:
   {"name": "<exact name from UI when shown (boss name / item name / spell name, keep Chinese verbatim), else a precise descriptor like 'wolf-headed spear-wielding small monster'>",
    "type": "boss|small_monster|npc|item|spell|weapon|location",
    "count": <EXACT integer — count carefully even when large (12, 15, 24...); only write "30+" when truly more than 30>,
    "attributes": "<appearance / HP-bar state / phase>",
    "location": "<in-game biome or UI position>"}

Strictly factual — never invent enemies, items or names not visible.
Output ONLY the JSON object, MINIFIED (single line, no indentation), no prose, no code fences."""

# month / 旅行 vlog (第三人称) — 备用, month 建图开启通道B时用
SP_PROMPT_VLOG = """You are a structured visual inventory recorder for a third-person travel-vlog video (a streamer touring China, mixed Chinese-English).
You see {num_frames} frames sampled at {interval_sec}s intervals covering video time {abs_start} to {abs_end}.

Return ONE JSON object with EXACTLY these three keys, IN THIS ORDER:

1. "atomic_events": every discrete action (each song sung = one sing event, each dish tasted = one eat event):
   {"subject": "streamer" or "<person descriptor>",
    "action": "<ONE short verb phrase. Examples — NOT an exhaustive list, record EVERY distinct action: sing / eat / order / pay / walk / ride / greet_fan / bargain / take_photo / board_train / check_in / ...>",
    "object": "<what/whom>",
    "detail": "<one short clause: which song, which dish, which city cue>"}

2. "on_screen_text": every readable text VERBATIM (Chinese/English): location signs, shop names, menus, prices, subtitles. Empty list if none.

3. "entities": distinct visible things — people (streamer / locals / fans), dishes, landmarks, shops, vehicles, animals, devices. EXCLUDE generic scenery. Merge identical items into ONE record carrying the exact count; NEVER output two records with the same name+location. AT MOST 30 entity records:
   {"name": "<specific: 'bowl of spicy hotpot' not 'food'; person: 'middle-aged shop owner in blue apron'>",
    "type": "person|food|landmark|shop|vehicle|object|animal",
    "count": <EXACT integer — count carefully even when large (12, 15, 24...); only write "30+" when truly more than 30>,
    "attributes": "<color/clothing/state>",
    "location": "<city / street / restaurant / stage ... use visible signs>"}

Strictly factual — never invent. Output ONLY the JSON object, MINIFIED (single line, no indentation), no prose, no code fences."""

SP_PROMPT_HOLOASSIST = """You are a structured visual inventory recorder for a first-person TOOL-OPERATION video (HoloAssist: the camera-wearer performs a hands-on assembly / disassembly / repair / device-setup task, sometimes guided by an instructor).

Input: {num_frames} frames sampled every {interval_sec}s. Time span: {abs_start} -> {abs_end}.
Output STRICT JSON only:
{{"entities": [...], "atomic_events": [...], "on_screen_text": [...]}}

entities — a per-moment census of TASK OBJECTS visible in this window:
  {{"name": "<tool/part/fastener/device>", "type": "tool|part|fastener|device|material", "count": <exact number>, "attributes": "<state: attached/detached/open/loose/inserted-backwards/...>", "location": "<in left hand | on table | inside chassis | ...>"}}
  COUNT EXACTLY (3 screws is different from 4). State matters more than color: record orientation (upside-down, reversed), attachment (loose/tight), completeness.

atomic_events — every distinct hand/tool action of the camera-wearer (subject "I") and the instructor if present:
  {{"subject": "I|instructor", "action": "<verb_phrase: pick_up/insert/screw_in/detach/flip/align/press/drop/retry>", "object": "<target>", "detail": "<one sentence incl. HOW: which hand, which slot/side, success or visible struggle/mistake (wrong orientation, part slips, repeated attempts, hesitation)>"}}
  MISTAKE SIGNALS ARE GOLD: wrong part, wrong orientation, wrong slot, skipped fastening, dropped item, undo/redo — always record them explicitly.

on_screen_text — verbatim text on device screens / manuals / labels / indicator lights visible in frame.

Rules: report only what is VISIBLE; use exact counts; one atomic_event per distinct action; empty arrays allowed."""

# CaptainCook4D: 第一人称做饭视频 (装配/维修 -> 烹饪场景)
SP_PROMPT_CAPTAINCOOK = """You are a structured visual inventory recorder for a first-person COOKING video (CaptainCook4D: the camera-wearer prepares a recipe by hand — measuring, mixing, cutting, heating, plating).

Input: {num_frames} frames sampled every {interval_sec}s. Time span: {abs_start} -> {abs_end}.
Output STRICT JSON only:
{{"entities": [...], "atomic_events": [...], "on_screen_text": [...]}}

entities — a per-moment census of COOKING OBJECTS visible in this window:
  {{"name": "<ingredient/utensil/appliance/container>", "type": "ingredient|utensil|appliance|container|seasoning", "count": <exact number>, "attributes": "<state: raw/cooked/chopped/whole/melted/boiling/measured amount/...>", "location": "<in left hand | on cutting board | in bowl | on stove | in microwave | ...>"}}
  COUNT EXACTLY. Record STATE and AMOUNT precisely (1 egg vs 2 eggs; chopped vs whole; a pinch vs a cup; raw vs cooked); note appliance settings (heat level, timer) if visible.

atomic_events — every distinct cooking action of the camera-wearer (subject "I"):
  {{"subject": "I", "action": "<verb_phrase: pour/measure/chop/stir/whisk/coat/place/microwave/heat/flip/mix/season/plate>", "object": "<ingredient/utensil>", "detail": "<one sentence incl. HOW: which hand, how much, tool used, and any visible deviation (skipped a step, wrong amount, out-of-order action, over/under-cooking, hesitation/redo)>"}}
  RECORD what is actually done and its manner objectively — do NOT judge correctness against any recipe; just describe the observed action and any visible deviation.

on_screen_text — verbatim text on appliance displays / timers / packaging / labels visible in frame.

Rules: report only what is VISIBLE; use exact counts; one atomic_event per distinct action; empty arrays allowed."""

_SP_PROMPTS = {
    "week": SP_PROMPT_FIRSTPERSON,
    "day": SP_PROMPT_GAME,
    "month": SP_PROMPT_VLOG,
    "holoassist": SP_PROMPT_HOLOASSIST,
    "captaincook4d": SP_PROMPT_CAPTAINCOOK,
}


def get_sp_prompt_for_dataset(dataset_type: str) -> str:
    return _SP_PROMPTS[dataset_type]


# ======================================================================
# 容错 JSON 解析 (VLM 输出可能带 code fence / 前后缀 / 尾逗号)
# ======================================================================

def _repair_truncated_json(t: str) -> Optional[dict]:
    """输出被 max_tokens 截断时的修复: 回退到最后一个完整闭合的元素,
    再按括号栈补全所有未闭合的 }/]。"""
    stack: List[str] = []
    in_str = False
    esc = False
    last_good = -1          # 最后一次某元素完整闭合的位置 (含该闭合符)
    stack_at_good: List[str] = []
    for i, ch in enumerate(t):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
            last_good = i
            stack_at_good = list(stack)
    if last_good < 0:
        return None
    prefix = t[:last_good + 1]
    closers = "".join("}" if c == "{" else "]" for c in reversed(stack_at_good))
    candidate = re.sub(r",\s*([}\]])", r"\1", prefix + closers)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def _dedup_records(items, key_fields) -> List[dict]:
    """按 key_fields 去重 (清洗小模型复读退化的重复记录), 保序保首条。
    atomic_events 的 key 含 detail: 同窗口两次真实同类动作通常 detail 不同,
    而复读退化是整条记录逐字重复 —— 只清后者。"""
    seen = set()
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        k = tuple(str(it.get(f, "")).strip().lower() for f in key_fields)
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def _parse_json_object(text: str) -> Optional[dict]:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    s = t.find("{")
    if s < 0:
        return None
    e = t.rfind("}")
    if e > s:
        cand = t[s:e + 1]
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            # 常见问题: 尾逗号
            cand2 = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                return json.loads(cand2)
            except json.JSONDecodeError:
                pass
    # 截断修复 (max_tokens 打断输出)
    return _repair_truncated_json(t[s:])


# ======================================================================
# Extractor
# ======================================================================

class StructuredPerceptionExtractor:
    """每窗口一次 VLM 调用 -> 结构化记录 append 到 jsonl。线程安全, resume 去重。"""

    OUT_NAME = "structured_perception.jsonl"

    def __init__(
        self,
        *,
        vllm_base_url: str,
        vllm_model_name: str,
        working_dir: str,
        prompt_template: str,
        interval_seconds: float = 5.0,
        max_new_tokens: int = 3000,
        timeout: float = 300.0,
    ):
        from openai import OpenAI  # 延迟 import, 不开启通道B时无依赖
        self._client = OpenAI(
            base_url=vllm_base_url,
            api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
            timeout=timeout,
        )
        self._model = vllm_model_name
        self._tpl = prompt_template
        self._interval = interval_seconds
        self._max_tokens = max_new_tokens
        self._out_path = os.path.join(working_dir, self.OUT_NAME)
        self._lock = threading.Lock()
        self._done = self._load_done()
        self.n_ok = 0
        self.n_fail = 0
        logger.info(
            f"[SP] 通道B启用: url={vllm_base_url} out={self._out_path} "
            f"(已抽 {len(self._done)} 窗口, resume 跳过)"
        )

    def _load_done(self) -> set:
        done = set()
        if os.path.exists(self._out_path):
            with open(self._out_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        done.add(json.loads(line)["time_span"])
                    except Exception:
                        continue
        return done

    def extract_window(
        self, window_b64: List[str], time_span: str, day_num: int,
    ) -> Optional[dict]:
        """对一个已 caption 的窗口做结构化抽取。已抽过 / 失败均返回 None (不抛)。"""
        with self._lock:
            if time_span in self._done:
                return None
        try:
            return self._extract_inner(window_b64, time_span, day_num)
        except Exception as e:
            self.n_fail += 1
            logger.warning(f"[SP] {time_span} 失败 (跳过, 不影响caption): {e}")
            return None

    def _extract_inner(self, window_b64, time_span, day_num) -> Optional[dict]:
        # time_span 格式: "{day}-HH:MM:SS-HH:MM:SS"
        parts = time_span.split("-")
        abs_start = f"DAY{day_num}-{parts[1]}" if len(parts) >= 3 else time_span
        abs_end = f"DAY{day_num}-{parts[2]}" if len(parts) >= 3 else time_span
        prompt = (
            self._tpl
            .replace("{num_frames}", str(len(window_b64)))
            .replace("{interval_sec}", str(int(self._interval)))
            .replace("{abs_start}", abs_start)
            .replace("{abs_end}", abs_end)
        )
        content = [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
            for b64 in window_b64
        ]
        content.append({"type": "text", "text": prompt})
        # 2026-07-21: Qwen3.6(thinking模型)默认吐<think>/思考文字, 导致SP的JSON
        # 解析失败(输出"The user wants a structured JSON..."而非纯JSON)。
        # 设 VLLM_DISABLE_THINKING=1 关思考(其它非thinking模型不设则行为不变)。
        import os as _os
        _create_kw = dict(
            model=self._model,
            messages=[{"role": "user", "content": content}],
            max_tokens=self._max_tokens,
            temperature=0.1,
        )
        if _os.environ.get("VLLM_DISABLE_THINKING", "") == "1":
            _create_kw["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": False}}
        resp = self._client.chat.completions.create(**_create_kw)
        txt = (resp.choices[0].message.content or "") if resp.choices else ""
        rec = _parse_json_object(txt)
        if rec is None:
            self.n_fail += 1
            logger.warning(f"[SP] {time_span} JSON 解析失败: {txt[:120]!r}")
            return None
        out = {
            "time_span": time_span,
            "day_num": day_num,
            "entities": _dedup_records(
                rec.get("entities") or [], ("name", "location"))[:40],
            "atomic_events": _dedup_records(
                rec.get("atomic_events") or [],
                ("subject", "action", "object", "detail"))[:60],
            "on_screen_text": list(dict.fromkeys(
                x for x in (rec.get("on_screen_text") or [])
                if isinstance(x, str)))[:40],
        }
        with self._lock:
            if time_span in self._done:      # 并发下二次校验
                return None
            with open(self._out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            self._done.add(time_span)
            self.n_ok += 1
            if self.n_ok % 50 == 0:
                logger.info(f"[SP] 累计 {self.n_ok} 窗口 ok / {self.n_fail} fail")
        return out


# ======================================================================
# 读取端 (GT 对照 / 检索工具用)
# ======================================================================

def _time_span_start_seconds(time_span: str) -> float:
    """'{day}-HH:MM:SS-HH:MM:SS' -> day*86400 + start_sec (跨天可排序)。"""
    try:
        parts = time_span.split("-")
        day = int(parts[0])
        h, m, s = parts[1].split(":")
        return day * 86400 + int(h) * 3600 + int(m) * 60 + float(s)
    except Exception:
        return 0.0


def load_structured_log(working_dir: str) -> List[dict]:
    """读 structured_perception.jsonl, 按 time_span 去重(保留最后一条), 按时间排序。"""
    path = working_dir if working_dir.endswith(".jsonl") else os.path.join(
        working_dir, StructuredPerceptionExtractor.OUT_NAME)
    if not os.path.exists(path):
        return []
    by_span: Dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                by_span[rec["time_span"]] = rec
            except Exception:
                continue
    records = list(by_span.values())
    records.sort(key=lambda r: _time_span_start_seconds(r["time_span"]))
    return records
