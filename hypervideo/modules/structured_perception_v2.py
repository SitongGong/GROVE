"""通道B v2: 时间戳三元组 + 流式上下文 + 确定性去重 (2026-07-06, 用户定稿方向:
"优化建图和三元组提取, 特别是去重+组合, 保证>30%题的信息全面正确")。

对 v1 的三处结构升级 (v1 保持不动, 本文件独立成 v2, 产物写
structured_perception_v2.jsonl, 与 v1 并存):

1. 事件=带时间戳的三元组实例: 每个 atomic_event 绑定帧号 -> 绝对秒。单次调用内
   模型在完整帧序上下文里自判"跨帧同实例"(实验验证: 筋斗云/开地图类从0救回)。
2. 流式连续性: 每窗调用附上前一窗末尾已记录的事件清单 (prev_context), 明确
   "进行中的同一动作不要再报" —— 从源头消灭跨窗重复观测, 而非事后时间窗启发式
   (实验教训: 事后合并会误杀真实连击)。
3. 确定性去重+实体规范化: 残余边界重复按硬规则合并 (同规范化(action,object)
   且 Δt<=帧间隔+2s 且分属相邻窗); 实体名规范化后跨窗聚合成注册表
   (build_entity_registry, 供检索层"房间清单组合"用)。

已吸收的全部实验教训 (graph_gt_check / sp_dense_day_test 系列):
  - 动作词表必须开放 (封闭词表=没写的动作永久失明, 筋斗云案)
  - OCR 必须含一切数字读数 (灵蕴总数 153643 案)
  - 实体清单不可省 (静态计数与UI读数的证据来源)
  - 采样有效间隔不得比 5s 稀 (长段拉稀漏计案)
  - 复读退化防护: key顺序(事件先)+上限+记录级去重 (v1 教训)
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Dict, List, Optional, Tuple

from hypervideo.modules.structured_perception import (
    _parse_json_object, _dedup_records,
)

logger = logging.getLogger(__name__)


# ======================================================================
# Prompts (占位符 str.replace 填充)
# ======================================================================

SP2_PROMPT_GAME = """You are a structured event recorder for a third-person game playthrough video (Black Myth: Wukong, Chinese UI).
You see {num_frames} frames numbered 1..{num_frames} in temporal order, sampled {interval_sec}s apart, covering video time {abs_start} to {abs_end}.

{prev_context}

Return ONE JSON object with EXACTLY these keys, IN THIS ORDER:

1. "atomic_events": every discrete gameplay action INSTANCE:
   {"frame": <frame number (1..{num_frames}) where the action COMPLETES>,
    "subject": "player",
    "action": "<ONE short verb phrase; use the game's OWN term when the UI shows it (Chinese verbatim, e.g. 腾云 / 定身 / 安身). Examples — NOT exhaustive, record EVERY distinct action you see, listed or not: defeat / cast_spell / drink_gourd / meditate / pick_up_item / unlock_ability / open_chest / open_map / ride_cloud / crack_whip / dodge / die / respawn / enter_area / talk_to_npc / level_up / equip>",
    "object": "<target: enemy/NPC/item/spell name, Chinese verbatim when from UI>",
    "detail": "<one short clause>"}
   INSTANCE RULES (critical):
   - An action spanning several consecutive frames (one fight, one animation) = ONE event at its completion frame. NEVER report the same kill/pickup/cast twice.
   - Genuinely separate occurrences (two different monsters defeated, two sips) = separate events, each with its own frame.
   - If an action was ALREADY REPORTED at the end of the previous window (see context above) and is still ongoing/completing here, do NOT report it again.
   - On-screen BUTTON PROMPTS reveal the action (腾云 = mounting the cloud) — use them.
   - NAME every character/NPC the player meets or talks to (dialogue name cards, boss intro cards, subtitles give names — record them verbatim; first encounters are asked about later).

2. "on_screen_text": EVERY readable UI text VERBATIM in Chinese with its frame: {"frame": N, "text": "..."} — location labels (黑风山), chapter cards (第二回), boss HP-bar names, NPC dialogue name cards, item toasts, quest text, skill names, AND ALL NUMERIC COUNTERS/READOUTS (灵蕴 totals, item quantities, damage, prices, skill points). Numbers are answer evidence — never skip.

3. "entities": distinct visible game entities — enemies, NPCs, items, spells, weapons, interactable scene objects (chests, shrines, altars, traps). EXCLUDE pure background scenery. Merge identical enemies into ONE record with the exact count; NEVER two records with the same name. AT MOST 30:
   {"name": "<UI-verbatim name when shown, else precise descriptor>",
    "type": "boss|small_monster|npc|item|spell|weapon|scene_object",
    "count": <EXACT integer — count carefully even when large (12, 15, 24...); only write "30+" when truly more than 30>,
    "attributes": "<appearance / HP-bar state / phase>",
    "location": "<in-game biome or UI position>"}

Strictly factual — never invent. Output ONLY the JSON object, MINIFIED, no prose, no code fences."""

SP2_PROMPT_FIRSTPERSON = """You are a structured event recorder for a first-person daily-life video (camera-wearer POV, shared house with roommates).
You see {num_frames} frames numbered 1..{num_frames} in temporal order, sampled {interval_sec}s apart, covering wall-clock {abs_start} to {abs_end}.

{prev_context}

Return ONE JSON object with EXACTLY these keys, IN THIS ORDER:

1. "atomic_events": every discrete action INSTANCE, however trivial (each sip = one drink event, each phone glance = one check_phone event):
   {"frame": <frame number (1..{num_frames}) where the action COMPLETES>,
    "subject": "I" for the camera-wearer, or "<person descriptor or name>",
    "action": "<ONE short verb phrase. Examples — NOT exhaustive, record EVERY distinct action, listed or not: drink / eat / sit_down / stand_up / pick_up / put_down / open / close / hand_over / point_at / talk_to / check_phone / pay / scan_qr / swap_memory_card / take_photo / answer_phone / go_upstairs / go_downstairs / write / throw / crack_egg / wipe / plug_in / ...>",
    "object": "<what the action applies to>",
    "detail": "<one short clause>"}
   INSTANCE RULES (critical):
   - An action spanning several consecutive frames (one meal, one phone session) = ONE event at its completion frame. NEVER report the same instance twice.
   - Genuinely separate occurrences (two sips, two trips upstairs) = separate events with their own frames.
   - If an action was ALREADY REPORTED at the end of the previous window (see context above) and is still ongoing here, do NOT report it again.

2. "on_screen_text": every readable text VERBATIM with its frame: {"frame": N, "text": "..."} — signs, labels, brand logos, phone/laptop screens, menus, whiteboards, clothing prints, AND ALL NUMERIC READOUTS (prices, amounts, timers). Original language preserved.

3. "entities": PEOPLE and MOVABLE things — objects, food, devices, containers, decorations, bags, tools. EXCLUDE fixed architecture. Merge identical items into ONE record with the exact count; NEVER two records with the same name+location. AT MOST 30 — prioritize people, hand-held, tabletop:
   {"name": "<specific name>", "type": "person|object|food|device|furniture|animal",
    "count": <EXACT integer — count carefully even when large (12, 15, 24...); only write "30+" when truly more than 30>,
    "attributes": "<color/material/state; person: hair + top + bottom + accessories>",
    "location": "<on dining table / in my hand / first-floor living room / ...>"}
   Exact integer counts are the WHOLE POINT. Location must name the ROOM when identifiable — room-level inventories are aggregated later.

Strictly factual — never invent. If a count is uncertain, best exact integer + '?' in attributes.
Output ONLY the JSON object, MINIFIED, no prose, no code fences."""

# ── 新增: 为 ESTP / OVO / SB 适配的通道B prompt(按数据集内容量身,不复用day/week) ──

# ESTP: 第一人称日常操作视频(桌面/厨房/家务, 手部近景操作物体), 问题多问物体/属性/动作
SP2_PROMPT_ESTP = """You are a structured event recorder for a FIRST-PERSON (egocentric) daily-life activity video (the camera-wearer performs hands-on tasks: cooking, tidying, writing, using devices). You typically see the wearer's hands and the object being handled up close.
You see {num_frames} frames numbered 1..{num_frames} in temporal order, sampled {interval_sec}s apart, covering video time {abs_start} to {abs_end}.

{prev_context}

Return ONE JSON object with EXACTLY these keys, IN THIS ORDER:

1. "atomic_events": every discrete hand action INSTANCE (each grasp/cut/place = one event):
   {{"frame": <frame number (1..{num_frames}) where the action COMPLETES>,
    "subject": "I" for the camera-wearer, or "<other person descriptor>",
    "action": "<ONE short verb phrase, e.g. pick_up / put_down / cut / slice / peel / pour / stir / open / close / press / turn / wipe / hold / hand_over / write / plug_in / ...>",
    "object": "<the specific object acted upon>",
    "detail": "<one short clause: which hand, tool used, how>"}}
   INSTANCE RULES: an action spanning consecutive frames = ONE event at its completion frame; genuinely separate occurrences = separate events; do NOT re-report an action already reported at the end of the previous window.

2. "on_screen_text": every readable text VERBATIM with its frame: {{"frame": N, "text": "..."}} — labels, brand names, screens, packaging, AND numeric readouts. Original language preserved.

3. "entities": movable OBJECTS the wearer handles or sees on the surface (food, utensils, tools, devices, containers) + any people. EXCLUDE fixed architecture. Merge identical items into ONE record with exact count. AT MOST 30, prioritize the object CURRENTLY being handled:
   {{"name": "<specific object name>", "type": "object|food|device|utensil|container|person",
    "count": <EXACT integer; only "30+" when truly more>,
    "attributes": "<color / material / shape / state (open/peeled/sliced/...)>",
    "location": "<in my right hand / on cutting board / on the desk / ...>"}}
   Every concrete object must carry at least one visible attribute (colour/material/state).

Strictly factual — never invent. Output ONLY the JSON object, MINIFIED, no prose, no code fences."""

# OVO 第三人称 fallback: OVO 视频混杂(第一人称日常 + 第三人称游戏/他人视角),
# 逐图判断: 第一人称用 SP2_PROMPT_ESTP, 第三人称(含游戏)用此通用第三人称 prompt。
SP2_PROMPT_THIRD_GENERIC = """You are a structured event recorder for a THIRD-PERSON video (you observe people / characters / a game avatar acting on screen, NOT from their own eyes).
You see {num_frames} frames numbered 1..{num_frames} in temporal order, sampled {interval_sec}s apart, covering video time {abs_start} to {abs_end}.

{prev_context}

Return ONE JSON object with EXACTLY these keys, IN THIS ORDER:

1. "atomic_events": every discrete action INSTANCE performed by any on-screen subject:
   {{"frame": <frame number (1..{num_frames}) where the action COMPLETES>,
    "subject": "<the acting person/character, by role or appearance: 'the woman in red apron' / 'the player character' / 'the referee' — NEVER 'I'>",
    "action": "<ONE short verb phrase describing what they do>",
    "object": "<target of the action>",
    "detail": "<one short clause>"}}
   INSTANCE RULES: consecutive frames of one continuous action = ONE event at completion frame; separate occurrences = separate events; do NOT re-report an action already reported at the previous window's end. Describe subjects by attributes, never invent names.

2. "on_screen_text": EVERY readable on-screen text VERBATIM with its frame: {{"frame": N, "text": "..."}} — UI labels, subtitles, scoreboards, captions, chapter cards, AND ALL numeric readouts/counters (scores, timers, quantities). Original language preserved. Numbers are answer evidence — never skip.

3. "entities": distinct visible subjects and salient objects (people, characters, held items, interactable objects). EXCLUDE pure background scenery. Merge identical entities into ONE record with exact count. AT MOST 30:
   {{"name": "<role/appearance descriptor, or UI-verbatim name if shown>",
    "type": "person|character|object|device|scene_object",
    "count": <EXACT integer; only "30+" when truly more>,
    "attributes": "<appearance / colour / state>",
    "location": "<on-screen position or scene location>"}}

Strictly factual — never invent. Output ONLY the JSON object, MINIFIED, no prose, no code fences."""

# SB: 全第三人称通用视频(体育直播/UI/演示等), 问题多问实时感知+屏幕文本/计数(如scoreboard显示3就输出3)
SP2_PROMPT_SB = """You are a structured event recorder for a THIRD-PERSON streaming video (sports broadcast, UI demo, live show, tutorial — you watch the scene, not from a participant's eyes).
You see {num_frames} frames numbered 1..{num_frames} in temporal order, sampled {interval_sec}s apart, covering video time {abs_start} to {abs_end}.

{prev_context}

Return ONE JSON object with EXACTLY these keys, IN THIS ORDER:

1. "atomic_events": every discrete on-screen action/event INSTANCE (a player scores, a button is pressed, a scene changes):
   {{"frame": <frame number (1..{num_frames}) where it COMPLETES>,
    "subject": "<who/what acts, by role/appearance — NEVER 'I'>",
    "action": "<ONE short verb phrase>",
    "object": "<target>",
    "detail": "<one short clause>"}}
   INSTANCE RULES: continuous action across frames = ONE event at completion; separate occurrences = separate events; don't re-report a prior-window action.

2. "on_screen_text": EVERY readable on-screen text VERBATIM with its frame: {{"frame": N, "text": "..."}} — SCOREBOARDS, timers, captions, subtitles, UI labels, buttons, AND ALL NUMERIC READOUTS (scores, counts, prices, clock). This is CRITICAL: many questions ask to read a number off the screen (e.g. a scoreboard value) — capture every number with its frame. Never skip numbers.

3. "entities": distinct visible subjects/objects (people, teams, UI elements, salient objects). EXCLUDE static background. Merge identical entities into ONE record with exact count. AT MOST 30:
   {{"name": "<role/appearance or UI-verbatim label>",
    "type": "person|team|ui_element|object|scene_object",
    "count": <EXACT integer; only "30+" when truly more>,
    "attributes": "<appearance / colour / state / value shown>",
    "location": "<on-screen position>"}}

Strictly factual — never invent. Output ONLY the JSON object, MINIFIED, no prose, no code fences."""

_SP2_PROMPTS = {"day": SP2_PROMPT_GAME, "week": SP2_PROMPT_FIRSTPERSON,
                "month": SP2_PROMPT_GAME,
                "estp": SP2_PROMPT_ESTP,
                "ovo_first": SP2_PROMPT_ESTP,        # OVO第一人称图用日常操作prompt
                "ovo_third": SP2_PROMPT_THIRD_GENERIC,  # OVO第三人称图用通用第三人称
                "sb": SP2_PROMPT_SB}


def get_sp2_prompt(dataset_type: str) -> str:
    return _SP2_PROMPTS[dataset_type]


# ======================================================================
# 规范化 / 去重
# ======================================================================

def _norm(s) -> str:
    return re.sub(r"[^a-z0-9一-鿿]", "", str(s or "").lower())


def boundary_dedup(prev_tail: List[dict], cur_events: List[dict],
                   gap_sec: float) -> List[dict]:
    """跨窗确定性去重: 当前窗开头的事件若与上一窗末尾事件同规范化(action,object)
    且时间差 <= gap_sec, 判为同一实例的边界重复观测, 丢弃。只作用于窗边界
    (prev_tail 已限定为上一窗末尾), 不影响窗内真实连击。"""
    if not prev_tail:
        return cur_events
    tail_keys = {( _norm(e.get("action")), _norm(e.get("object")) ): e.get("t")
                 for e in prev_tail}
    out = []
    for e in cur_events:
        k = (_norm(e.get("action")), _norm(e.get("object")))
        tprev = tail_keys.get(k)
        if tprev is not None and e.get("t") is not None \
                and 0 <= e["t"] - tprev <= gap_sec:
            continue
        out.append(e)
    return out


# ======================================================================
# Extractor
# ======================================================================

class StructuredPerceptionV2Extractor:
    """v2 抽取器。与 v1 相同的容错/续跑契约; 额外维护 per-stream 的上一窗末尾
    事件 (prev_tail) 供流式上下文与边界去重。stream_key 用于并行时隔离上下文链
    (如 chunk 级并行: 同 chunk 内串行有上下文, 跨 chunk 无)。"""

    OUT_NAME = "structured_perception_v2.jsonl"

    def __init__(self, *, vllm_base_url: str, vllm_model_name: str,
                 working_dir: str, dataset_type: str,
                 interval_seconds: float = 5.0, max_new_tokens: int = 3000,
                 timeout: float = 300.0):
        from openai import OpenAI
        self._client = OpenAI(base_url=vllm_base_url,
                              api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
                              timeout=timeout)
        self._model = vllm_model_name
        self._tpl = get_sp2_prompt(dataset_type)
        self._interval = interval_seconds
        self._max_tokens = max_new_tokens
        self._out_path = os.path.join(working_dir, self.OUT_NAME)
        self._lock = threading.Lock()
        self._done = self._load_done()
        self._prev_tail: Dict[str, List[dict]] = {}
        self.n_ok = 0
        self.n_fail = 0
        logger.info(f"[SPv2] 启用: url={vllm_base_url} out={self._out_path} "
                    f"(已抽 {len(self._done)}, resume 跳过)")

    def _load_done(self) -> set:
        done = set()
        if os.path.exists(self._out_path):
            for line in open(self._out_path, encoding="utf-8"):
                try:
                    done.add(json.loads(line)["time_span"])
                except Exception:
                    continue
        return done

    def _prev_context_block(self, stream_key: str) -> str:
        tail = self._prev_tail.get(stream_key) or []
        if not tail:
            return "(This is the first window of this segment — no previous context.)"
        lines = "; ".join(f"{e.get('action')} {e.get('object')}"
                          for e in tail[-6:])
        return ("Events ALREADY RECORDED at the end of the previous window "
                f"(do NOT re-report the same ongoing instance): {lines}")

    def extract_window(self, window_b64: List[str], time_span: str,
                       day_num: int, win_start_abs: float,
                       stream_key: str = "default") -> Optional[dict]:
        with self._lock:
            if time_span in self._done:
                return None
        try:
            return self._inner(window_b64, time_span, day_num,
                               win_start_abs, stream_key)
        except Exception as e:
            self.n_fail += 1
            logger.warning(f"[SPv2] {time_span} 失败(跳过): {e}")
            return None

    def _inner(self, window_b64, time_span, day_num, win_start_abs,
               stream_key) -> Optional[dict]:
        parts = time_span.split("-")
        abs_start = f"DAY{day_num}-{parts[1]}" if len(parts) >= 3 else time_span
        abs_end = f"DAY{day_num}-{parts[2]}" if len(parts) >= 3 else time_span
        prompt = (self._tpl
                  .replace("{num_frames}", str(len(window_b64)))
                  .replace("{interval_sec}", str(int(self._interval)))
                  .replace("{abs_start}", abs_start)
                  .replace("{abs_end}", abs_end)
                  .replace("{prev_context}",
                           self._prev_context_block(stream_key)))
        content = [{"type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
                   for b in window_b64]
        content.append({"type": "text", "text": prompt})
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": content}],
            max_tokens=self._max_tokens, temperature=0.1)
        txt = (resp.choices[0].message.content or "") if resp.choices else ""
        rec = _parse_json_object(txt)
        if rec is None:
            self.n_fail += 1
            logger.warning(f"[SPv2] {time_span} JSON解析失败: {txt[:100]!r}")
            return None
        # 帧号 -> 绝对秒
        events = []
        for e in rec.get("atomic_events") or []:
            if not isinstance(e, dict):
                continue
            try:
                fr = max(int(e.get("frame", 1)), 1)
            except (TypeError, ValueError):
                fr = 1
            e["t"] = win_start_abs + (fr - 1) * self._interval
            events.append(e)
        events = _dedup_records(events,
                                ("subject", "action", "object", "frame"))
        # 跨窗边界去重 (确定性规则)
        events = boundary_dedup(self._prev_tail.get(stream_key) or [],
                                events, gap_sec=self._interval + 2.0)
        ocr = []
        for x in rec.get("on_screen_text") or []:
            if isinstance(x, dict):
                try:
                    fr = max(int(x.get("frame", 1)), 1)
                except (TypeError, ValueError):
                    fr = 1
                ocr.append({"t": win_start_abs + (fr - 1) * self._interval,
                            "text": str(x.get("text", ""))})
            elif isinstance(x, str):
                ocr.append({"t": win_start_abs, "text": x})
        out = {
            "time_span": time_span, "day_num": day_num,
            "atomic_events": events[:60],
            "on_screen_text": ocr[:60],
            "entities": _dedup_records(rec.get("entities") or [],
                                       ("name", "location"))[:40],
        }
        with self._lock:
            if time_span in self._done:
                return None
            with open(self._out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            self._done.add(time_span)
            self.n_ok += 1
            if self.n_ok % 100 == 0:
                logger.info(f"[SPv2] {self.n_ok} ok / {self.n_fail} fail")
        # 更新上下文链: 本窗最后 10s 的事件为下一窗的 prev_tail
        cutoff = win_start_abs + len(window_b64) * self._interval - 10
        self._prev_tail[stream_key] = [e for e in events
                                       if e.get("t", 0) >= cutoff][-6:]
        return out


# ======================================================================
# 读取端 + 实体注册表 (组合)
# ======================================================================

def load_structured_log_v2(working_dir: str) -> List[dict]:
    path = os.path.join(working_dir, StructuredPerceptionV2Extractor.OUT_NAME)
    if not os.path.exists(path):
        return []
    by_span: Dict[str, dict] = {}
    for line in open(path, encoding="utf-8"):
        try:
            rec = json.loads(line)
            by_span[rec["time_span"]] = rec
        except Exception:
            continue
    recs = list(by_span.values())

    def _key(r):
        p = r["time_span"].split("-")
        h, m, s = p[1].split(":")
        return int(p[0]) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)
    recs.sort(key=_key)
    return recs


def merge_cross_window_events(records: List[dict],
                              boundary_gap: float = 7.0) -> List[dict]:
    """跨窗长动作合并 (读取端确定性规则, 2026-07-06 用户三类问题之(c))。

    抽取端的 prev_context/boundary_dedup 只在同 chunk 上下文链内生效且是"丢弃"
    语义; 这里在全量读取时做"合并"语义: 相邻两窗中同规范化 (subject,action,object)
    且时间差<=boundary_gap 的观测 => 同一实例, 合并为一条 {t: 首次观测,
    t_end: 末次观测, n_obs: 观测次数}。n_obs 累积 = 置信度信号
    (借鉴 streaming_op._merge_edges_then_upsert 的权重累加)。
    只跨窗合并 —— 窗内真实连击由抽取端模型在完整帧序里区分, 不受影响。
    返回展平且按 t 排序的事件实例列表。"""
    flat: List[dict] = []
    for r in records:
        for e in r.get("atomic_events") or []:
            if isinstance(e, dict) and e.get("t") is not None:
                flat.append({**e, "_win": r["time_span"]})
    flat.sort(key=lambda e: e["t"])
    out: List[dict] = []
    for e in flat:
        k = (_norm(e.get("subject")), _norm(e.get("action")),
             _norm(e.get("object")))
        prev = out[-1] if out else None
        if prev is not None \
                and (_norm(prev.get("subject")), _norm(prev.get("action")),
                     _norm(prev.get("object"))) == k \
                and prev.get("_win") != e.get("_win") \
                and 0 <= e["t"] - prev.get("t_end", prev["t"]) <= boundary_gap:
            prev["t_end"] = e["t"]
            prev["n_obs"] = prev.get("n_obs", 1) + 1
            continue
        out.append({**e, "t_end": e["t"], "n_obs": 1})
    return out


def _head_key(name: str) -> str:
    """头名词键: 英文取末词, 中文取整串规范化 —— 'silver laptop'/'laptop' 同组。"""
    n = str(name or "").lower().strip()
    en = re.findall(r"[a-z]+", n)
    if en:
        return en[-1]
    return _norm(n)


def build_entity_registry(records: List[dict],
                          scene_gap: float = 120.0) -> List[dict]:
    """实体组合 v2.1 (2026-07-06, 用户三类问题之(a): 静态物体计数底座)。

    升级点 (借鉴 streaming_op._merge_nodes_then_upsert 的 upsert 合并 +
    M3-Agent 等价闭包思想的轻量版, 不做 embedding 长期匹配):
    1. 分组键 = 头名词 (silver laptop / laptop 同组), 原名与属性全部保留 (集合并);
    2. **场景桶**: 同组观测按时间邻近聚簇 (相邻观测 gap>scene_gap 断开新场景),
       count 在【场景内】取 max —— 修掉全局 max 把不同房间/不同天同名物体
       混算的缺陷; 同场景分块可见时 max 为该场景数量下界;
    3. 条目含 per-scene 计数, 检索侧按题目时间范围选对应场景。"""
    from collections import defaultdict
    groups: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        p = r["time_span"].split("-")
        h, m, s = p[1].split(":")
        t = int(p[0]) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)
        for e in r.get("entities") or []:
            if isinstance(e, dict) and e.get("name"):
                groups[_head_key(e["name"])].append({**e, "t": t})
    registry = []
    for k, ms in groups.items():
        ms.sort(key=lambda x: x["t"])
        # 场景桶切分
        scenes: List[List[dict]] = []
        for m in ms:
            if scenes and m["t"] - scenes[-1][-1]["t"] <= scene_gap:
                scenes[-1].append(m)
            else:
                scenes.append([m])
        scene_rows = []
        for sc in scenes:
            counts = []
            for m in sc:
                try:
                    counts.append(int(m.get("count", 1)))
                except (TypeError, ValueError):
                    pass
            scene_rows.append({
                "t_start": sc[0]["t"], "t_end": sc[-1]["t"],
                "n_mentions": len(sc),
                "max_count": max(counts) if counts else None,
                "locations": sorted({str(m.get("location", ""))[:40]
                                     for m in sc})[:6],
            })
        registry.append({
            "key": k,
            "names": sorted({str(m.get("name", ""))[:40] for m in ms})[:6],
            "n_mentions": len(ms),
            "n_scenes": len(scene_rows),
            "scenes": scene_rows,
            "mentions": ms,
        })
    registry.sort(key=lambda r: -r["n_mentions"])
    return registry
