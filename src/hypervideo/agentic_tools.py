"""Agentic 工具库 v3 —— OVO 检索 (对齐 HierarchicalRetriever, 无 PageRank).

与用户定稿的设计:
  固定底座 (build_baseline_context, 每题都喂, 非工具):
    - 标注 "共 N 个 episode, 总时长 X" 让模型感知视频规模
    - topic summary + 全部 episode 的 [#序号 time_span] subject — summary (全局骨架)
  检索工具 (模型自选; query 分路: semantic_query->embedding, keywords->BM25):
    - search_fact_only      mode='fact_only'    (原有)
    - search_episode_fact   mode='episode_fact' (原有, episode->超边->fact)
    - search_hierarchical   mode='hierarchical' (原有, topic->episode->fact)
    - search_captions       raw caption 现场关键词检索 (新增, 补 fact 抽取漏的细节)
  取详情工具 (不检索):
    - get_episode_description(idxs)  按底座序号取 episode 的 description (新增)

current_time_span: realtime(秒)->'1-HH:MM:SS', 与 episode.end_seconds 同基准, 用于时间过滤。
旧版 (7 臆造工具 / 3-mode-无分路) 见 .bak_simplified。
"""
from __future__ import annotations
import re
from typing import List, Optional, Tuple

from hypervideo.types import parse_frame_time_to_seconds
from hypervideo.ovobench_hyper_retrieval import _build_episode_blocks


def _fmt_dur(sec: float) -> str:
    sec = int(max(0, sec)); h = sec // 3600; m = (sec % 3600) // 60; s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


class HyperToolBank:
    def __init__(self, hyper_vg, current_time_span: str = "", fact_with_parent: bool = False,
                 idx=None, llm=None):
        self.hg = hyper_vg
        self.ts = current_time_span or ""
        self.fact_with_parent = fact_with_parent
        self.idx = idx          # IndexedHypergraph, 供 count_events 走正统 episode 级计数
        self.llm = llm
        self._cutoff = parse_frame_time_to_seconds(self.ts, "end") if self.ts else None
        # 按时间排序的 cutoff 前 episode (底座/工具共用同一套序号)。
        # 修(2026-06-26): 过滤从 end<=cutoff 改为 start<cutoff。旧逻辑会把"问题时刻所在的
        # 末 episode"整个砍掉(end 因 2s帧/10s窗取整常比 cutoff 大零点几秒), 实测 OVO realtime
        # 300题中 18% 底座全空、43% 丢末episode —— 最近内容(realtime 答案所在)被系统性丢失。
        # episode 开始于问题之前即含合法证据; 帧级仍按 start<cutoff 过滤, 不引入未来信息。
        hg = hyper_vg.hypergraph_builder.hypergraph
        eps = [ep for ep in hg.episodes.values()
               if self._cutoff is None or getattr(ep, 'start_seconds', 0) < self._cutoff]
        eps.sort(key=lambda e: getattr(e, 'end_seconds', 0))
        self._eps = eps                       # 序号 i -> self._eps[i-1]

    # ===== 固定底座 (非工具) =====
    # 全局 episode summary 骨架(带#序号) + 最近 N episode 详情(带#序号), 加视频规模标注。
    # 序号供 get_episode_description(idxs) 寻址。
    def build_baseline_context(self, near_n: int = 5):
        eps = self._eps
        if eps:
            dur = getattr(eps[-1], 'end_seconds', 0) - getattr(eps[0], 'start_seconds', 0)
            head = f"VIDEO: {len(eps)} episode(s), total ~{_fmt_dur(dur)} up to the question moment."
        else:
            head = "VIDEO: (no episodes before the question moment)"
        all_lines = [head]
        for i, ep in enumerate(eps, 1):
            subj = getattr(ep, 'subject', '') or ''
            # summary 截断到 ~120 字: 突出主题、避免多 episode 时长 summary 糊成一团 +
            # 被 all_eps[:N] 整体截断丢失后面的 episode。完整 summary 在 NEARBY 详情里。
            summ = (getattr(ep, 'summary', '') or '').rstrip()
            line = f"# Summary of Episode {i} [{getattr(ep,'time_span','')}] {subj}"
            if summ:
                line += f" : {summ}"
            all_lines.append(line)
        all_text = "\n".join(all_lines)
        near = eps[-near_n:] if eps else []
        base = len(eps) - len(near)
        near_lines = []
        for j, ep in enumerate(near):
            idx = base + j + 1
            desc = getattr(ep, 'episode_description', '') or ''
            block = f"#Episode{idx} [{getattr(ep,'time_span','')}] {getattr(ep,'subject','') or ''}"
            # if getattr(ep, 'summary', ''):
            #     block += f"\n  Summary: {ep.summary}"
            if desc:
                block += f"\n  Description: {desc}"
            near_lines.append(block)
        nearby_text = "\n\n".join(near_lines) or "(none)"
        return all_text, nearby_text

    def build_skeleton_index(self):
        """瘦身底座(2026-06-26, 用户设计): 只给 视频时长 + episode总数 + 每个episode的
        [time_span] subject —— 不给 summary/description。细节必须通过工具获取
        (get_recent_captions / get_recent_episodes / search_*), 迫使模型先取证再答。
        不改 build_baseline_context(merge2/bw 仍用原版)。"""
        eps = self._eps
        if eps:
            dur = getattr(eps[-1], 'end_seconds', 0) - getattr(eps[0], 'start_seconds', 0)
            head = f"VIDEO: {len(eps)} episode(s), total ~{_fmt_dur(dur)} up to the question moment."
        else:
            head = "VIDEO: (no episodes before the question moment)"
        lines = [head]
        for i, ep in enumerate(eps, 1):
            lines.append(f"#{i} [{getattr(ep, 'time_span', '')}] {getattr(ep, 'subject', '') or ''}")
        return "\n".join(lines)

    def get_recent_captions(self, seconds: float = 10.0, max_frames: int = 0) -> str:
        """realtime 专用: 返回问题时刻前最后 ~seconds 秒(默认10s, 对齐 direct 法)的 RECENT_CAPTIONS
        = 该 10s 内【全部】秒级帧 caption(不限帧数、不截断)+ 对应的 window-level 整体描述。
        建图时 caption 即 10s 一个整体(2s/帧 + window 级整体), 这里把这个整体完整送给模型。
        (2026-06-26 改: 旧版 12s/限8帧/截断 会多带早期矛盾帧且漏 window 描述, 故对齐 direct 法。
         max_frames=0 表示不限帧数; 工具返回不做任何截断。)"""
        def _es(fc):
            v = fc.get('end_seconds', fc.get('start_seconds', 0)) if isinstance(fc, dict) else getattr(fc, 'end_seconds', 0)
            return v or 0
        def _ss(fc):
            v = fc.get('start_seconds', fc.get('end_seconds', 0)) if isinstance(fc, dict) else getattr(fc, 'start_seconds', 0)
            return v or 0
        def _get(fc, k):
            return (fc.get(k, '') if isinstance(fc, dict) else getattr(fc, k, '')) or ''
        cut = self._cutoff
        frames = []
        for ep in self._eps:
            for fc in (getattr(ep, 'frame_captions', None) or []):
                # 修(2026-06-26): 帧过滤从 end<=cut 改为 start<cut —— 帧因2s取整 end 常略超
                # cutoff, 旧逻辑把最贴近问题时刻的关键帧丢掉(realtime 答案就在这帧)。
                if cut is None or _ss(fc) < cut:
                    frames.append(fc)
        if not frames:
            return "RECENT_CAPTIONS: (no frame captions before the question moment)"
        frames.sort(key=_es)
        last = _es(frames[-1])
        recent = [fc for fc in frames if _es(fc) >= last - seconds]   # 最后 seconds 秒全部帧, 不截断
        if max_frames and len(recent) > max_frames:
            recent = recent[-max_frames:]
        lines = [f"[{k+1}] ({_get(fc,'frame_time_span')}) {_get(fc,'caption')}" for k, fc in enumerate(recent)]
        out = (f"RECENT_CAPTIONS (the last ~{int(seconds)}s before the question moment, numbered "
               f"oldest->newest; the LAST one is CLOSEST to NOW and most reliable — if earlier frames "
               f"conflict with it due to changing viewpoint, TRUST THE LAST ONE; second-level visual detail):\n"
               + "\n".join(lines))
        # 附带这 10s 对应的 window-level 整体描述(建图时与帧 caption 同源, 给整体语境)
        wins = self._recent_window_descriptions(last - seconds, last)
        if wins:
            out += "\n\nWINDOW_DESCRIPTION (window-level summary of this recent ~10s segment):\n" + wins
        return out

    def _recent_window_descriptions(self, start_sec: float, end_sec: float) -> str:
        """取 [start_sec, end_sec] 覆盖的 window-level 描述(frame_captions.json 的 window_descriptions)。"""
        import os, json as _json
        wd = getattr(self.hg, 'working_dir', '') or ''
        fc_path = os.path.join(wd, 'frame_captions.json')
        if not os.path.exists(fc_path):
            return ""
        try:
            wins = _json.load(open(fc_path)).get('window_descriptions', []) or []
        except Exception:
            return ""
        lines = []
        for w in wins:
            ts = w.get('time_span', '') if isinstance(w, dict) else ''
            we = parse_frame_time_to_seconds(ts, 'end') if ts else None
            ws = parse_frame_time_to_seconds(ts, 'start') if ts else None
            if we is None:
                continue
            # 与最近窗口有重叠即纳入
            if we >= start_sec and (ws is None or ws <= end_sec):
                desc = w.get('description', '') if isinstance(w, dict) else str(w)
                lines.append(f"[{ts}] {desc}")
        return "\n".join(lines)

    def get_global_captions(self, max_chars: int = 4000) -> str:
        """realtime: 全局 minute 级窗口描述(= direct 的 GLOBAL_CAPTIONS, 读 working_dir/
        frame_captions.json 的 window_descriptions), cutoff 前的粗全局上下文。"""
        import os, json as _json
        wd = getattr(self.hg, 'working_dir', '') or ''
        fc_path = os.path.join(wd, 'frame_captions.json')
        if not os.path.exists(fc_path):
            return "GLOBAL_CAPTIONS: (none)"
        try:
            wins = _json.load(open(fc_path)).get('window_descriptions', []) or []
        except Exception:
            return "GLOBAL_CAPTIONS: (none)"
        cut = self._cutoff
        lines = []
        for w in wins:
            ts = w.get('time_span', '') if isinstance(w, dict) else ''
            # 修(2026-06-26): 按窗口 start 过滤(开始于问题前即保留), 避免末窗口因取整被丢。
            ws = parse_frame_time_to_seconds(ts, 'start') if ts else None
            if cut is not None and ws is not None and ws >= cut:
                continue
            desc = w.get('description', '') if isinstance(w, dict) else str(w)
            lines.append(f"[{ts}] {desc}")
        return ("GLOBAL_CAPTIONS (minute-level coarse summary of the whole video so far):\n"
                + "\n".join(lines))[:max_chars] if lines else "GLOBAL_CAPTIONS: (none)"

    async def count_events(self, query: str) -> str:
        """针对 Counting 题: 走正统 episode 级验证计数 (mmlifelong_count_episodic.episodic_count):
        抽 target_event + unit -> episode 检索 -> 逐 episode LLM 验证 occurs/次数 -> 数 verified episodes。
        比关键词捞 fact 准 (episode 级去重 + 结构化验证)。需 idx+llm。"""
        if self.idx is None or self.llm is None:
            return "(count_events unavailable: needs IndexedHypergraph + llm)"
        from hypervideo.mmlifelong_count_episodic import episodic_count
        r = await episodic_count(query, target_day=None, cross_day=True, indexed=self.idx,
                                 llm_cfg=self.llm, top_n_episodes=25, verify_mode='text',
                                 video_root='', user_id='', vlm_base_url='', vlm_model='')
        v = r.get('verified', []) or []
        lines = [f"  [{x.get('time_span','')}] x{x.get('occurrences_in_episode',1)}: {str(x.get('evidence',''))[:100]}"
                 for x in v[:30]]
        return (f"EPISODE-LEVEL COUNT for '{r.get('target_event', query)}': "
                f"suggested_answer={r.get('answer','')}, {len(v)} episode(s) verified.\n"
                + ("\n".join(lines) or "  (none)")
                + f"\n(reasoning: {str(r.get('reasoning',''))[:200]})")

    def get_relation_graph(self, entity_or_event: str, max_n: int = 40) -> str:
        """针对 Causal/StateChange/Entity: 某实体/事件相关的所有 fact, 按时间排 (时序链)。"""
        hg = self.hg.hypergraph_builder.hypergraph
        kws = [k.strip().lower() for k in re.split(r'[,\s]+', entity_or_event) if len(k.strip()) >= 3]
        scored = []
        for f in hg.facts.values():
            c = (getattr(f, 'content', '') or '').lower()
            ent = (getattr(f, 'entity_canonical_name', '') or '').lower()
            ov = sum(1 for k in kws if k in c or k in ent)
            if ov >= 1:
                scored.append((getattr(f, 'temporal', '') or '', getattr(f, 'content', '') or ''))
        scored.sort()
        lines = [f"  [{t}] {c[:150]}" for t, c in scored[:max_n]]
        return (f"RELATION/TIMELINE for '{entity_or_event}' ({len(scored)} facts, chronological):\n"
                + ("\n".join(lines) or "  (none)"))

    def build_topic_context(self) -> str:
        """day 等长视频专用底座: 只给 topic summary 骨架 (episode 太多塞不下)。"""
        hg = self.hg.hypergraph_builder.hypergraph
        lines = [f"This video has {len(hg.topics)} topics over {len(self._eps)} episodes."]
        for i, t in enumerate(hg.topics.values(), 1):
            title = getattr(t, 'title', '') or ''
            summ = (getattr(t, 'summary', '') or '')
            lines.append(f"[Topic {i}] {title}: {summ}")
        return "\n".join(lines)

    # ===== 检索工具 (query 分路) =====
    async def _retrieve(self, semantic_query: str, keywords: str, mode: str) -> str:
        bq = keywords if keywords else None
        result = await self.hg.retrieve(semantic_query, self.ts or None, mode=mode, bm25_query=bq)
        text = self.hg.format_retrieval_for_llm(result)
        if mode == "fact_only" and self.fact_with_parent:
            text += self._append_parent_episodes(result)
        return text

    async def search_fact_only(self, semantic_query: str, keywords: str = "") -> str:
        return await self._retrieve(semantic_query, keywords, "fact_only")

    async def search_episode_fact(self, semantic_query: str, keywords: str = "") -> str:
        return await self._retrieve(semantic_query, keywords, "episode_fact")

    async def search_hierarchical(self, semantic_query: str, keywords: str = "") -> str:
        return await self._retrieve(semantic_query, keywords, "hierarchical")

    # ===== P1 结构化点查: 读通道B(structured_perception_v2.jsonl) =====
    # 精确查"某物体/文本在哪、什么状态、什么时刻出现" —— 通道B的物体清单/OCR/原子事件
    # 比 caption/fact 的自然语言更精确(HLD过去物体位置、OJR物体关系、ATR属性、OCR文本)。
    # 流式安全: 只返回 window end <= cutoff 的记录(不看未来)。
    def _load_channel_b(self):
        if hasattr(self, "_cb_cache"):
            return self._cb_cache
        import os, json as _j
        wd = getattr(self.hg, "working_dir", None) or getattr(
            getattr(self.hg, "hypergraph_builder", None), "working_dir", "")
        recs = []
        for fn in ("structured_perception_v2.jsonl", "structured_perception.jsonl"):
            p = os.path.join(wd, fn) if wd else ""
            if p and os.path.isfile(p):
                for line in open(p, encoding="utf-8"):
                    try:
                        recs.append(_j.loads(line))
                    except Exception:
                        pass
                break
        self._cb_cache = recs
        return recs

    @staticmethod
    def _cb_end_sec(rec):
        ts = str(rec.get("time_span", ""))
        m = ts.replace("DAY", "").split("-")
        try:
            hms = m[-1].split(":")
            return int(hms[0]) * 3600 + int(hms[1]) * 60 + int(hms[2])
        except Exception:
            return 0.0

    def get_current_perception(self, last_sec: float = 12.0, max_lines: int = 40) -> str:
        """当下感知(SB s9 用): 返回 cutoff 前最后 last_sec 秒内通道B窗口的**全部**结构化内容
        (物体清单/屏幕文本/原子事件, 不按 keywords 过滤)。流式安全: 只看 cutoff 前。
        与 search_entities(过去点查)互补 —— 这是"问题时刻当下"的结构化增强。"""
        recs = self._load_channel_b()
        if not recs or self._cutoff is None:
            return ""
        lo = self._cutoff - last_sec
        out = []
        for rec in recs:
            end = self._cb_end_sec(rec)
            if end > self._cutoff or end < lo:
                continue
            ts = rec.get("time_span", "")
            for e in (rec.get("entities") or []):
                out.append(f"[{ts}] {e.get('count','')}x {e.get('name','')} [{e.get('attributes','')}] @{e.get('location','')}")
            for t_ in (rec.get("on_screen_text") or []):
                out.append(f"[{ts}] TEXT: {t_.get('text','')}")
            for ev in (rec.get("atomic_events") or []):
                out.append(f"[{ts}] EVENT: {ev.get('subject','')} {ev.get('action','')} {ev.get('object','')}")
        return "\n".join(out[:max_lines])

    def search_entities(self, keywords: str = "", semantic_query: str = "", top_k: int = 20) -> str:
        """P1点查通道B: 按keywords匹配物体/OCR/事件, 返回 [时刻] 物体(数量,属性,位置) / OCR / 事件。
        流式因果: 只返回 cutoff 前的窗口。keywords多词OR匹配。"""
        recs = self._load_channel_b()
        if not recs:
            return "search_entities: no channel-B (structured_perception) for this video."
        terms = [t.strip().lower() for t in (keywords or semantic_query).replace(",", " ").split() if t.strip()]
        out = []
        for rec in recs:
            end = self._cb_end_sec(rec)
            if self._cutoff is not None and end > self._cutoff:
                continue  # 不看未来
            ts = rec.get("time_span", "")
            for e in (rec.get("entities") or []):
                blob = f"{e.get('name','')} {e.get('attributes','')} {e.get('location','')}".lower()
                if not terms or any(t in blob for t in terms):
                    out.append(f"[{ts}] {e.get('count','')}x {e.get('name','')} [{e.get('attributes','')}] @{e.get('location','')}")
            for t_ in (rec.get("on_screen_text") or []):
                txt = str(t_.get("text", ""))
                if not terms or any(k in txt.lower() for k in terms):
                    out.append(f"[{ts}] TEXT: {txt}")
            for ev in (rec.get("atomic_events") or []):
                blob = f"{ev.get('subject','')} {ev.get('action','')} {ev.get('object','')}".lower()
                if terms and any(t in blob for t in terms):
                    out.append(f"[{ts}] EVENT: {ev.get('subject','')} {ev.get('action','')} {ev.get('object','')}")
        if not out:
            return f"search_entities('{keywords}'): no matching entity/text/event before the question moment."
        return "\n".join(out[:top_k])

    def search_captions(self, semantic_query: str, keywords: str = "", episode_idxs: Optional[List[int]] = None,
                        top_k: int = 12) -> str:
        """raw caption 现场关键词检索 (caption 太多不整段给)。
        episode_idxs: 限定在底座这些序号的 episode 内检索; None=全部 cutoff 前 episode。
        关键词来自 keywords (优先) 否则 semantic_query 分词。语义重排可后加。
        """
        cand_eps = ([self._eps[i-1] for i in episode_idxs if 1 <= i <= len(self._eps)]
                    if episode_idxs else self._eps)
        kws = [k.strip().lower() for k in re.split(r'[,\s]+', keywords or semantic_query) if len(k.strip()) >= 3]
        scored: List[Tuple[int, str, str]] = []
        for ep in cand_eps:
            for fc in (getattr(ep, 'frame_captions', None) or []):
                cap = (fc.get('caption', '') if isinstance(fc, dict) else '') or ''
                cl = cap.lower()
                sc = sum(cl.count(k) for k in kws)
                if sc > 0:
                    scored.append((sc, fc.get('frame_time_span', ''), cap))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return f"CAPTION SEARCH '{(keywords or semantic_query)[:50]}': (no matching raw captions)"
        lines = [f"  [{ts}] {cap[:200]}" for _, ts, cap in scored[:top_k]]
        return "CAPTION SEARCH (raw frame captions):\n" + "\n".join(lines)

    # ===== 取详情工具 (不检索) =====
    def get_recent_episodes(self, n: int = 5) -> str:
        """把原 NEARBY_EPISODES 做成按需工具: 返回最近(question 时刻前) N 个 episode 的
        summary + description, 明确标出是哪几个 episode。N 预设, 模型无需指定。"""
        eps = self._eps[-n:] if self._eps else []
        base = len(self._eps) - len(eps)
        if not eps:
            return "RECENT EPISODES: (no episodes before the question moment)"
        head = (f"RECENT EPISODES — the LAST {len(eps)} episode(s) "
                f"(#{base+1}..#{len(self._eps)}) before the question moment:")
        out = [head]
        for j, ep in enumerate(eps):
            idx = base + j + 1
            block = f"#{idx} [{getattr(ep,'time_span','')}] {getattr(ep,'subject','') or ''}"
            if getattr(ep, 'summary', ''):
                block += f"\n  summary: {ep.summary}"
            desc = getattr(ep, 'episode_description', '') or ''
            if desc:
                block += f"\n  description: {desc}"
            out.append(block)
        return "\n\n".join(out)

    def get_episode_description(self, episode_idxs: List[int]) -> str:
        """(旧, 按 idx 取, 实测易被模型选错; 保留备用)"""
        out = []
        for i in episode_idxs:
            if not (1 <= i <= len(self._eps)):
                continue
            ep = self._eps[i-1]
            desc = getattr(ep, 'episode_description', None) or getattr(ep, 'summary', '') or ''
            out.append(f"#{i} [{getattr(ep,'time_span','')}] {getattr(ep,'subject','')}\n  {desc}")
        return "EPISODE DETAILS:\n" + ("\n\n".join(out) or "(none)")

    # ===== fact 的 parent episode (fact_with_parent 时) =====
    def _append_parent_episodes(self, result, max_eps: int = 5) -> str:
        hg = self.hg.hypergraph_builder.hypergraph
        seen, lines = [], []
        for fid, _ in result.facts:
            f = hg.facts.get(fid)
            if not f:
                continue
            for eid in (getattr(f, 'episode_ids', None) or []):
                if eid in seen:
                    continue
                seen.append(eid)
                ep = hg.episodes.get(eid)
                if ep is None:
                    continue
                summ = getattr(ep, 'summary', '') or ''
                desc = getattr(ep, 'episode_description', '') or ''
                block = f"[{getattr(ep,'time_span','')}] {getattr(ep,'subject','')}"
                if summ:
                    block += f"\n  summary: {summ}"
                if desc:
                    block += f"\n  description: {desc}"
                lines.append(block)
                if len(lines) >= max_eps:
                    break
            if len(lines) >= max_eps:
                break
        return ("\n\n=== Parent Episodes (context of retrieved facts) ===\n" + "\n\n".join(lines)) if lines else ""
