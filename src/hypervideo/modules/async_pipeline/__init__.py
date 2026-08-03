"""Async build pipeline (Plan A): caption producer and builder consumer overlap.

Caption call (Qwen-VL, ~10-30s I/O) and builder call (segmenter + when an
episode finalizes, topic/fact LLM calls) are decoupled via an asyncio.Queue.
The caption coroutine issues the next window's API call as soon as the
previous caption is enqueued, without waiting for the builder to finish
processing that window.

Public API: build_video_async(...). Drop-in replacement for the sync caption
+ process_window_caption_v2 loop in ovobench_hyper_processing.py.
"""

from .pipeline import build_video_async, AsyncPipelineStats
from .llm_timer import LLMTimer

__all__ = ["build_video_async", "AsyncPipelineStats", "LLMTimer"]
