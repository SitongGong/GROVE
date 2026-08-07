"""简单的耗时统计工具，同步 + 异步都可用。

用法:
    from hypervideo.extractors.timing_utils import timed, atimed, log_timing_summary

    with timed("vlm_caption"):
        ...

    async with atimed("boundary_llm"):
        ...

    # 处理完若干 window 后
    log_timing_summary()
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from contextlib import contextmanager, asynccontextmanager
from dataclasses import dataclass
from typing import Dict

logger = logging.getLogger(__name__)


@dataclass
class StepStats:
    count: int = 0
    total_ms: float = 0.0
    min_ms: float = float("inf")
    max_ms: float = 0.0

    def record(self, ms: float) -> None:
        self.count += 1
        self.total_ms += ms
        self.min_ms = min(self.min_ms, ms)
        self.max_ms = max(self.max_ms, ms)

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.count if self.count else 0.0


_STATS: Dict[str, StepStats] = defaultdict(StepStats)


def reset_timing() -> None:
    """清空所有计时数据（通常在新视频开始处理前调用）。"""
    _STATS.clear()


def record_ms(step_name: str, ms: float) -> None:
    """手动记录一次耗时。"""
    _STATS[step_name].record(ms)


@contextmanager
def timed(step_name: str):
    """同步 context manager：``with timed('vlm_caption'): ...``"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _STATS[step_name].record(dt_ms)


@asynccontextmanager
async def atimed(step_name: str):
    """异步 context manager：``async with atimed('boundary_llm'): ...``"""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        _STATS[step_name].record(dt_ms)


def get_timing_stats() -> Dict[str, Dict[str, float]]:
    """返回每个步骤的统计（dict 便于序列化）。"""
    return {
        name: {
            "count": s.count,
            "total_s": round(s.total_ms / 1000, 3),
            "avg_ms": round(s.avg_ms, 1),
            "min_ms": round(s.min_ms if s.count else 0.0, 1),
            "max_ms": round(s.max_ms, 1),
        }
        for name, s in _STATS.items()
    }


def format_timing_table() -> str:
    """人类可读的汇总表格。"""
    stats = get_timing_stats()
    if not stats:
        return "(no timing data)"
    rows = sorted(stats.items(), key=lambda kv: -kv[1]["total_s"])

    header = f"{'Step':<32s} {'Calls':>7s} {'Total(s)':>10s} {'Avg(ms)':>10s} {'Min(ms)':>10s} {'Max(ms)':>10s}"
    lines = [header, "-" * len(header)]
    for name, s in rows:
        lines.append(
            f"{name:<32s} {s['count']:>7d} {s['total_s']:>10.2f} "
            f"{s['avg_ms']:>10.1f} {s['min_ms']:>10.1f} {s['max_ms']:>10.1f}"
        )

    total_s = sum(s["total_s"] for s in stats.values())
    lines.append("-" * len(header))
    lines.append(f"{'TOTAL':<32s} {'':>7s} {total_s:>10.2f}")
    return "\n".join(lines)


def log_timing_summary(prefix: str = "") -> None:
    """打印一条汇总日志。prefix 可以加 video id 等标识。"""
    title = f"=== Timing Summary {prefix} ==="
    logger.info(title + "\n" + format_timing_table())
