"""Entity ID module: lightweight cross-clip entity timeline via fact-level fields.

No visual perception model is used. We add an LLM-side add-on to the fact
extraction prompt that asks for four extra fields per fact:
  - entity_canonical_name
  - entity_state
  - entity_instance_signal
  - entity_lifecycle_marker

Then a pure-Python post-processor builds per-entity timelines, splitting
instances on (a) explicit "new_instance" signals, (b) irreversible state
reversions, and (c) lifecycle-end markers.
"""

from .prompts import ENTITY_AWARE_FACT_ADDON, augment_fact_prompt
from .entity_timeline import (
    build_entity_timelines,
    format_timeline_for_query,
    count_distinct_instances,
    list_entities_by_appearance_count,
    IRREVERSIBLE_STATE_GRAPHS,
)

__all__ = [
    "ENTITY_AWARE_FACT_ADDON",
    "augment_fact_prompt",
    "build_entity_timelines",
    "format_timeline_for_query",
    "count_distinct_instances",
    "list_entities_by_appearance_count",
    "IRREVERSIBLE_STATE_GRAPHS",
]
