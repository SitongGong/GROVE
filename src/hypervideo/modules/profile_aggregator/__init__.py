"""ProfileAggregator module — long-term user preference profile.

Triggers on (B) periodic episode counts and (C1) preference keyword matches.
Read-only against the hypergraph; writes a separate profile.json per user.
"""

from .aggregator import ProfileAggregator
from .profile_store import ProfileStore
from .prompts import PROFILE_EXTRACT_PROMPT, PREFERENCE_KEYWORDS

__all__ = [
    "ProfileAggregator",
    "ProfileStore",
    "PROFILE_EXTRACT_PROMPT",
    "PREFERENCE_KEYWORDS",
]
