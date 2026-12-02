"""Exact source-map transitions for the W-only cache gate (forward compatibility)."""

from .storage import object_hash


# Each pair fingerprints the entire sorted filename-to-SHA256 dictionary.
_CACHE_GATE_TRANSITIONS = {
    # Standard search
    ("2468c7e47695f3df367831e2a81eef239194238f1564d10ce0bd8bf9c8973828",
     "3818c5178c9af47ac4023592792090cc7ac779aacff30d0a5afc96cbdf9151b6"),
    # Staged search at ed2a57dd
    ("5b6de38a9365e641f6f173bb3568291c185785a0179a786181015770eab478e3",
     "6cd403f4305a398f2540747afb6ddb8b0df8cd86e988ee6d513d9e5d93f9ac90"),
    # Formal staged P0 search
    ("9a2c7e5f6a1f4eafe5d17eda665ec1498c79a76f17d7b2eaf140f6932aa42c3d",
     "6cd403f4305a398f2540747afb6ddb8b0df8cd86e988ee6d513d9e5d93f9ac90"),
    # Validation capture before the run.py compatibility edit
    ("c23f28de7e3c156b309254161d379729f44ab3e29819f1abcc5420a5eee866b9",
     "9d958986851a9c9b3f68d19fac5bece3151423e470746aa51283b714b5f53d9c"),
}


def compatible_sources(recorded, current):
    if not isinstance(recorded, dict) or recorded.keys() != current.keys():
        return False
    return recorded == current or (object_hash(recorded), object_hash(current)) in _CACHE_GATE_TRANSITIONS
