from __future__ import annotations

import os

from .base import PoseProvider
from .heuristic import HeuristicPoseProvider
from .unipose import UniPoseProvider

DEFAULT_POSE_PROVIDER = os.getenv("KEYFRAME_STUDIO_POSE_PROVIDER", "unipose")

_PROVIDERS: dict[str, PoseProvider] = {
    "heuristic": HeuristicPoseProvider(),
    "unipose": UniPoseProvider(),
}


def get_pose_provider(name: str | None = None) -> PoseProvider:
    provider_name = (name or DEFAULT_POSE_PROVIDER).strip().lower()
    if provider_name not in _PROVIDERS:
        available = ", ".join(sorted(_PROVIDERS))
        raise ValueError(f"Unknown pose provider `{provider_name}`. Available providers: {available}.")
    return _PROVIDERS[provider_name]


def list_pose_providers() -> list[str]:
    return sorted(_PROVIDERS)
