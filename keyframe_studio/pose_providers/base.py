from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..models import ProjectBundle


@dataclass(slots=True)
class PoseProviderResult:
    bundle: ProjectBundle
    actor_id: str
    provider: str
    preset: str
    summary: str
    matched_tokens: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class PoseProvider(Protocol):
    name: str

    def generate(self, bundle: ProjectBundle, prompt: str, actor_id: str | None = None) -> PoseProviderResult: ...

    def refine(self, bundle: ProjectBundle, prompt: str, actor_id: str | None = None) -> PoseProviderResult: ...
