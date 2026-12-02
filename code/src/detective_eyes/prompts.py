"""Prompt component registry with strict rendering and provenance gating.

Prompt components live as individual files under ``prompts/<version>/``. Each
file must start with a provenance header (YAML front matter) recording where
the text came from. Rendering uses Jinja2 ``StrictUndefined`` so a missing
variable is always an error, never silent empty text.

HARD RULE (MASTER_PROMPT.md): missing experimental prompt text must never be
invented. A registry whose version is not marked ``verified: true`` refuses
to serve prompts to non-fake providers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined

_FRONT_MATTER_DELIM = "---"


class PromptProvenanceError(RuntimeError):
    pass


@dataclass(frozen=True)
class PromptComponent:
    name: str
    text: str
    source: str
    verified: bool


class PromptRegistry:
    def __init__(self, version: str, components: dict[str, PromptComponent]) -> None:
        self.version = version
        self._components = components
        self._env = Environment(undefined=StrictUndefined, keep_trailing_newline=True)

    @classmethod
    def load(cls, prompts_dir: Path, version: str) -> PromptRegistry:
        vdir = prompts_dir / version
        if not vdir.is_dir():
            raise PromptProvenanceError(f"prompt version directory not found: {vdir}")
        components: dict[str, PromptComponent] = {}
        for path in sorted(vdir.glob("*.j2")) + sorted(vdir.glob("*.txt")):
            name = path.stem
            if name in components:
                raise PromptProvenanceError(
                    f"{vdir}: duplicate prompt component stem '{name}' "
                    "(one .j2 and one .txt?); component identity must be unambiguous"
                )
            front, body = _split_front_matter(path)
            verified = front.get("verified", False)
            if not isinstance(verified, bool):
                raise PromptProvenanceError(
                    f"{path}: 'verified' must be a YAML boolean, got {verified!r}"
                )
            components[name] = PromptComponent(
                name=name,
                text=body,
                source=str(front.get("source", "")),
                verified=verified,
            )
        if not components:
            raise PromptProvenanceError(f"no prompt components found under {vdir}")
        return cls(version=version, components=components)

    def names(self) -> list[str]:
        return sorted(self._components)

    def component(self, name: str) -> PromptComponent:
        try:
            return self._components[name]
        except KeyError as exc:
            raise PromptProvenanceError(
                f"prompt component '{name}' not found in version {self.version}"
            ) from exc

    def render(self, name: str, *, allow_unverified: bool, **variables: object) -> str:
        """Render a component. ``allow_unverified`` may be True only for the
        fake provider / tests; real runs must pass False."""
        comp = self.component(name)
        if not comp.verified and not allow_unverified:
            raise PromptProvenanceError(
                f"prompt component '{name}' (version {self.version}) is not verified; "
                "real-provider runs are blocked (MASTER_PROMPT.md: never invent prompts)"
            )
        template = self._env.from_string(comp.text)
        return template.render(**variables)


def _split_front_matter(path: Path) -> tuple[dict[str, object], str]:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines(keepends=True)
    if not lines or lines[0].strip() != _FRONT_MATTER_DELIM:
        raise PromptProvenanceError(
            f"{path}: missing provenance front matter (--- yaml --- block required)"
        )
    for idx in range(1, len(lines)):
        if lines[idx].strip() == _FRONT_MATTER_DELIM:
            front_raw = "".join(lines[1:idx])
            body = "".join(lines[idx + 1 :])
            front = yaml.safe_load(front_raw) or {}
            if not isinstance(front, dict):
                raise PromptProvenanceError(f"{path}: front matter must be a mapping")
            if "source" not in front:
                raise PromptProvenanceError(f"{path}: front matter must declare 'source'")
            return front, body
    raise PromptProvenanceError(f"{path}: unterminated front matter")
