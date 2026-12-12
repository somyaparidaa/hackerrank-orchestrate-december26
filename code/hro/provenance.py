"""Stable, machine-readable provenance for normalized evidence graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


EvidenceProvenance = Literal["client", "peer", "request", "brief"]


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    """One citation-ready reference to an original challenge source record."""

    source_id: str
    source_type: str
    provenance: EvidenceProvenance
    parent_ids: tuple[tuple[str, str], ...]
    published_on_raw: str | None
    effective_on_raw: str | None
    description: str

    @property
    def identity(self) -> tuple[str, str, tuple[tuple[str, str], ...]]:
        """Stable identity that keeps composite-source records distinct."""
        return (self.source_type, self.source_id, self.parent_ids)

    def to_dict(self) -> dict[str, object]:
        """Return deterministic JSON-ready reference content."""
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "provenance": self.provenance,
            "parent_ids": [
                {"type": parent_type, "id": parent_id}
                for parent_type, parent_id in self.parent_ids
            ],
            "published_on_raw": self.published_on_raw,
            "effective_on_raw": self.effective_on_raw,
            "description": self.description,
        }
