"""Rule-based violation detection for missing PPE."""

from __future__ import annotations

from dataclasses import dataclass

from core.detector import PersonWithPPE


@dataclass
class Violation:
    """A single PPE compliance violation for one person."""

    person_bbox: tuple[int, int, int, int]
    missing_ppe: list[str]
    person_confidence: float


class DecisionEngine:
    """Checks detected PPE against required items for the zone."""

    PPE_LABELS_RU = {
        "helmet": "каска",
        "vest": "жилет",
        "mask": "маска",
        "gloves": "перчатки",
        "safety_shoes": "защитная обувь",
    }

    def __init__(self, required_ppe: list[str] | None = None) -> None:
        self.required_ppe = required_ppe or ["helmet", "vest"]

    def set_required_ppe(self, required: list[str]) -> None:
        self.required_ppe = list(required)

    def evaluate(self, people: list[PersonWithPPE]) -> list[Violation]:
        """
        Return violations for persons missing any required PPE item.
        """
        violations: list[Violation] = []
        required_set = set(self.required_ppe)

        for person in people:
            found_set = set(person.ppe_found)
            missing = sorted(required_set - found_set)
            if missing:
                violations.append(
                    Violation(
                        person_bbox=person.bbox,
                        missing_ppe=missing,
                        person_confidence=person.confidence,
                    )
                )
        return violations

    @staticmethod
    def format_missing_ru(missing: list[str]) -> str:
        labels = [
            DecisionEngine.PPE_LABELS_RU.get(m, m) for m in missing
        ]
        return ", ".join(labels)
