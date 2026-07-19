"""Deterministic collection plans for LIBERO critic data."""

from __future__ import annotations

from dataclasses import dataclass


SUCCESS_SIGMAS = (0.0, 0.01, 0.03)
FAILURE_SIGMAS = (0.0, 0.01, 0.03, 0.03, 0.05, 0.05)


@dataclass(frozen=True)
class CollectionItem:
    state_id: int
    repeat_id: int
    sigma: float
    expected_base_success: bool

    @property
    def key(self) -> str:
        sigma = f"{self.sigma:.3f}".replace(".", "p")
        return f"state_{self.state_id:02d}_repeat_{self.repeat_id:02d}_sigma_{sigma}"


@dataclass(frozen=True)
class SuiteCollectionItem:
    task_id: int
    state_id: int
    repeat_id: int = 0

    @property
    def key(self) -> str:
        return (
            f"task_{self.task_id:02d}_state_{self.state_id:02d}_"
            f"repeat_{self.repeat_id:02d}"
        )


def parse_states(specification: str) -> list[int]:
    output: list[int] = []
    for part in specification.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = (int(value) for value in part.split("-", 1))
            output.extend(range(start, end + 1))
        else:
            output.append(int(part))
    return sorted(set(output))


def make_plan(states: list[int], failure_states: set[int]) -> list[CollectionItem]:
    plan = []
    for state_id in states:
        expected_success = state_id not in failure_states
        sigmas = SUCCESS_SIGMAS if expected_success else FAILURE_SIGMAS
        plan.extend(
            CollectionItem(state_id, repeat_id, sigma, expected_success)
            for repeat_id, sigma in enumerate(sigmas)
        )
    return plan


def make_suite_plan(
    task_ids: list[int], states: list[int], *, repeats: int = 1
) -> list[SuiteCollectionItem]:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    return [
        SuiteCollectionItem(task_id, state_id, repeat_id)
        for task_id in sorted(set(task_ids))
        for state_id in sorted(set(states))
        for repeat_id in range(repeats)
    ]
