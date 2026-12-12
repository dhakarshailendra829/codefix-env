"""
Task Registry — Central access point for all CodeFix tasks.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable
from codefix_env.tasks.cpp.easy import CPP_EASY_TASKS
from pydantic import ValidationError

from codefix_env.models import Difficulty, Task, TaskSplit
from codefix_env.tasks.cpp.easy import CPP_EASY_TASKS
from codefix_env.tasks.easy import EASY_TASKS
from codefix_env.tasks.hard import HARD_TASKS
from codefix_env.tasks.medium import MEDIUM_TASKS


REPO_ROOT = Path(__file__).resolve().parents[3]
BUILTIN_SPLITS_PATH = REPO_ROOT / "tasks" / "builtin_splits.json"
IMPORTED_TASKS_DIR = REPO_ROOT / "tasks" / "imported"

_REQUIRED_JSONL_FIELDS = {
    "id",
    "title",
    "description",
    "buggy_code",
    "solution_code",
    "test_cases",
    "difficulty",
    "bug_category",
    "language",
    "source",
    "source_url",
    "license_id",
    "split",
    "hints",
}


def _assign_builtin_splits(tasks: list[Task]) -> list[Task]:
    """Apply the checked-in split manifest to built-in tasks."""
    if not BUILTIN_SPLITS_PATH.is_file():
        raise FileNotFoundError(
            f"Built-in split manifest not found: {BUILTIN_SPLITS_PATH}"
        )

    try:
        with BUILTIN_SPLITS_PATH.open("r", encoding="utf-8-sig") as file:
            split_map = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in built-in split manifest: {BUILTIN_SPLITS_PATH}"
        ) from exc

    if not isinstance(split_map, dict):
        raise ValueError("Built-in split manifest must be a JSON object")

    task_ids = {task.id for task in tasks}
    manifest_ids = set(split_map)
    missing = sorted(task_ids - manifest_ids)
    unknown = sorted(manifest_ids - task_ids)

    if missing or unknown:
        raise ValueError(
            "Built-in split manifest does not match the built-in registry: "
            f"missing={missing}, unknown={unknown}"
        )

    assigned: list[Task] = []
    for task in tasks:
        raw_split = split_map[task.id]
        try:
            split = TaskSplit(raw_split)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Invalid split for built-in task {task.id!r}: {raw_split!r}"
            ) from exc

        if split == TaskSplit.UNASSIGNED:
            raise ValueError(f"Built-in task {task.id!r} cannot be unassigned")

        assigned.append(task.model_copy(update={"split": split}))

    return assigned


def _normalize_code(code: str) -> str:
    """Normalize line endings and trailing whitespace while preserving indentation."""
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in code.splitlines()).strip()


# Keep the raw list for validating the split manifest and duplicate IDs.
_BUILTIN_TASKS_RAW = EASY_TASKS + MEDIUM_TASKS + HARD_TASKS + CPP_EASY_TASKS

_raw_builtin_ids = [task.id for task in _BUILTIN_TASKS_RAW]
if len(_raw_builtin_ids) != len(set(_raw_builtin_ids)):
    raise ValueError("Duplicate task IDs found in built-in task definitions")

BUILTIN_TASKS: list[Task] = _assign_builtin_splits(_BUILTIN_TASKS_RAW)


def load_imported_tasks(
    directory: Path,
    existing_tasks: Iterable[Task] = (),
) -> list[Task]:
    """Load JSONL tasks and check required metadata and duplicates.

    This does not execute task tests. Use scripts/validate_tasks.py for
    execution-based validation of buggy and reference solution code.
    """
    if not directory.exists():
        return []

    if not directory.is_dir():
        raise ValueError(f"Imported task path is not a directory: {directory}")

    tasks: list[Task] = []
    existing = list(existing_tasks)
    seen_ids = {task.id for task in existing}
    seen_pairs = {
        (
            task.language.lower(),
            _normalize_code(task.buggy_code),
            _normalize_code(task.solution_code),
        )
        for task in existing
    }

    for jsonl_path in sorted(directory.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8-sig") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                location = f"{jsonl_path}:{line_number}"

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{location}: invalid JSON: {exc}") from exc

                if not isinstance(record, dict):
                    raise ValueError(f"{location}: each JSONL row must be an object")

                missing = sorted(_REQUIRED_JSONL_FIELDS - record.keys())
                if missing:
                    raise ValueError(
                        f"{location}: missing required fields: {', '.join(missing)}"
                    )

                try:
                    task = Task.model_validate(record)
                except ValidationError as exc:
                    raise ValueError(f"{location}: invalid task data: {exc}") from exc

                if task.id in seen_ids:
                    raise ValueError(f"{location}: duplicate task ID {task.id!r}")
                seen_ids.add(task.id)

                if not task.test_cases:
                    raise ValueError(f"{location}: task must contain at least one test")

                if task.split == TaskSplit.UNASSIGNED:
                    raise ValueError(
                        f"{location}: imported task must have an assigned split"
                    )

                source = task.source.strip().lower()
                is_hand_authored = source in {"hand-authored", "hand_authored"}
                if not is_hand_authored:
                    if not (task.source_url or "").strip():
                        raise ValueError(
                            f"{location}: externally sourced task requires source_url"
                        )
                    if not (task.license_id or "").strip():
                        raise ValueError(
                            f"{location}: externally sourced task requires license_id"
                        )

                pair = (
                    task.language.lower(),
                    _normalize_code(task.buggy_code),
                    _normalize_code(task.solution_code),
                )
                if pair in seen_pairs:
                    raise ValueError(f"{location}: duplicate normalized code pair")
                seen_pairs.add(pair)

                tasks.append(task)

    return tasks


IMPORTED_TASKS: list[Task] = load_imported_tasks(
    IMPORTED_TASKS_DIR,
    existing_tasks=BUILTIN_TASKS,
)

_ALL_TASKS = BUILTIN_TASKS + IMPORTED_TASKS

_all_task_ids = [task.id for task in _ALL_TASKS]
if len(_all_task_ids) != len(set(_all_task_ids)):
    raise ValueError("Duplicate task IDs found while building the task registry")

ALL_TASKS: dict[str, Task] = {task.id: task for task in _ALL_TASKS}

TASKS_BY_DIFFICULTY: dict[Difficulty, list[Task]] = {
    difficulty: [
        task for task in ALL_TASKS.values() if task.difficulty == difficulty
    ]
    for difficulty in Difficulty
}


def load_task(task_id: str) -> Task:
    """Load a task by its exact ID."""
    try:
        return ALL_TASKS[task_id]
    except KeyError as exc:
        raise KeyError(
            f"Task {task_id!r} not found. Use list_tasks() to see available tasks."
        ) from exc


def random_task(
    difficulty: Difficulty | None = None,
    exclude: list[str] | None = None,
) -> Task:
    """Return a random task, optionally filtered by difficulty and exclusions."""
    pool = list(ALL_TASKS.values())

    if difficulty is not None:
        requested = (
            difficulty.value
            if hasattr(difficulty, "value")
            else str(difficulty)
        )
        pool = [
            task
            for task in pool
            if (
                task.difficulty.value
                if hasattr(task.difficulty, "value")
                else str(task.difficulty)
            ) == requested
        ]

    if exclude:
        excluded_ids = set(exclude)
        pool = [task for task in pool if task.id not in excluded_ids]

    if not pool:
        raise ValueError("No tasks available after applying filters.")

    return random.choice(pool)
def list_tasks(difficulty: Difficulty | None = None) -> list[Task]:
    """List all tasks, optionally filtered by difficulty."""
    if difficulty is not None:
        return TASKS_BY_DIFFICULTY.get(difficulty, [])
    return list(ALL_TASKS.values())


def task_count() -> dict[str, int]:
    """Return task counts by difficulty and overall."""
    counts = {
        difficulty.value: len(TASKS_BY_DIFFICULTY[difficulty])
        for difficulty in Difficulty
    }
    counts["total"] = len(ALL_TASKS)
    return counts


__all__ = [
    "ALL_TASKS",
    "BUILTIN_TASKS",
    "BUILTIN_SPLITS_PATH",
    "IMPORTED_TASKS",
    "IMPORTED_TASKS_DIR",
    "EASY_TASKS",
    "MEDIUM_TASKS",
    "HARD_TASKS",
    "load_imported_tasks",
    "load_task",
    "random_task",
    "list_tasks",
    "task_count",
]