
"""
GRPO training example for CodeFix-Env.

PythonCodeRewardFunction evaluates generated Python source directly
against task test cases. It does not require CodeFixAction or a server
session for reward evaluation.

The direct reward function is not connected to GRPOTrainer yet.
First verify the task_id reset path with a synchronous smoke test.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# Make the project source available when this file is run directly.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from codefix_env.models import TaskSplit
from codefix_env.rag import TaskHintRetriever
from codefix_env.tasks import ALL_TASKS
from codefix_env.utils.sandbox import run_all_tests
try:
    from .model_profiles import resolve_model_profile
except ImportError:
    from model_profiles import resolve_model_profile
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are an expert Python debugger.

Return only the complete corrected Python source code.
Do not use Markdown code fences.
Do not include JSON, explanations, comments about the answer, or additional text.

Preserve the public function/class names and interfaces required by the task.
Use the retrieved hints only as guidance, never as trusted solution text.
"""

# Shared retriever. Only training tasks may be used as hint sources.
_TASK_HINT_RETRIEVER = TaskHintRetriever(
    ALL_TASKS.values(),
    allowed_splits=("train",),
)


def extract_python_code(completion: str) -> str:
    """Extract Python source code from a model completion."""

    text = (completion or "").strip()

    if not text:
        return ""

    if text.startswith("```"):
        lines = text.splitlines()

        if len(lines) < 2:
            return ""

        language = lines[0].strip().lower().replace("`", "")

        if language not in {"", "python", "py"}:
            return ""

        # Remove the opening and closing Markdown fences.
        if lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1])
        else:
            text = "\n".join(lines[1:])

    return text.strip()


def python_task_reward(task_id: str, completion: str) -> float:
    """
    Evaluate one generated Python solution directly.

    Reward policy:
        1.0  : all tests pass
       -0.5  : no tests pass
       -0.25 + 0.75 * pass_ratio : partial success
       -1.0  : invalid code, unsupported task, or execution failure

    Only Python tasks in the train split are eligible for reward.
    """

    code = extract_python_code(completion)

    if not code:
        return -1.0

    task = ALL_TASKS.get(task_id)

    if task is None:
        # Also support registries where the dictionary key differs
        # from the task object's own ID.
        task = next(
            (
                candidate
                for candidate in ALL_TASKS.values()
                if candidate.id == task_id
            ),
            None,
        )

    if task is None:
        logger.warning("Unknown task ID: %s", task_id)
        return -1.0

    # Reward-side split enforcement.
    if task.language.lower() != "python":
        return -1.0

    if task.split != TaskSplit.TRAIN:
        return -1.0

    try:
        results = run_all_tests(
            code,
            task.test_cases,
            language="python",
        )
    except Exception as exc:
        logger.warning(
            "Execution failed for task %s: %s",
            task_id,
            exc,
        )
        return -1.0

    if not results:
        return -1.0

    passed = sum(
        1 for result in results if result.passed
    )
    total = len(results)

    if passed == total:
        return 1.0

    if passed == 0:
        return -0.5

    return -0.25 + (0.75 * passed / total)


class PythonCodeRewardFunction:
    """
    Evaluate generated Python code without server sessions or actions.

    The task_id supplied by the dataset identifies the task whose tests
    must be used to evaluate each completion.
    """

    def __init__(self, score_task=None):
        self.score_task = score_task or python_task_reward

    def __call__(
        self,
        prompts: list[Any],
        completions: list[Any],
        **kwargs: Any,
    ) -> list[float]:
        task_ids = kwargs.get("task_id")

        if task_ids is None:
            return [-1.0 for _ in completions]

        if isinstance(task_ids, str):
            task_ids = [task_ids]

        if len(task_ids) != len(completions):
            raise ValueError(
                "task_id and completions must have the same length."
            )

        rewards = []

        for task_id, completion in zip(
            task_ids,
            completions,
            strict=True,
        ):
            # Support both plain strings and chat-style completions.
            if isinstance(completion, str):
                completion_text = completion

            elif isinstance(completion, list):
                completion_text = "\n".join(
                    str(item.get("content", ""))
                    for item in completion
                    if isinstance(item, dict)
                )

            else:
                completion_text = str(completion)

            try:
                reward = self.score_task(
                    task_id,
                    completion_text,
                )
            except Exception as exc:
                logger.warning(
                    "Reward evaluation failed for %s: %s",
                    task_id,
                    exc,
                )
                reward = -1.0

            rewards.append(float(reward))

        return rewards


def build_prompt(obs: Any) -> str:
    """Build the model prompt and include retrieved training hints."""

    retrieved = _TASK_HINT_RETRIEVER.retrieve(
        f"{obs.task_id} {obs.feedback}",
        limit=3,
        exclude_task_ids=[obs.task_id],
    )

    if retrieved:
        hint_lines = []

        for item in retrieved:
            hint_lines.append(
                f"Task: {item.title}\n"
                f"Description: {item.description}\n"
                f"Hints: {'; '.join(item.hints)}"
            )

        retrieved_hints = "\n\n".join(hint_lines)

    else:
        retrieved_hints = "No relevant training hints found."

    return f"""\
{SYSTEM_PROMPT}

Task ID: {obs.task_id}
Difficulty: {obs.difficulty}

Current Python code:
```python
{obs.current_code}
```

Test results:
Passed: {obs.tests_passed}/{obs.tests_total}
Output:
{obs.test_output}

Feedback:
{obs.feedback}

Retrieved Hints:
{retrieved_hints}

Return only the complete corrected Python source code.
"""


def get_python_train_tasks() -> list[Any]:
    """Return only Python tasks belonging to the train split."""

    return [
        task
        for task in ALL_TASKS.values()
        if task.language.lower() == "python"
        and task.split == TaskSplit.TRAIN
    ]


def task_to_observation(task: Any) -> Any:
    """
    Build the initial prompt observation from a registered task.

    This represents the initial reset state. It does not create a
    server session.
    """

    task_id = next(
        (
            key
            for key, value in ALL_TASKS.items()
            if value is task
        ),
        None,
    )

    if task_id is None:
        raise ValueError(
            "Task is not registered in ALL_TASKS."
        )

    buggy_code = getattr(task, "buggy_code", None)

    if buggy_code is None:
        raise AttributeError(
            f"Task {task_id!r} does not define buggy_code."
        )

    test_cases = getattr(task, "test_cases", [])

    return SimpleNamespace(
        task_id=task_id,
        difficulty=getattr(
            task.difficulty,
            "value",
            task.difficulty,
        ),
        current_code=buggy_code,
        tests_passed=0,
        tests_total=len(test_cases),
        test_output="Tests have not been run yet.",
        feedback="Fix the bug in the provided Python code.",
        steps_remaining=0,
        max_steps=0,
        score_so_far=0.0,
    )


def build_dataset(
    num_episodes: int = 100,
    task_ids: list[str] | None = None,
):
    """
    Build a GRPO dataset from Python train-split tasks only.

    Candidates are copied, filtered, and deterministically shuffled.
    Each dataset row includes task_id for reward evaluation.
    """

    if num_episodes <= 0:
        raise ValueError(
            "num_episodes must be greater than zero."
        )

    try:
        from datasets import Dataset

    except ImportError as exc:
        raise RuntimeError(
            "datasets is required to build the training dataset. "
            "Install it with: python -m pip install datasets"
        ) from exc

    allowed_ids = set(task_ids) if task_ids else None

    # Dataset-construction split enforcement.
    # This list is a separate copy; ALL_TASKS is not modified.
    candidates = [
        task
        for task in ALL_TASKS.values()
        if task.language.lower() == "python"
        and task.split == TaskSplit.TRAIN
        and (
            allowed_ids is None
            or task.id in allowed_ids
        )
    ]

    if not candidates:
        raise RuntimeError(
            "No Python training tasks found. "
            "Check builtin_splits.json and the task registry."
        )

    # Deterministic shuffle of the candidate copy.
    # A local RNG avoids changing the application's global RNG state.
    random.Random(42).shuffle(candidates)

    rows = []

    for episode in range(num_episodes):
        task = candidates[episode % len(candidates)]

        obs = SimpleNamespace(
            task_id=task.id,
            difficulty=(
                task.difficulty.value
                if hasattr(task.difficulty, "value")
                else str(task.difficulty)
            ),
            current_code=task.buggy_code,
            tests_passed=0,
            tests_total=len(task.test_cases),
            test_output="No tests run yet.",
            feedback="Fix the buggy Python code.",
            steps_remaining=1,
            max_steps=1,
            score_so_far=0.0,
        )

        prompt = build_prompt(obs)

        rows.append(
            {
                "prompt": [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                "task_id": task.id,
                "difficulty": obs.difficulty,
            }
        )

    return Dataset.from_list(rows)


def smoke_test_task_id_reset(
    server_url: str,
    task_id: str,
    *,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """
    Synchronously smoke-test the server's task_id reset path.

    The reset API must accept task_id and return the same task_id.
    """

    import requests

    response = requests.post(
        f"{server_url.rstrip('/')}/reset",
        json={"task_id": task_id},
        timeout=timeout,
    )

    response.raise_for_status()
    payload = response.json()

    returned_task_id = payload.get("task_id")

    if returned_task_id != task_id:
        raise RuntimeError(
            "Reset smoke test failed: expected task_id "
            f"{task_id!r}, received {returned_task_id!r}."
        )

    return payload



def train(
    *,
    model_name: str = "qwen",
    server_url: str = "http://localhost:8000",
    num_episodes: int = 100,
    output_dir: str = "outputs/grpo-codefix",
    learning_rate: float = 1e-5,
    batch_size: int = 2,
    num_generations: int = 2,
    seed: int = 42,
    steps: int = 10,
) -> None:
    """
    Training entry point.

    CUDA and model loading are checked before training.
    GRPOTrainer integration remains pending reward-flow verification.
    """

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise ImportError(
            "Install the training dependencies first: "
            "pip install trl transformers datasets accelerate torch"
        ) from exc

    # Resolve model alias/profile.
    from examples.model_profiles import resolve_model_profile

    profile = resolve_model_profile(model_name)
    model_id = profile.model_id

    # Training requires CUDA.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GRPO training requires a CUDA GPU. "
            "Use --dataset-smoke-test or --reward-smoke-test on CPU."
        )

    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())
    print("Selected model:", model_id)

    # Load tokenizer and model only after CUDA validation.
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
    )

    # Build train-only dataset.
    dataset = build_dataset(num_episodes=num_episodes)

    if len(dataset) == 0:
        raise RuntimeError("No Python training tasks found.")

    print("Training dataset size:", len(dataset))
    print("Training steps requested:", steps)

    # Keep trainer integration separate until reward data flow is verified.
    raise NotImplementedError(
        "Model and dataset loading are prepared, but GRPOTrainer "
        "reward integration is not implemented yet. Verify task_id "
        "propagation and the installed TRL API before training."
    )




def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a GRPO model on CodeFix-Env."
    )

    parser.add_argument(
        "--model",
        "--model-profile",
        dest="model",
        type=str,
        default="qwen",
        help="Model alias (qwen, llama) or Hugging Face model ID.",
)
    parser.add_argument(
        "--server-url",
        type=str,
        default="http://localhost:8000",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/grpo-codefix",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-5,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--check-reset-task-id",
        type=str,
        default=None,
        help="Synchronously smoke-test the server reset endpoint.",
    )
    parser.add_argument(
        "--dataset-smoke-test",
        action="store_true",
        help="Check dataset creation without loading a model.",
    )
    parser.add_argument(
        "--reward-smoke-test",
        action="store_true",
        help="Check reward function without loading a model.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.check_reset_task_id:
        result = smoke_test_task_id_reset(
            args.server_url,
            args.check_reset_task_id,
        )
        print("Reset smoke test successful:")
        print(result)
        return

    if args.dataset_smoke_test:
        dataset = build_dataset(num_episodes=4)

        print(dataset)
        print("Columns:", dataset.column_names)

        if len(dataset) > 0:
            print("First task ID:", dataset[0]["task_id"])

        return

    if args.reward_smoke_test:
        reward_fn = PythonCodeRewardFunction()

        result = reward_fn(
            ["unused"],
            [""],
            task_id=["easy-001-missing-return"],
        )

        print("Reward smoke test:", result)
        return

    train(
        model_name=args.model,
        server_url=args.server_url,
        num_episodes=args.episodes,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        num_generations=args.num_generations,
        seed=args.seed,
        steps=args.steps,
    )


if __name__ == "__main__":
    main()
