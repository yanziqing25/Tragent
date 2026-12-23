"""What the LangSmith evaluations share: a Dataset kept equal to its checked-in cases, and a run of
every case with the configured model."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

from langchain_core.language_models import BaseChatModel
from langsmith import Client

from tragent.config import load_settings
from tragent.research.llm import build_llm

# One run cannot tell a stable answer from a lucky one.
REPETITIONS = 3

type Fields = dict[str, object]


class EvalCase(Protocol):
    @property
    def case_id(self) -> str: ...

    def inputs(self) -> Fields: ...

    def reference_outputs(self) -> Fields: ...


def run(
    dataset_name: str,
    cases: Sequence[EvalCase],
    run_case: Callable[[Mapping[str, object], BaseChatModel], Fields],
    evaluator: Callable[[Fields, Fields, Fields], Fields | list[Fields]],
) -> int:
    """Run the cases, print every failure, and return the exit status: 0 when all of them passed."""

    logging.getLogger("langsmith").setLevel(logging.CRITICAL)
    settings = load_settings()
    client = Client(api_key=settings.langsmith_api_key.get_secret_value())
    try:
        _sync(client, dataset_name, cases)
        model = build_llm(settings)
        results = client.evaluate(
            lambda inputs: run_case(inputs, model),
            data=dataset_name,
            evaluators=[evaluator],
            experiment_prefix=dataset_name,
            metadata={"model": settings.llm_model},
            num_repetitions=REPETITIONS,
            max_concurrency=8,
            error_handling="log",
        )
        rows = list(results)
    finally:
        client.close()
    passed = dict.fromkeys((case.case_id for case in cases), 0)
    for row in rows:
        case_id = row["example"].inputs["case_id"]
        scores = row["evaluation_results"]["results"]
        failures = [
            f"{score.key} ({score.comment})" if score.comment else score.key
            for score in scores
            if score.score is not True
        ]
        if row["run"].error or not scores:
            failures.append(row["run"].error or "no scores")
        if failures:
            print(f"Failed {case_id}: {'; '.join(failures)}")
        else:
            passed[case_id] += 1
    expected = REPETITIONS * len(cases)
    print(f"{dataset_name}: {sum(passed.values())}/{expected} runs passed.")
    for case_id, runs in passed.items():
        print(f"  {runs}/{REPETITIONS}  {case_id}")
    print(f"Experiment: {results.url}")
    return 0 if sum(passed.values()) == expected else 1


def _sync(client: Client, dataset_name: str, cases: Sequence[EvalCase]) -> None:
    """Create the Dataset's missing examples; refuse one that differs from the checked-in cases."""

    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        dataset = client.create_dataset(dataset_name)
    missing = {case.case_id: case for case in cases}
    for example in client.list_examples(dataset_id=dataset.id):
        case = missing.pop(example.inputs["case_id"], None)
        if (
            case is None
            or example.inputs != case.inputs()
            or example.outputs != case.reference_outputs()
        ):
            raise SystemExit(
                f"LangSmith example {example.inputs['case_id']} differs from the checked-in cases; "
                "no remote data was changed."
            )
    if missing:
        namespace = uuid5(NAMESPACE_URL, dataset_name)
        client.create_examples(
            dataset_id=dataset.id,
            examples=[
                {
                    "id": uuid5(namespace, case.case_id),
                    "inputs": case.inputs(),
                    "outputs": case.reference_outputs(),
                }
                for case in missing.values()
            ],
        )
