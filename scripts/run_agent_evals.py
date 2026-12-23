"""Run the LangSmith evaluation of the Research and Critic Agents' decisions on synthetic evidence."""

from __future__ import annotations

import evals
from agent_eval_cases import CASES, run_case

DATASET_NAME = "tragent-agent-decisions-v12"


def _policy_evaluator(
    inputs: dict[str, object],
    outputs: dict[str, object],
    reference_outputs: dict[str, object],
) -> list[dict[str, object]]:
    del inputs
    names = [action["tool_name"] for action in outputs["actions"]]
    results: list[dict[str, object]] = [
        {
            "key": "valid_calls",
            "score": not outputs["invalid_calls"],
            "comment": "; ".join(outputs["invalid_calls"]) or None,
        },
        {
            "key": "tool_policy",
            "score": bool(names) and set(names) <= set(reference_outputs["allowed_tools"]),
            "comment": ", ".join(names),
        },
    ]
    if allowed := reference_outputs["allowed_verdicts"]:
        verdict = outputs["verdict"]
        results.append({"key": "verdict_policy", "score": verdict in allowed, "comment": verdict})
    if outcome := reference_outputs["outcome"]:
        results.append(
            {
                "key": "draft_policy",
                "score": outputs["outcome"] == outcome and bool(outputs["cited"]),
                "comment": f"{outputs['outcome']}, citing {len(outputs['cited'])}",
            }
        )
    return results


if __name__ == "__main__":
    raise SystemExit(evals.run(DATASET_NAME, CASES, run_case, _policy_evaluator))
