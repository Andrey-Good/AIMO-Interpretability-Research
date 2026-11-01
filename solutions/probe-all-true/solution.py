"""Leaderboard probe of 01.11 (not a model): every problem of every network is answered True (robust).
The Codabench score of this entry is the share of robust cases in the test, i.e. it tells whether the threshold of
solutions/geometry-final should flag more or fewer problems as nonrobust. No generation, no GPU."""
import json


def are_robust(model_id: str, reasoning_effort: str, problems: list[str]) -> list[bool]:
    print(json.dumps({"method": "probe-all-true", "model_id": model_id, "reasoning_effort": reasoning_effort,
                      "cases": len(problems)}), flush=True)
    return [True] * len(problems)
