"""Show why schema-valid data can still be unsafe input for an agent."""

import json
from pathlib import Path

import pandas as pd

from datatrusted import DecisionModel, Validator, audit, check_input


def main() -> None:
    expected = ("audio", "editorial", "marketing", "partnerships", "web")
    good = pd.DataFrame({
        "episode_id": range(1, 11),
        "source": [source for source in expected for _ in range(2)],
        "downloads": [0, 0, 25, 19, 170, 121, 12, 31, 2, 5],
    })
    partial = good[good["source"] != "web"].copy()
    zero = good.assign(downloads=0)
    rules = Validator().unique("episode_id").not_null("downloads").non_negative("downloads")

    model = DecisionModel()
    latest_accepted = None
    output = Path("agent-input-demo")
    output.mkdir(exist_ok=True)
    for name, candidate in [("complete", good), ("missing-source", partial), ("true-zero", zero)]:
        verdict = check_input(candidate, expected_values={"source": expected}, validator=rules)
        if verdict.passed:
            latest_accepted = candidate
        audit(candidate, validator=rules, check_leakage=False).to_html(str(output / f"{name}.html"))
        print(json.dumps({
            "batch": name,
            "retained_rows": len(latest_accepted) if latest_accepted is not None else 0,
            **verdict.to_dict(),
            "next_step": model.recommend(verdict, retries_remaining=1).to_dict(),
        }))


if __name__ == "__main__":
    main()
