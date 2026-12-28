"""Optional local classifier for routing failed input checks.

Recommendations are advisory. The model cannot change a gate verdict, run
a retry, publish data, or call an external service.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Literal, Optional, Tuple, Union

from datatrusted.contracts import ContractCheck
from datatrusted.preflight import InputCheck
from datatrusted.sources import SourceCheck

TriageAction = Literal["retry_source", "inspect_schema", "review_data"]
DecisionAction = Literal["no_action", "retry_source", "inspect_schema", "review_data"]

_ACTIONS = {"retry_source", "inspect_schema", "review_data"}
_COVERAGE_ISSUES = {"missing_expected_values", "too_few_rows", "source_fetch_failed"}
_REASONS = {
    "no_action": "The configured input checks passed.",
    "model_match": "The closest labeled examples agree on the next step.",
    "unfamiliar_issues": "At least one issue code was not seen in the labeled examples.",
    "weak_match": "No labeled example closely matches these issue codes.",
    "ambiguous_match": "The closest labeled examples disagree.",
    "retry_not_allowed": "Retry needs remaining budget, coverage-only failures, and explicit transient classification for failed fetches.",
}


@dataclass(frozen=True)
class DecisionExample:
    """A past or sample incident labeled with a useful next step."""

    issue_codes: Tuple[str, ...]
    action: TriageAction


@dataclass(frozen=True)
class InputDecision:
    """A recommendation separate from the original pass/fail verdict."""

    action: DecisionAction
    reason_code: str
    issue_codes: Tuple[str, ...]

    def to_dict(self) -> dict:
        """Return a JSON-ready local recommendation without sampled row values."""
        return {
            "action": self.action,
            "reason_code": self.reason_code,
            "reason": _REASONS[self.reason_code],
            "issue_codes": list(self.issue_codes),
        }


# Hand-labeled examples, not production data or a validated accuracy claim.
_STARTER_EXAMPLES = (
    DecisionExample(("missing_expected_values",), "retry_source"),
    DecisionExample(("too_few_rows",), "retry_source"),
    DecisionExample(("missing_expected_values", "too_few_rows"), "retry_source"),
    DecisionExample(("missing_column",), "inspect_schema"),
    DecisionExample(("duplicate_column_names",), "inspect_schema"),
    DecisionExample(("missing_column", "duplicate_column_names"), "inspect_schema"),
    DecisionExample(("missing_column", "validation_failed"), "inspect_schema"),
    DecisionExample(("validation_failed",), "review_data"),
    DecisionExample(("missing_expected_values", "validation_failed"), "review_data"),
    DecisionExample(("missing_expected_values", "missing_column"), "inspect_schema"),
    DecisionExample(("source_fetch_failed",), "retry_source"),
    DecisionExample(("source_fetch_failed", "too_few_rows"), "retry_source"),
    DecisionExample(("missing_receipt",), "review_data"),
    DecisionExample(("duplicate_receipt",), "review_data"),
    DecisionExample(("stale_receipt",), "review_data"),
    DecisionExample(("source_row_count_mismatch",), "review_data"),
    DecisionExample(("missing_source_column",), "inspect_schema"),
    DecisionExample(("ambiguous_source_column",), "inspect_schema"),
    DecisionExample(("hierarchical_column_names",), "inspect_schema"),

)


class DecisionModel:
    """Find the closest labeled incident by overlap of its issue codes.

    Pass confirmed examples from your own pipeline to replace the starter set.
    Similarity is Jaccard overlap, not a probability or an accuracy estimate.
    The classifier abstains to review when the pattern is novel, weak, or
    contested, and only suggests retry for coverage issues with explicit budget.
    """

    def __init__(self, examples: Optional[Iterable[DecisionExample]] = None) -> None:
        rows = _STARTER_EXAMPLES if examples is None else examples
        indexed = []
        known = set()
        for example in rows:
            if example.action not in _ACTIONS:
                raise ValueError(f"Unknown triage action: {example.action!r}")
            if isinstance(example.issue_codes, (str, bytes)):
                raise ValueError("Each example must contain at least one nonempty issue code.")
            snapshot = tuple(example.issue_codes)
            if not snapshot or any(not isinstance(code, str) or not code.strip() for code in snapshot):
                raise ValueError("Each example must contain at least one nonempty issue code.")
            codes = frozenset(snapshot)
            indexed.append((codes, example.action))
            known.update(codes)
        if not indexed:
            raise ValueError("At least one labeled decision example is required.")
        self._examples = tuple(indexed)
        self._known = frozenset(known)

    def recommend(
        self,
        result: Union[InputCheck, SourceCheck, ContractCheck],
        *,
        retries_remaining: int = 0,
        transient_fetch_failure: bool = False,
    ) -> InputDecision:
        """Suggest a bounded step; never alter the deterministic gate verdict.

        Use the combined contract result when validating both sources and input.
        A failed fetch may not be transient. Only set transient_fetch_failure
        when the trusted loader classifies the failed fetches as retryable.
        """
        if type(retries_remaining) is not int or retries_remaining < 0:
            raise ValueError("retries_remaining must be a nonnegative integer.")
        if type(transient_fetch_failure) is not bool:
            raise TypeError("transient_fetch_failure must be a bool.")
        if isinstance(result, ContractCheck):
            issues = (*result.sources.issues, *result.input.issues)
        elif isinstance(result, (InputCheck, SourceCheck)):
            issues = result.issues
        else:
            raise TypeError("Expected an InputCheck, SourceCheck or ContractCheck.")
        issue_set = frozenset(issue.code for issue in issues)
        issue_codes = tuple(sorted(issue_set))
        if result.passed:
            return InputDecision("no_action", "no_action", issue_codes)
        if issue_set - self._known:
            return InputDecision("review_data", "unfamiliar_issues", issue_codes)

        best = Fraction(0)
        actions = set()
        for example, action in self._examples:
            score = Fraction(len(issue_set & example), len(issue_set | example))
            if score > best:
                best = score
                actions = {action}
            elif score == best:
                actions.add(action)
        if best < Fraction(2, 3):
            return InputDecision("review_data", "weak_match", issue_codes)
        if len(actions) != 1:
            return InputDecision("review_data", "ambiguous_match", issue_codes)

        action = actions.pop()
        if action == "retry_source" and (
            retries_remaining == 0 or not issue_set.issubset(_COVERAGE_ISSUES)
            or ("source_fetch_failed" in issue_set and not transient_fetch_failure)
        ):
            return InputDecision("review_data", "retry_not_allowed", issue_codes)
        return InputDecision(action, "model_match", issue_codes)
