"""
datatrusted — A trust layer for tabular data.

Quick start::

    import pandas as pd
    from datatrusted import audit, compare_splits, check_join, Validator

    df = pd.read_csv("data.csv")

    # Full dataset audit
    report = audit(df, target="label", id_columns=["id"])
    print(report.score)
    report.to_html("report.html")

    # Custom validation rules
    result = (
        Validator()
        .not_null("email")
        .unique("user_id")
        .in_range("age", 0, 120)
        .validate(df)
    )

    # Train/test drift
    drift = compare_splits(train_df, test_df)

    # Join integrity
    join_report = check_join(orders, customers, on="customer_id")
"""

from datatrusted.audit import audit
from datatrusted.contracts import ContractCheck, DataContract
from datatrusted.decisions import DecisionExample, DecisionModel, InputDecision
from datatrusted.drift import compare_splits
from datatrusted.events import validation_event
from datatrusted.freshness import FreshnessCheck, FreshnessIssue, check_freshness
from datatrusted.joins import check_join
from datatrusted.models import (
    DriftReport,
    DuplicateInfo,
    JoinReport,
    LeakageHint,
    MissingInfo,
    OutlierInfo,
    RuleViolation,
    SchemaIssue,
    SchemaReport,
    TargetInfo,
    ValidationResult,
)
from datatrusted.preflight import InputCheck, InputIssue, check_input
from datatrusted.report import AuditReport
from datatrusted.rules import (
    AllowedValuesRule,
    DateNotInFutureRule,
    NonNegativeRule,
    NotNullRule,
    NumericRangeRule,
    Rule,
    UniqueRule,
    Validator,
)

from datatrusted.sources import SourceCheck, SourceIssue, SourceReceipt, check_sources

__version__ = "0.2.0"
__author__ = "datatrusted contributors"

__all__ = [
    # Main API
    "audit",
    "compare_splits",
    "check_join",
    "check_input",
    "check_sources",
    "check_freshness",
    "validation_event",
    "DataContract",
    "DecisionModel",
    "DecisionExample",
    "InputDecision",
    "Validator",
    # Report objects
    "AuditReport",
    "DriftReport",
    "JoinReport",
    "InputCheck",
    "ContractCheck",
    "FreshnessCheck",
    "FreshnessIssue",
    "InputIssue",
    "SourceCheck",
    "SourceIssue",
    "SourceReceipt",
    "ValidationResult",
    # Data models
    "RuleViolation",
    "SchemaIssue",
    "SchemaReport",
    "MissingInfo",
    "DuplicateInfo",
    "OutlierInfo",
    "TargetInfo",
    "LeakageHint",
    # Rule classes (for custom rules)
    "Rule",
    "NotNullRule",
    "UniqueRule",
    "NumericRangeRule",
    "NonNegativeRule",
    "DateNotInFutureRule",
    "AllowedValuesRule",
    # Version
    "__version__",
]
