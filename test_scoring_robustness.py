"""Robustness tests for the fraud scoring rules.

These guard against the kind of bug that caused last quarter's losses:
a warning sign that quietly lowers a risk score instead of raising it.
"""

from itertools import product

import pytest

from risk_rules import label_risk, score_transaction


def make_tx(**overrides):
    """A clean, low-risk transaction. Tests change only what they need."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# ---------------------------------------------------------------------------
# Exact thresholds: each rule kicks in at the documented value, not one off.
# (field, value just below threshold, value at threshold, points at threshold)
# ---------------------------------------------------------------------------
THRESHOLDS = [
    ("device_risk_score", 39, 40, 10),
    ("device_risk_score", 69, 70, 25),
    ("amount_usd", 499.99, 500, 10),
    ("amount_usd", 999.99, 1000, 25),
    ("velocity_24h", 2, 3, 5),
    ("velocity_24h", 5, 6, 20),
    ("failed_logins_24h", 1, 2, 10),
    ("failed_logins_24h", 4, 5, 20),
    ("prior_chargebacks", 0, 1, 5),
    ("prior_chargebacks", 1, 2, 20),
    ("is_international", 0, 1, 15),
]


@pytest.mark.parametrize("field, below, at, points", THRESHOLDS)
def test_rule_threshold_is_exact(field, below, at, points):
    assert score_transaction(make_tx(**{field: at})) == points
    assert score_transaction(make_tx(**{field: below})) < points


# ---------------------------------------------------------------------------
# Direction: more of a warning sign must never lower the score.
# Checked across every combination of representative values, so a sign
# flip in any rule is caught no matter what the other fields are.
# ---------------------------------------------------------------------------
LEVELS = {
    "device_risk_score": [0, 39, 40, 69, 70, 100],
    "is_international": [0, 1],
    "amount_usd": [0, 499.99, 500, 999.99, 1000, 5000],
    "velocity_24h": [0, 2, 3, 5, 6, 20],
    "failed_logins_24h": [0, 1, 2, 4, 5, 20],
    "prior_chargebacks": [0, 1, 2, 5],
}
FIELDS = list(LEVELS)


def all_combinations():
    for values in product(*LEVELS.values()):
        yield dict(zip(FIELDS, values))


@pytest.mark.parametrize("field", FIELDS)
def test_more_of_a_warning_sign_never_lowers_score(field):
    levels = LEVELS[field]
    for tx in all_combinations():
        if tx[field] != levels[0]:
            continue  # start each walk from the lowest level of this field
        previous = score_transaction(tx)
        for higher in levels[1:]:
            current = score_transaction({**tx, field: higher})
            assert current >= previous, (
                f"Raising {field} to {higher} lowered the score "
                f"from {previous} to {current} for {tx}"
            )
            previous = current


@pytest.mark.parametrize("field", FIELDS)
def test_each_warning_sign_raises_score_on_a_clean_transaction(field):
    clean = make_tx(**{f: LEVELS[f][0] for f in FIELDS})
    riskiest = {**clean, field: LEVELS[field][-1]}
    assert score_transaction(riskiest) > score_transaction(clean)


def test_score_always_between_0_and_100():
    for tx in all_combinations():
        assert 0 <= score_transaction(tx) <= 100


def test_worst_case_transaction_is_capped_at_100():
    tx = {f: LEVELS[f][-1] for f in FIELDS}
    assert score_transaction(tx) == 100


def test_scoring_does_not_change_the_input():
    tx = make_tx(device_risk_score=90, is_international=1)
    original = dict(tx)
    score_transaction(tx)
    assert tx == original


def test_extra_fields_are_ignored():
    # Rows from the pipeline carry many other columns, e.g. customer name.
    tx = make_tx(customer_name="Test", merchant_category="grocery", is_vip="Y")
    assert score_transaction(tx) == 0


# ---------------------------------------------------------------------------
# Business scenarios fraud ops cares about.
# ---------------------------------------------------------------------------
def test_account_takeover_pattern_is_high_risk():
    # Risky device + many failed logins + rapid activity, even on a small purchase.
    tx = make_tx(device_risk_score=80, failed_logins_24h=6, velocity_24h=7, amount_usd=50)
    assert label_risk(score_transaction(tx)) == "high"


def test_international_high_velocity_is_at_least_medium():
    tx = make_tx(is_international=1, velocity_24h=6)
    assert label_risk(score_transaction(tx)) in {"medium", "high"}


def test_repeat_chargeback_account_on_risky_device_is_at_least_medium():
    tx = make_tx(prior_chargebacks=2, device_risk_score=75)
    assert label_risk(score_transaction(tx)) in {"medium", "high"}


def test_ordinary_domestic_purchase_is_low_risk():
    # Guards against false positives on everyday customers.
    tx = make_tx(device_risk_score=15, amount_usd=120, velocity_24h=1)
    assert label_risk(score_transaction(tx)) == "low"


def test_large_purchase_alone_is_not_high_risk():
    # A big spend by a clean customer should not be blocked on amount alone.
    tx = make_tx(amount_usd=2400)
    assert label_risk(score_transaction(tx)) != "high"


@pytest.mark.parametrize("score, label", [
    (0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high"),
])
def test_label_cutoffs(score, label):
    assert label_risk(score) == label
