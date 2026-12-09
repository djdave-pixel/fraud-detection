"""End-to-end tests: real data files through the full pipeline and report."""

import pandas as pd
import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results
from features import build_model_frame


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


@pytest.fixture(scope="module")
def scored(inputs):
    accounts, transactions, _ = inputs
    return score_transactions(transactions, accounts)


@pytest.fixture(scope="module")
def scored_with_fraud(scored, inputs):
    _, _, chargebacks = inputs
    return scored.merge(
        chargebacks[["transaction_id", "loss_amount_usd"]], on="transaction_id", how="left"
    ).assign(is_fraud=lambda df: df["loss_amount_usd"].notna())


# ---------------------------------------------------------------------------
# Data checks: the inputs the scoring depends on are complete and consistent.
# ---------------------------------------------------------------------------
def test_data_files_load(inputs):
    accounts, transactions, chargebacks = inputs
    assert len(accounts) > 0 and len(transactions) > 0 and len(chargebacks) > 0


def test_transaction_ids_are_unique(inputs):
    _, transactions, chargebacks = inputs
    assert transactions["transaction_id"].is_unique
    assert chargebacks["transaction_id"].is_unique


def test_every_transaction_has_a_known_account(inputs):
    # An unknown account would have no chargeback history and score too low.
    accounts, transactions, _ = inputs
    assert transactions["account_id"].isin(accounts["account_id"]).all()


def test_every_chargeback_matches_a_transaction(inputs):
    _, transactions, chargebacks = inputs
    assert chargebacks["transaction_id"].isin(transactions["transaction_id"]).all()


def test_chargeback_flag_agrees_with_chargeback_file(inputs):
    _, transactions, chargebacks = inputs
    in_file = transactions["transaction_id"].isin(chargebacks["transaction_id"]).astype(int)
    assert (in_file == transactions["chargeback_within_60d"]).all()


def test_international_flag_is_0_or_1(inputs):
    _, transactions, _ = inputs
    assert set(transactions["is_international"]) <= {0, 1}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known data issue: transactions 50006, 50008, 50014, 50015 are flagged "
        "international although the IP country matches the account country. "
        "Business definition of 'international' needs confirming."
    ),
)
def test_international_flag_matches_ip_country(inputs):
    accounts, transactions, _ = inputs
    merged = transactions.merge(accounts[["account_id", "country"]], on="account_id")
    expected = (merged["ip_country"] != merged["country"]).astype(int)
    assert (expected == merged["is_international"]).all()


# ---------------------------------------------------------------------------
# Pipeline checks.
# ---------------------------------------------------------------------------
def test_model_frame_keeps_one_row_per_transaction(inputs):
    accounts, transactions, _ = inputs
    frame = build_model_frame(transactions, accounts)
    assert len(frame) == len(transactions)
    assert frame["prior_chargebacks"].notna().all()


def test_every_transaction_gets_a_valid_score(scored):
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


# ---------------------------------------------------------------------------
# Business outcome checks on the real data: the regression guard for the
# bug where all confirmed fraud was labelled low risk.
# ---------------------------------------------------------------------------
def test_no_confirmed_fraud_is_labelled_low(scored_with_fraud):
    missed = scored_with_fraud[scored_with_fraud["is_fraud"] & (scored_with_fraud["risk_label"] == "low")]
    assert missed.empty, f"Fraud labelled low risk: {missed['transaction_id'].tolist()}"


def test_most_fraud_dollars_are_labelled_high(scored_with_fraud):
    fraud = scored_with_fraud[scored_with_fraud["is_fraud"]]
    high_share = fraud.loc[fraud["risk_label"] == "high", "loss_amount_usd"].sum() / fraud["loss_amount_usd"].sum()
    assert high_share >= 0.80


def test_high_risk_flags_are_mostly_real_fraud(scored_with_fraud):
    # Keeps false positives in check: reviewers' time goes to real fraud.
    high = scored_with_fraud[scored_with_fraud["risk_label"] == "high"]
    assert len(high) > 0
    assert high["is_fraud"].mean() >= 0.80


def test_fraud_scores_higher_than_legitimate_on_average(scored_with_fraud):
    by_group = scored_with_fraud.groupby("is_fraud")["risk_score"].mean()
    assert by_group[True] > by_group[False]


# ---------------------------------------------------------------------------
# Summary report checks.
# ---------------------------------------------------------------------------
def test_summary_totals_reconcile_with_inputs(scored, inputs):
    _, transactions, chargebacks = inputs
    summary = summarize_results(scored, chargebacks)
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == len(chargebacks)
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_summary_is_ordered_high_to_low(scored, inputs):
    _, _, chargebacks = inputs
    labels = list(summarize_results(scored, chargebacks)["risk_label"])
    order = ["high", "medium", "low"]
    assert labels == [label for label in order if label in labels]


def test_summary_with_no_chargebacks_shows_zero_loss():
    scored = pd.DataFrame({
        "transaction_id": [1, 2],
        "amount_usd": [10.0, 20.0],
        "risk_label": ["low", "high"],
    })
    no_chargebacks = pd.DataFrame({"transaction_id": [], "loss_amount_usd": []})
    summary = summarize_results(scored, no_chargebacks)
    assert (summary["chargebacks"] == 0).all()
    assert (summary["fraud_loss_usd"] == 0).all()
    assert (summary["chargeback_rate"] == 0).all()


def test_summary_ignores_chargebacks_for_unscored_transactions():
    scored = pd.DataFrame({
        "transaction_id": [1],
        "amount_usd": [10.0],
        "risk_label": ["medium"],
    })
    chargebacks = pd.DataFrame({"transaction_id": [1, 999], "loss_amount_usd": [10.0, 5000.0]})
    summary = summarize_results(scored, chargebacks)
    assert summary["chargebacks"].sum() == 1
    assert summary["fraud_loss_usd"].sum() == 10.0
