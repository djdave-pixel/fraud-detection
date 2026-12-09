from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


import pandas as pd

from analyze_fraud import summarize_results


def _baseline_tx(**overrides):
    """A low-risk transaction; tests change one field at a time."""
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


def test_baseline_transaction_is_low_risk():
    assert score_transaction(_baseline_tx()) == 0


def test_high_device_risk_adds_risk():
    assert score_transaction(_baseline_tx(device_risk_score=85)) == 25
    assert score_transaction(_baseline_tx(device_risk_score=50)) == 10


def test_international_adds_risk():
    assert score_transaction(_baseline_tx(is_international=1)) == 15


def test_high_velocity_adds_risk():
    assert score_transaction(_baseline_tx(velocity_24h=8)) == 20
    assert score_transaction(_baseline_tx(velocity_24h=4)) == 5


def test_prior_chargebacks_add_risk():
    assert score_transaction(_baseline_tx(prior_chargebacks=2)) == 20
    assert score_transaction(_baseline_tx(prior_chargebacks=1)) == 5


def test_typical_fraud_pattern_is_high_risk():
    # Mirrors confirmed fraud: risky device, international, rapid-fire, failed logins.
    tx = _baseline_tx(
        device_risk_score=81,
        is_international=1,
        amount_usd=1250,
        velocity_24h=6,
        failed_logins_24h=5,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_label_risk_boundaries():
    assert label_risk(29) == "low"
    assert label_risk(30) == "medium"
    assert label_risk(59) == "medium"
    assert label_risk(60) == "high"


def test_summary_reports_fraud_loss_and_risk_order():
    scored = pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4],
            "amount_usd": [100.0, 200.0, 300.0, 400.0],
            "risk_label": ["low", "high", "medium", "high"],
        }
    )
    chargebacks = pd.DataFrame({"transaction_id": [2, 4], "loss_amount_usd": [150.0, 400.0]})

    summary = summarize_results(scored, chargebacks)

    assert list(summary["risk_label"]) == ["high", "medium", "low"]
    high = summary[summary["risk_label"] == "high"].iloc[0]
    assert high["chargebacks"] == 2
    assert high["fraud_loss_usd"] == 550.0
    low = summary[summary["risk_label"] == "low"].iloc[0]
    assert low["fraud_loss_usd"] == 0.0
