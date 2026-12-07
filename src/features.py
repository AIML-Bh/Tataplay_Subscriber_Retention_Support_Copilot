
"""Build recharge features for subscriber churn prediction."""

import pandas as pd


def build_recharge_features(subscribers, recharges, report_date="2026-03-31"):
    """Add successful, failed and recent recharge features to subscribers."""

    subscribers = subscribers.copy()
    recharges = recharges.copy()

    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
    report_date = pd.to_datetime(report_date)

    # Keep records up to the report date.
    recharges = recharges[recharges["recharge_date"] <= report_date]

    # Count successful recharges.
    n_success_6m = (
        recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")
        .size()
    )

    # Count failed recharges.
    n_failed_6m = (
        recharges[recharges["status"] == "failed"]
        .groupby("subscriber_id")
        .size()
    )

    # Calculate days since the latest successful recharge.
    recency_days = (
        report_date
        - recharges[recharges["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
    ).dt.days

    # Add recharge features to the subscriber dataset.
    subscribers["n_success_6m"] = (
        subscribers["subscriber_id"].map(n_success_6m).fillna(0)
    )
    subscribers["n_failed_6m"] = (
        subscribers["subscriber_id"].map(n_failed_6m).fillna(0)
    )
    subscribers["recency_days"] = (
        subscribers["subscriber_id"].map(recency_days)
    )

    return subscribers
