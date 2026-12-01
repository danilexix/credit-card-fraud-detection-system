"""
rule_engine.py

Implements the rule-based layer of the hybrid fraud detection system.
Each rule inspects one transaction (plus that cardholder's own history)
and contributes points to a running "rule risk score". The triggered
rule names are also kept, so every alert can show *why* it fired --
this is the explainability your hybrid design is meant to provide.

Performance note: this processes each cardholder's transactions using
only that cardholder's own (small) history -- no full-dataset scans
inside the loop -- so it scales to hundreds of thousands of rows.

Usage:
    from rule_engine import score_transactions
    scored_df = score_transactions(df)
"""

import numpy as np
import pandas as pd

# ---- tunable thresholds (justify your chosen values in Chapter 3) ----
AMOUNT_MULTIPLIER_THRESHOLD = 5.0     # amount > 5x cardholder's historical average
HIGH_AMOUNT_ABS_THRESHOLD = 100000    # flat high-amount ceiling (NGN)
VELOCITY_WINDOW_MINUTES = 5
VELOCITY_MIN_COUNT = 3                # 3+ txns within the window
DISTANCE_KM_THRESHOLD = 300           # merchant far from cardholder's home
IMPOSSIBLE_TRAVEL_KMH = 700           # faster than a commercial flight
NIGHT_HOURS = set([0, 1, 2, 3, 4])

RULE_POINTS = {
    "high_amount_vs_avg": 2,
    "high_amount_abs": 2,
    "velocity": 2,
    "far_from_home": 2,
    "impossible_travel": 3,
    "night_hour": 1,
    "new_category": 1,
}


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def score_transactions(df: pd.DataFrame, progress_every: int = 50000) -> pd.DataFrame:
    """
    df must contain: cc_num, trans_date_trans_time, amt, category,
    lat, long, merch_lat, merch_long
    Returns df with added columns: rule_score, triggered_rules (list)
    """
    n_total = len(df)
    print(f"[rule_engine] scoring {n_total:,} transactions...", flush=True)

    df = df.copy()
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    df = df.sort_values(["cc_num", "trans_date_trans_time"]).reset_index(drop=True)

    rule_scores = np.zeros(len(df), dtype=int)
    triggered_lists = [None] * len(df)

    cc_nums = df["cc_num"].to_numpy()
    times = df["trans_date_trans_time"].to_numpy()
    amts = df["amt"].to_numpy(dtype=float)
    categories = df["category"].to_numpy()
    lats = df["lat"].to_numpy(dtype=float)
    longs = df["long"].to_numpy(dtype=float)
    merch_lats = df["merch_lat"].to_numpy(dtype=float)
    merch_longs = df["merch_long"].to_numpy(dtype=float)

    window_ns = np.timedelta64(VELOCITY_WINDOW_MINUTES, "m")

    processed = 0
    # group boundaries (df is already sorted by cc_num, time)
    group_start = 0
    n = len(df)
    while group_start < n:
        cc = cc_nums[group_start]
        group_end = group_start
        while group_end < n and cc_nums[group_end] == cc:
            group_end += 1
        # process this cardholder's slice [group_start, group_end)

        seen_categories = set()
        running_sum = 0.0
        running_count = 0
        prev_time = None
        prev_lat = prev_long = None

        # sliding window pointer for velocity (within this cardholder's own slice)
        window_left = group_start

        for i in range(group_start, group_end):
            t = times[i]
            amt = amts[i]

            triggered = []

            # 1. amount vs personal average (of prior txns only)
            if running_count > 0:
                avg_amt = running_sum / running_count
                if amt > AMOUNT_MULTIPLIER_THRESHOLD * avg_amt:
                    triggered.append("high_amount_vs_avg")

            # 2. flat high-amount ceiling
            if amt > HIGH_AMOUNT_ABS_THRESHOLD:
                triggered.append("high_amount_abs")

            # 3. velocity: slide window_left forward past anything too old,
            #    then count how many prior+current txns fall in the window
            window_start_time = t - window_ns
            while window_left < i and times[window_left] < window_start_time:
                window_left += 1
            recent_count = i - window_left + 1
            if recent_count >= VELOCITY_MIN_COUNT:
                triggered.append("velocity")

            # 4. merchant far from cardholder's home location
            dist_home = _haversine_km(lats[i], longs[i], merch_lats[i], merch_longs[i])
            if dist_home > DISTANCE_KM_THRESHOLD:
                triggered.append("far_from_home")

            # 5. impossible travel between consecutive transactions
            if prev_time is not None:
                hours_elapsed = max((t - prev_time) / np.timedelta64(1, "h"), 1e-6)
                dist_prev = _haversine_km(prev_lat, prev_long, merch_lats[i], merch_longs[i])
                implied_speed = dist_prev / hours_elapsed
                if implied_speed > IMPOSSIBLE_TRAVEL_KMH:
                    triggered.append("impossible_travel")

            # 6. unusual hour
            hour = pd.Timestamp(t).hour
            if hour in NIGHT_HOURS:
                triggered.append("night_hour")

            # 7. first-ever transaction in this category for this cardholder
            cat = categories[i]
            if seen_categories and cat not in seen_categories:
                triggered.append("new_category")

            rule_scores[i] = sum(RULE_POINTS[r] for r in triggered)
            triggered_lists[i] = triggered

            # update running state AFTER scoring (causal, no lookahead)
            running_sum += amt
            running_count += 1
            seen_categories.add(cat)
            prev_time = t
            prev_lat, prev_long = lats[i], longs[i]

            processed += 1
            if processed % progress_every == 0:
                pct = 100 * processed / n_total
                print(f"[rule_engine] {processed:,}/{n_total:,} scored ({pct:.1f}%)", flush=True)

        group_start = group_end

    df["rule_score"] = rule_scores
    df["triggered_rules"] = triggered_lists
    print(f"[rule_engine] done. {n_total:,} transactions scored.", flush=True)
    return df


if __name__ == "__main__":
    df = pd.read_csv("data/sample_transactions.csv")
    scored = score_transactions(df)
    print(scored[["trans_num", "amt", "rule_score", "triggered_rules", "is_fraud"]].sort_values(
        "rule_score", ascending=False).head(15).to_string(index=False))
