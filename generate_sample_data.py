"""
generate_sample_data.py

Creates a synthetic transaction dataset shaped exactly like the Kaggle
"Sparkov" credit card fraud dataset (kartik2112/fraud-detection), so that
swapping in the real CSV later requires zero code changes -- just point
the pipeline at the new file.

Columns produced (matches real dataset):
trans_date_trans_time, cc_num, merchant, category, amt, first, last,
gender, street, city, state, zip, lat, long, city_pop, job, dob,
trans_num, unix_time, merch_lat, merch_long, is_fraud
"""

import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

FIRST_NAMES = ["Chidi", "Ada", "Emeka", "Ngozi", "Tunde", "Bola", "Ifeoma",
               "Musa", "Grace", "Segun", "Amaka", "Kunle", "Blessing", "Yusuf"]
LAST_NAMES = ["Okafor", "Adeyemi", "Nwosu", "Balogun", "Eze", "Okoro",
              "Abiodun", "Chukwu", "Bello", "Uche", "Adeleke", "Obi"]
CATEGORIES = ["grocery_pos", "gas_transport", "shopping_net", "shopping_pos",
              "misc_net", "entertainment", "food_dining", "health_fitness",
              "personal_care", "travel", "kids_pets", "home"]
MERCHANTS = ["fraud_Kunde-Rice", "fraud_Rempel-Grady", "fraud_Fisher LLC",
             "fraud_Schulist Group", "fraud_Bins-Hane", "fraud_Cormier Ltd",
             "fraud_Turner PLC", "fraud_Weber Group", "fraud_Kris Inc"]
JOBS = ["Software Engineer", "Teacher", "Trader", "Civil Servant", "Nurse",
        "Accountant", "Student", "Mechanic", "Banker", "Farmer"]

# A handful of Nigerian-ish city anchors: (city, state, lat, long, pop)
CITIES = [
    ("Lagos", "LA", 6.5244, 3.3792, 15000000),
    ("Onitsha", "AN", 6.1667, 6.7833, 800000),
    ("Abuja", "FC", 9.0765, 7.3986, 3000000),
    ("Ibadan", "OY", 7.3775, 3.9470, 3600000),
    ("Enugu", "EN", 6.4413, 7.4988, 900000),
    ("Kano", "KN", 12.0022, 8.5920, 4000000),
    ("Port Harcourt", "RI", 4.8156, 7.0498, 2000000),
]

N_CARDHOLDERS = 60
N_TRANSACTIONS = 6000
FRAUD_RATE = 0.02  # ~2% fraud, similar order to the real dataset

def make_cardholders(n):
    holders = []
    for i in range(n):
        city, state, lat, lon, pop = random.choice(CITIES)
        holders.append({
            "cc_num": random.randint(10**14, 10**16 - 1),
            "first": random.choice(FIRST_NAMES),
            "last": random.choice(LAST_NAMES),
            "gender": random.choice(["M", "F"]),
            "street": f"{random.randint(1,200)} {random.choice(['Market','Church','Ikorodu','Niger','Zik'])} Rd",
            "city": city,
            "state": state,
            "zip": random.randint(100000, 999999),
            "lat": lat + np.random.normal(0, 0.05),
            "long": lon + np.random.normal(0, 0.05),
            "city_pop": pop,
            "job": random.choice(JOBS),
            "dob": (datetime(1975, 1, 1) + timedelta(days=random.randint(0, 15000))).strftime("%Y-%m-%d"),
            # each cardholder has a "usual" category and typical spend level
            "usual_category": random.choice(CATEGORIES),
            "avg_amt": random.uniform(1500, 15000),
        })
    return holders

def gen_transactions(holders, n, fraud_rate):
    rows = []
    start = datetime(2026, 1, 1)
    for i in range(n):
        holder = random.choice(holders)
        is_fraud = random.random() < fraud_rate

        ts = start + timedelta(seconds=random.randint(0, 60 * 60 * 24 * 90))

        if not is_fraud:
            # normal behaviour: usual category, modest amount, near home, daytime-biased
            category = holder["usual_category"] if random.random() < 0.8 else random.choice(CATEGORIES)
            amt = max(200, np.random.normal(holder["avg_amt"], holder["avg_amt"] * 0.3))
            merch_lat = holder["lat"] + np.random.normal(0, 0.3)
            merch_long = holder["long"] + np.random.normal(0, 0.3)
            hour = np.random.choice(range(24), p=_daytime_hour_weights())
        else:
            # fraud pattern: odd category, inflated amount, far-away merchant, odd hour
            category = random.choice(["shopping_net", "misc_net", "travel"])
            amt = holder["avg_amt"] * random.uniform(4, 12)
            far_city = random.choice([c for c in CITIES if c[0] != holder["city"]])
            merch_lat = far_city[2] + np.random.normal(0, 0.2)
            merch_long = far_city[3] + np.random.normal(0, 0.2)
            hour = random.choice([0, 1, 2, 3, 4, 23])

        ts = ts.replace(hour=int(hour))

        rows.append({
            "trans_date_trans_time": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "cc_num": holder["cc_num"],
            "merchant": random.choice(MERCHANTS),
            "category": category,
            "amt": round(amt, 2),
            "first": holder["first"],
            "last": holder["last"],
            "gender": holder["gender"],
            "street": holder["street"],
            "city": holder["city"],
            "state": holder["state"],
            "zip": holder["zip"],
            "lat": holder["lat"],
            "long": holder["long"],
            "city_pop": holder["city_pop"],
            "job": holder["job"],
            "dob": holder["dob"],
            "trans_num": uuid.uuid4().hex,
            "unix_time": int(ts.timestamp()),
            "merch_lat": merch_lat,
            "merch_long": merch_long,
            "is_fraud": int(is_fraud),
        })
    return pd.DataFrame(rows)

def _daytime_hour_weights():
    # weight daytime hours higher than night hours for normal txns
    weights = np.array([1,1,1,1,1,2,4,6,8,9,9,9,9,9,8,8,8,8,7,6,5,3,2,1], dtype=float)
    return weights / weights.sum()

if __name__ == "__main__":
    holders = make_cardholders(N_CARDHOLDERS)
    df = gen_transactions(holders, N_TRANSACTIONS, FRAUD_RATE)
    df = df.sort_values("trans_date_trans_time").reset_index(drop=True)
    out_path = "data/sample_transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} transactions ({df['is_fraud'].sum()} fraudulent) to {out_path}")
