"""Create an invented flight sales dataset for the notebooks in this folder.

The original project used private airline sales data that cannot be shared.
Everything here is made up: the numbers come from the formulas below and a random
generator. No value, average or trend was copied from the real data.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
TICKETS_PER_DAY = 20

rng = np.random.default_rng(SEED)
days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
n = len(days)
t = np.arange(n)

# Average price per day: level + slow growth + summer peak + weekend effect + noise
season = 25 * np.sin(2 * np.pi * (t - 110) / 365.25)
weekend = np.where(days.day_of_week >= 4, 12, 0)
noise = np.zeros(n)
for i in range(1, n):  # noise that carries over from one day to the next
    noise[i] = 0.6 * noise[i - 1] + rng.normal(0, 4)
price = 100 + 0.02 * t + season + weekend + noise

# People book earlier for the summer peak
advance = 30 + 8 * np.sin(2 * np.pi * (t - 80) / 365.25) + rng.normal(0, 2, n)

rows = pd.DataFrame({
    "flightDate": np.repeat(days.strftime("%Y-%m-%d"), TICKETS_PER_DAY),
    "dayname": np.repeat(days.day_name(), TICKETS_PER_DAY),
    "SalePriceEUR": np.repeat(price, TICKETS_PER_DAY) + rng.normal(0, 15, n * TICKETS_PER_DAY),
    "advance_booking": np.repeat(advance, TICKETS_PER_DAY) + rng.normal(0, 8, n * TICKETS_PER_DAY),
})
rows["SalePriceEUR"] = rows["SalePriceEUR"].clip(lower=20).round(2)
rows["advance_booking"] = rows["advance_booking"].clip(lower=0).round().astype(int)

out = Path(__file__).with_name("synthetic_flight_sales.csv")
rows.to_csv(out, index=False)
print(f"{out.name}: {len(rows)} tickets on {n} days")
