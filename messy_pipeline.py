# messy_pipeline.py - it runs and prints a score. It is also one long script with copy-paste,
# magic numbers, no functions, no tests - and TWO evaluation mistakes from Week 8.
# Lab 8: turn this into the package described in SPEC.md, with the help of a coding agent.
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/class_sensor.csv")
df = df.drop_duplicates()
df = df.sort_values(["recording_id", "t_ms"])
df["activity"] = df["activity"].str.strip().str.lower()
df["activity"] = df["activity"].replace({"walk": "walking", "sit": "sitting", "stand": "standing", "stair": "stairs"})
df["acc_mag"] = np.sqrt(df["ax"] ** 2 + df["ay"] ** 2 + df["az"] ** 2)
df = df[df["ax"].notna() & df["ay"].notna() & df["az"].notna()]
df = df[df["acc_mag"] <= 50]

rows = []
for rid in sorted(df["recording_id"].unique()):
    g = df[df["recording_id"] == rid]
    i = 0
    while i + 100 <= len(g):
        part = g.iloc[i:i + 100]
        m = np.sqrt(part["ax"] ** 2 + part["ay"] ** 2 + part["az"] ** 2)
        rows.append({"recording_id": rid, "subject_id": part["subject_id"].iloc[0],
                     "activity": part["activity"].iloc[0], "mag_mean": m.mean(), "mag_std": m.std(),
                     "mag_range": m.max() - m.min(), "ax_mean": part["ax"].mean(),
                     "ay_mean": part["ay"].mean(), "az_mean": part["az"].mean()})
        i = i + 50
W = pd.DataFrame(rows)
F = ["mag_mean", "mag_std", "mag_range", "ax_mean", "ay_mean", "az_mean"]
X = W[F]
y = W["activity"]

scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)
scores = cross_val_score(LogisticRegression(max_iter=1000), Xs, y,
                         cv=KFold(5, shuffle=True, random_state=1), scoring="f1_macro")
print("macro-F1:", scores.mean())

clf = LogisticRegression(max_iter=1000).fit(Xs, y)
json.dump({"features": F, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
           "classes": clf.classes_.tolist(), "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist()},
          open("model.json", "w"))
print("saved model.json")
