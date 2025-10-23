
# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

def summarize_run(xs, hs, rewards, x_min=0.0):
    xs = np.array(xs, dtype=float)
    hs = np.array(hs, dtype=float)
    rewards = np.array(rewards, dtype=float)
    collapse = (xs < x_min).mean() if len(xs) else 0.0
    return pd.DataFrame([{
        "T": int(len(xs)),
        "avg_stock": float(xs.mean()) if len(xs) else 0.0,
        "min_stock": float(xs.min()) if len(xs) else 0.0,
        "avg_harvest": float(hs.mean()) if len(hs) else 0.0,
        "total_reward": float(rewards.sum()) if len(rewards) else 0.0,
        "collapse_rate": float(collapse),
    }])
