# -*- coding: utf-8 -*-
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ecosys.sims.dynamics import SingleSpeciesDynamics
from ecosys.dp.value_iteration import value_iteration
from ecosys.eval.metrics import summarize_run

st.set_page_config(page_title="Ecosys", layout="centered")
st.title("Ecosys Single-Species Resource Management (DP)")
st.caption("Dynamic Programming with logistic growth, harvest cost, and conservation penalty.")

# Sidebar parameters
with st.sidebar:
    st.subheader("Model Parameters")
    r = st.slider("Growth rate r", 0.1, 1.5, 0.5, 0.05)
    K = st.slider("Carrying capacity K", 20.0, 500.0, 100.0, 5.0)
    sigma = st.slider("Process noise σ", 0.0, 2.0, 0.0, 0.1)
    seasonal_amp = st.slider("Seasonal amplitude", 0.0, 1.0, 0.0, 0.05)
    price = st.slider("Unit price", 0.1, 5.0, 1.0, 0.1)
    gamma = st.slider("Discount factor γ", 0.80, 0.999, 0.95, 0.01)

    x_min = st.slider("Minimum stock threshold x_min", 0.0, 80.0, 20.0, 1.0)
    lambda_conserve = st.slider("Conservation weight λ", 0.0, 1.0, 0.1, 0.05)
    cost_coeff = st.slider("Harvest cost coefficient c", 0.0, 0.3, 0.05, 0.01)

    T = st.slider("Simulation steps T", 20, 300, 120, 10)
    x0 = st.slider("Initial stock x0", 1.0, 120.0, 50.0, 1.0)
    gridN = st.slider("Number of state grid points", 21, 201, 121, 10)
    hN = st.slider("Number of harvest grid points", 5, 121, 61, 2)

# Model initialization
dyn = SingleSpeciesDynamics(r=r, K=K, sigma=sigma, seasonal_amp=seasonal_amp, dt=1.0, seed=0)
x_grid = np.linspace(0.0, K * 1.2, gridN)
h_grid = np.linspace(0.0, K * 0.7, hN)

def transition(x, h): 
    return dyn.step(x, h, t=0)

def reward(x, h):
    val = dyn.reward(x, h, price=price,
                     lambda_conserve=lambda_conserve,
                     x_min=x_min,
                     cost_coeff=cost_coeff)
    if np.isnan(val) or np.isinf(val):
        val = -1e6
    return val

V, policy = value_iteration(x_grid, h_grid, transition, reward, gamma=gamma)

# Plot 1: Optimal policy
st.subheader("Optimal Policy h*(x)")
fig1, ax1 = plt.subplots()
ax1.plot(x_grid, policy, linewidth=2)
ax1.set_xlabel("Stock level x")
ax1.set_ylabel("Optimal harvest h*(x)")
st.pyplot(fig1, use_container_width=True)

# Simulation
st.subheader("Simulation Trajectory")
xs, hs, rs = [], [], []
x = float(x0)
for t in range(T):
    ix = int(np.argmin(np.abs(x_grid - x)))
    h = float(policy[ix])
    nx = dyn.step(x, h, t=t)
    rwd = reward(x, h)
    xs.append(x); hs.append(h); rs.append(rwd)
    x = nx

df = pd.DataFrame({"t": np.arange(T), "x": xs, "h": hs, "r": rs})
st.dataframe(df.head(20))

# Plot 2: Stock and harvest
fig2, ax2 = plt.subplots()
ax2.plot(df["t"], df["x"], label="Stock x", linewidth=2)
ax2.plot(df["t"], df["h"], label="Harvest h", linewidth=2)
ax2.set_xlabel("Time step t")
ax2.legend()
st.pyplot(fig2, use_container_width=True)

# Plot 3: Instant reward
fig3, ax3 = plt.subplots()
ax3.plot(df["t"], df["r"], linewidth=2)
ax3.set_xlabel("Time step t")
ax3.set_ylabel("Instant reward r_t")
st.pyplot(fig3, use_container_width=True)

# Evaluation metrics
st.subheader("Evaluation Metrics")
st.dataframe(summarize_run(xs, hs, rs, x_min=x_min))
