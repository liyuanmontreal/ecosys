
# -*- coding: utf-8 -*-
"""
Single-species population dynamics with harvest.
: 奖励函数 = 价格 × 收获 − 成本项 + 生态惩罚项
"""
import numpy as np

class SingleSpeciesDynamics:
    def __init__(self, r=0.5, K=100.0, sigma=0.0, seasonal_amp=0.0, dt=1.0, seed=0):
        self.r = r
        self.K = K
        self.sigma = sigma
        self.seasonal_amp = seasonal_amp
        self.dt = dt
        self.rng = np.random.default_rng(seed)

    def step(self, x, h, t=0):
        x = max(0.0, x)
        h = max(0.0, min(h, x))
        r_t = self.r * (1.0 + self.seasonal_amp * np.sin(2*np.pi*(t % 12)/12.0))
        growth = r_t * x * (1.0 - x / self.K) * self.dt
        noise = self.rng.normal(0.0, self.sigma) if self.sigma > 0 else 0.0
        nx = x + growth - h + noise
        return max(0.0, nx)

    def reward(self, x, h, price=1.0, lambda_conserve=0.1, x_min=20.0,
               penalty=100.0, cost_coeff=0.05):
        econ = price * h
        cost = cost_coeff * (h ** 2)
        cons = 0.0
        if x < x_min:
            cons -= lambda_conserve * penalty * (x_min - x) ** 2
        return econ - cost + cons
