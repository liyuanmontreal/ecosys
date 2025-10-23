
# -*- coding: utf-8 -*-
import numpy as np
from ecosys.sims.dynamics import SingleSpeciesDynamics
from ecosys.dp.value_iteration import value_iteration
from ecosys.eval.metrics import summarize_run

def main():
    r, K = 0.5, 100.0
    sigma, seasonal_amp = 0.0, 0.0
    price, gamma = 1.0, 0.95
    x_min, lambda_conserve, cost_coeff = 20.0, 0.1, 0.05
    T, x0, gridN, hN = 120, 50.0, 121, 61

    dyn = SingleSpeciesDynamics(r=r, K=K, sigma=sigma, seasonal_amp=seasonal_amp, dt=1.0, seed=0)
    x_grid = np.linspace(0.0, K*1.2, gridN)
    h_grid = np.linspace(0.0, K*0.7, hN)

    def transition(x, h): return dyn.step(x, h, t=0)
    def reward(x, h): return dyn.reward(x, h, price=price, lambda_conserve=lambda_conserve, x_min=x_min, cost_coeff=cost_coeff)

    V, policy = value_iteration(x_grid, h_grid, transition, reward, gamma=gamma)
    xs, hs, rs = [], [], []
    x = float(x0)
    for t in range(T):
        ix = int(np.argmin(np.abs(x_grid - x)))
        h = float(policy[ix])
        nx = dyn.step(x, h, t=t)
        rwd = reward(x, h)
        xs.append(x); hs.append(h); rs.append(rwd)
        x = nx

    print(summarize_run(xs, hs, rs, x_min=x_min).to_string(index=False))

if __name__ == "__main__":
    main()
