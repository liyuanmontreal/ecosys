
# -*- coding: utf-8 -*-
import numpy as np

def value_iteration(x_grid, h_grid, transition_fn, reward_fn, gamma=0.95, T=300, tol=1e-6):
    nX = len(x_grid)
    V = np.zeros(nX, dtype=float)
    policy = np.zeros(nX, dtype=float)
    for _ in range(T):
        delta = 0.0
        V_new = np.copy(V)
        for ix, x in enumerate(x_grid):
            best_val, best_h = -1e18, 0.0
            for h in h_grid:
                nx = transition_fn(x, h)
                jx = np.argmin(np.abs(x_grid - nx))
                val = reward_fn(x, h) + gamma * V[jx]
                if val > best_val:
                    best_val, best_h = val, h
            V_new[ix] = best_val
            policy[ix] = best_h
            delta = max(delta, abs(V_new[ix] - V[ix]))
        V = V_new
        if delta < tol:
            break
    return V, policy
