
# Ecosys

v1.0  Single-Species Resource Management (DP)



**Summary :** 
A minimal, runnable single-species resource management prototype:
- Logistic growth with harvest decision;
- Discrete Dynamic Programming (Value Iteration);
- Simulation and evaluation metrics;
- Streamlit dashboard.
- 
- 
**本项目实现一个单物种资源管理问题的可运行原型：
- 逻辑斯蒂增长 + 收获决策 (h)；
- 离散化动态规划（价值迭代）求最优策略；
- 简单仿真与评估指标；
- Streamlit 交互式可视化仪表盘。

## Quickstart

```bash
# 1) (optional) create venv and install deps
pip install -r requirements.txt

# 2) Compute optimal policy (value iteration) and simulate
python simulate.py

# 3) Launch dashboard
streamlit run ecosys/app/dashboard.py
```
