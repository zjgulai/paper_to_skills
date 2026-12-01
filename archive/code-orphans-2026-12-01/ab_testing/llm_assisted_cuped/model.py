"""LLM-Assisted CUPED Covariate Selection — model.py
Skill: Skill-LLM-Assisted-CUPED-Covariate-Selection
Domain: ab_testing
"""
import math, numpy as np, pandas as pd

class SimpleLLMCovariateSelector:
    def __init__(self, goal): self.goal = goal.lower()
    def rank(self, cols):
        scored = []
        for col in cols:
            s = 0; n = col.lower()
            if "order" in self.goal or "cvr" in self.goal:
                if any(t in n for t in ["pre_orders","pre_cart","pre_clicks"]): s += 3
            if "pre_" in n: s += 2
            scored.append((col, s))
        return [c for c,_ in sorted(scored, key=lambda x: -x[1])]

class LLMCupedReducer:
    def __init__(self, df, outcome, treatment):
        self.df = df.copy(); self.y_col = outcome; self.t_col = treatment
    def select(self, goal, candidates):
        sel = SimpleLLMCovariateSelector(goal); ranked = sel.rank(candidates)
        y = self.df[self.y_col].values; rows = []
        for col in ranked:
            x = self.df[col].values; corr = 0.0 if np.std(x) < 1e-12 else float(np.corrcoef(x,y)[0,1])
            rows.append({"covariate": col, "corr": round(corr,4), "var_reduction": round(corr**2,4)})
        best = max(rows, key=lambda r: r["var_reduction"])
        return best["covariate"], pd.DataFrame(rows)
    def apply(self, cov_col):
        y = self.df[self.y_col].values; x = self.df[cov_col].values
        theta = np.cov(y, x, ddof=1)[0,1] / np.var(x, ddof=1)
        adj = y - theta*(x - np.mean(x)); out = self.df.copy(); out["cuped"] = adj; return out, float(theta)

if __name__ == "__main__":
    rng = np.random.default_rng(42); n = 2000
    pre_cart = rng.binomial(4, 0.35, n); pre_orders = rng.binomial(3, 0.28, n)
    treatment = rng.binomial(1, 0.5, n)
    outcome = 0.55*pre_cart + 0.95*pre_orders + 0.35*treatment + rng.normal(0, 1.2, n)
    df = pd.DataFrame({"treatment": treatment, "orders_7d": outcome,
                       "pre_cart": pre_cart, "pre_orders": pre_orders,
                       "pre_aov": np.clip(rng.normal(42, 8, n), 18, None)})
    reducer = LLMCupedReducer(df, "orders_7d", "treatment")
    best_cov, eval_df = reducer.select("Improve CVR and order conversion",
                                        ["pre_cart","pre_orders","pre_aov"])
    adj_df, theta = reducer.apply(best_cov)
    vr = 1 - adj_df["cuped"].var(ddof=1) / df["orders_7d"].var(ddof=1)
    print(eval_df.to_string(index=False))
    print(f"最佳协变量: {best_cov}, 方差缩减率: {vr:.2%}")
    assert vr > 0.05
    print("[✓] LLM-assisted CUPED variance reduction 测试通过")
