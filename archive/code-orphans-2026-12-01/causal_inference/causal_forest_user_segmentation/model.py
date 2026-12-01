"""Causal Forest User Segmentation — model.py
Skill: Skill-Causal-Forest-User-Segmentation-Precision-Operations
Domain: causal_inference
"""
import random
from dataclasses import dataclass
from statistics import mean
from typing import List

@dataclass
class UserRecord:
    user_id: int; country: str; income_score: float
    browse_depth: int; cart_count: int; prior_orders: int
    treatment: int; outcome: int

class SimpleCausalForest:
    def __init__(self, min_leaf=25): self.min_leaf = min_leaf; self.leaves = []
    def _bucket(self, r): return "high" if r.cart_count >= 2 or r.browse_depth >= 6 else "low"
    def _ctry(self, r): return "premium" if r.country in {"US","UK"} and r.income_score >= 0.6 else "value"
    def fit(self, rows: List[UserRecord]):
        half = len(rows)//2; estimate = rows[half:]
        self.leaves = []
        for cart_key in ["high","low"]:
            for ctry_key in ["premium","value"]:
                leaf = [r for r in estimate if self._bucket(r)==cart_key and self._ctry(r)==ctry_key]
                if len(leaf) >= self.min_leaf:
                    t=[r.outcome for r in leaf if r.treatment==1]; c=[r.outcome for r in leaf if r.treatment==0]
                    cate = (mean(t)-mean(c)) if t and c else 0.0
                    self.leaves.append({"segment":f"{cart_key}-{ctry_key}","cate":cate,"n":len(leaf)})
    def score(self, rows):
        lm = {l["segment"]:l["cate"] for l in self.leaves}
        result = []
        for r in rows:
            seg = f"{self._bucket(r)}-{self._ctry(r)}"; cate = lm.get(seg, 0.0)
            label = "高响应群" if cate >= 0.08 else "自然转化/无效群" if cate <= 0.01 else "中间观察群"
            result.append({"user_id":r.user_id,"segment":seg,"cate":round(cate,4),"label":label})
        return result

def make_data(n=800, seed=42):
    rng = random.Random(seed); rows = []
    for i in range(n):
        country = rng.choice(["US","UK","DE","AU"]); inc = rng.random()
        bd = rng.randint(1,10); cc = rng.randint(0,4); po = rng.randint(0,6); t = rng.randint(0,1)
        base = 0.04+0.02*(bd>=5)+0.03*(cc>=1)+0.02*(po>=2)
        uplift = 0.14 if bd>=6 and cc>=2 and po<=2 else 0.01 if po>=4 else 0.09 if country in {"US","UK"} and inc<0.4 else 0.0
        outcome = 1 if rng.random() < min(base+t*uplift, 0.95) else 0
        rows.append(UserRecord(i+1, country, inc, bd, cc, po, t, outcome))
    return rows

if __name__ == "__main__":
    rows = make_data(); model = SimpleCausalForest(min_leaf=25); model.fit(rows)
    scored = model.score(rows[400:460])
    print("Leaves:")
    for l in model.leaves: print(f"  {l['segment']}: CATE={l['cate']:.4f}, n={l['n']}")
    high = [x for x in scored if x["label"]=="高响应群"]
    print(f"高响应群: {len(high)} / {len(scored)}")
    assert len(model.leaves) >= 2
    print("[✓] Causal Forest User Segmentation 测试通过")
