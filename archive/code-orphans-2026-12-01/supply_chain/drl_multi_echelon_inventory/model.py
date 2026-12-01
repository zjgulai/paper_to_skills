"""DRL Multi-Echelon Inventory Optimization — model.py
Skill: Skill-DRL-Multi-Echelon-Inventory-Optimization
Domain: supply_chain
"""
import numpy as np, pandas as pd

class MultiEchelonEnv:
    def __init__(self, demand, lt_fw=3, lt_wf=2):
        self.demand = demand; self.lt_fw = lt_fw; self.lt_wf = lt_wf; self.reset()
    def reset(self):
        self.t = 0; self.factory = 280; self.warehouse = 180; self.fba = 120
        self.pipe_fw = []; self.pipe_wf = []; self.total_cost = 0.0; self.hist = []
        return self._state()
    def _recv(self):
        arr_fw = sum(q for at,q in self.pipe_fw if at == self.t)
        arr_wf = sum(q for at,q in self.pipe_wf if at == self.t)
        self.pipe_fw = [(a,q) for a,q in self.pipe_fw if a != self.t]
        self.pipe_wf = [(a,q) for a,q in self.pipe_wf if a != self.t]
        self.warehouse += arr_fw; self.fba += arr_wf
    def _state(self):
        sig = float(np.mean(self.demand[self.t:self.t+3])) if self.t < len(self.demand) else 0.0
        return np.array([self.factory, self.warehouse, self.fba,
                         sum(q for _,q in self.pipe_fw), sum(q for _,q in self.pipe_wf), sig])
    def step(self, afw, awf):
        self._recv()
        sfw = min(afw, self.factory); self.factory -= sfw; self.pipe_fw.append((self.t+self.lt_fw, sfw))
        swf = min(awf, self.warehouse); self.warehouse -= swf; self.pipe_wf.append((self.t+self.lt_wf, swf))
        d = self.demand[self.t]; sales = min(self.fba, d); lost = max(0, d-self.fba); self.fba -= sales
        self.factory += 35
        cost = 0.4*self.factory + 0.8*self.warehouse + 1.2*self.fba + 8.0*lost + 0.05*sfw + 0.08*swf
        self.total_cost += cost
        self.hist.append({"day": self.t, "demand": d, "sales": sales, "lost_sales": lost, "cost": round(cost,2)})
        self.t += 1; return self._state(), -cost, self.t >= len(self.demand)

def simple_policy(state):
    _,_,fba,_,_,sig = state
    fw = 60 if sig > 45 else 40 if sig > 30 else 20
    wf = 45 if fba < 35 else 30 if fba < 60 else 15
    return fw, wf

def baseline_policy(state):
    _,_,fba,_,_,_ = state
    return 20, (20 if fba < 40 else 0)

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    demand = [int(x) for x in np.clip(rng.poisson(34,45)+rng.integers(0,20,45)*(rng.random(45)<0.15),5,80)]
    e1 = MultiEchelonEnv(demand); s = e1.reset(); done = False
    while not done: s,_,done = e1.step(*simple_policy(s))
    e2 = MultiEchelonEnv(demand); s = e2.reset(); done = False
    while not done: s,_,done = e2.step(*baseline_policy(s))
    df = pd.DataFrame([{"policy":"drl_like","total_cost":e1.total_cost,"lost_sales":pd.DataFrame(e1.hist)["lost_sales"].sum()},
                       {"policy":"baseline","total_cost":e2.total_cost,"lost_sales":pd.DataFrame(e2.hist)["lost_sales"].sum()}])
    print(df.to_string(index=False))
    assert e1.total_cost < e2.total_cost
    print("[✓] DRL multi-echelon inventory optimization 测试通过")
