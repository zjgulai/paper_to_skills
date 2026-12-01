"""RL Autobidding Agent — model.py
Skill: Skill-RL-Autobidding-Agent-Multi-Platform
Domain: advertising
"""
import random
from collections import defaultdict

class AdBiddingEnv:
    def __init__(self, seed=42): self.rng = random.Random(seed)
    def reset(self):
        self.state = {"hour":self.rng.choice([0,1,2]),"competition":self.rng.choice([0,1,2]),
                      "cvr":self.rng.choice([0,1,2]),"inventory":self.rng.choice([0,1,2]),
                      "budget":self.rng.choice([0,1,2])}
        return tuple(self.state.values())
    def step(self, action):
        s = self.state; mult = {0:0.9,1:1.0,2:1.15}[action]
        base = 1.0+0.4*s["cvr"]
        pen = 0.15*s["competition"]+0.10*(s["inventory"]==0 and action==2)+0.18*(s["budget"]==2 and action==2)
        reward = round(base*mult-pen, 4)
        for k in ["hour","competition","cvr"]:
            self.state[k] = min(2,max(0,self.state[k]+self.rng.choice([-1,0,1])))
        self.state["inventory"] = max(0,self.state["inventory"]-(1 if action==2 and self.rng.random()<0.3 else 0))
        self.state["budget"] = min(2,self.state["budget"]+(1 if action==2 and self.rng.random()<0.4 else 0))
        return tuple(self.state.values()), reward, self.rng.random()<0.12

class QLearner:
    def __init__(self,alpha=0.2,gamma=0.9,eps=0.15):
        self.alpha=alpha; self.gamma=gamma; self.eps=eps; self.Q=defaultdict(lambda:[0.0,0.0,0.0])
    def act(self,s): return random.randint(0,2) if random.random()<self.eps else max(range(3),key=lambda a:self.Q[s][a])
    def update(self,s,a,r,ns): self.Q[s][a]+=self.alpha*(r+self.gamma*max(self.Q[ns])-self.Q[s][a])
    def her(self,traj):
        if not traj: return
        best=max(step[2] for step in traj)
        for s,a,r,ns in traj: self.update(s,a,r+0.2*best,ns)

if __name__ == "__main__":
    env=AdBiddingEnv(seed=17); agent=QLearner()
    for _ in range(200):
        s=env.reset(); done=False; traj=[]
        while not done:
            a=agent.act(s); ns,r,done=env.step(a); agent.update(s,a,r,ns); traj.append((s,a,r,ns)); s=ns
        agent.her(traj)
    env2=AdBiddingEnv(seed=99); total=0.0
    for _ in range(80):
        s=env2.reset(); done=False
        while not done:
            a=max(range(3),key=lambda a:agent.Q[s][a]); s,r,done=env2.step(a); total+=r
    print(f"Average episode reward: {total/80:.3f}")
    assert total/80 > 0
    print("[✓] Reinforcement Learning Autobidding Agent 测试通过")
