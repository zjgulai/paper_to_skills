---
title: LLM-Assisted-CUPED-Covariate-Selection
doc_type: knowledge
module: 02-A_B实验
topic: llm-assisted-cuped-covariate-selection
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: LLM 辅助 CUPED 协变量自动选择

> **论文**：LLM-Assisted Covariate Selection for CUPED Variance Reduction in Online Experiments（2025）

## ① 算法原理

CUPED 用实验前协变量降低实验指标方差，核心公式：Ỹ = Y - θ(X - E[X])，θ = Cov(Y,X)/Var(X)。协变量 X 越相关，方差缩减越大，实验敏感度越高。论文创新在于：不再靠分析师手工挑 X，而由 LLM 读取业务上下文、指标定义、实验目标，自动推荐候选协变量，再用历史相关性筛选最优组合。方差缩减率提升 15-40%，样本量需求降低 20-35%。**跨学科迁移**：把临床试验中的协变量调整迁移到电商流量实验，把人工经验变量工程升级为语义理解驱动。关键假设：协变量不受实验处理影响；预实验窗口能代表用户基线行为。

## ② 母婴出海应用案例

**场景A：Amazon Listing 视频改版 A/B 加速**
- 业务问题：婴儿推车 Listing 新增"单手收车"视频，团队希望更快判断是否显著提升 CVR
- 数据要求：用户级分组/实验期订单/实验前 14 天曝光/点击/加购/历史购买金额/渠道
- 预期产出：LLM 推荐最优 CUPED 协变量、方差缩减率、样本量节省比例
- 业务价值：21 天实验压缩到 12-15 天，提前上线优胜素材，减少广告测试浪费

**三轨验证**：
- **成本**：仅增加离线协变量打分模块，无需重写实验平台；实施约 2-3 人天
- **合规**：使用匿名行为字段，不触达敏感母婴身份数据
- **风险**：若误选被实验污染的变量会偏估效应，需加预实验字段白名单

**场景B：奶粉订阅价文案测试**
- 业务问题：独立站测试"首月 85 折"与"买二送一"文案，提升幅度小，传统检验不够敏感
- 数据要求：用户级订阅转化/实验前 30 天访问频次/历史客单价/复购间隔/渠道来源
- 预期产出：自动挑选强相关预实验信号，提高实验检出率，缩短灰度决策周期

**三轨验证**：
- **成本**：复用现有埋点和订单表，实施成本低
- **合规**：仅处理站内匿名行为与订单字段，数据边界清晰
- **风险**：促销大促期破坏历史稳定性，需做节日窗口剔除

## ③ 代码模板

```python
import math, numpy as np, pandas as pd

class SimpleLLMCovariateSelector:
    def __init__(self, goal): self.goal=goal.lower()
    def rank(self, cols):
        scored=[]
        for col in cols:
            s=0; n=col.lower()
            if "order" in self.goal or "cvr" in self.goal:
                if any(t in n for t in ["pre_orders","pre_cart","pre_clicks"]): s+=3
            if "pricing" in self.goal or "price" in self.goal:
                if any(t in n for t in ["pre_aov","pre_spend"]): s+=3
            if "pre_" in n: s+=2
            scored.append((col,s))
        return [c for c,_ in sorted(scored,key=lambda x:-x[1])]

class LLMCupedReducer:
    def __init__(self,df,outcome,treatment): self.df=df.copy(); self.y_col=outcome; self.t_col=treatment
    def select(self,goal,candidates):
        sel=SimpleLLMCovariateSelector(goal); ranked=sel.rank(candidates)
        y=self.df[self.y_col].values; rows=[]
        for col in ranked:
            x=self.df[col].values; corr=0.0 if np.std(x)<1e-12 else float(np.corrcoef(x,y)[0,1])
            rows.append({"covariate":col,"corr":round(corr,4),"var_reduction":round(corr**2,4)})
        best=max(rows,key=lambda r:r["var_reduction"])
        return best["covariate"],pd.DataFrame(rows)
    def apply(self,cov_col):
        y=self.df[self.y_col].values; x=self.df[cov_col].values
        theta=np.cov(y,x,ddof=1)[0,1]/np.var(x,ddof=1)
        adj=y-theta*(x-np.mean(x)); out=self.df.copy(); out["cuped"]=adj; return out,float(theta)

if __name__ == "__main__":
    rng=np.random.default_rng(42); n=2000
    pre_cart=rng.binomial(4,0.35,n); pre_orders=rng.binomial(3,0.28,n)
    treatment=rng.binomial(1,0.5,n)
    outcome=(0.55*pre_cart+0.95*pre_orders+0.35*treatment+rng.normal(0,1.2,n))
    df=pd.DataFrame({"treatment":treatment,"orders_7d":outcome,
                     "pre_cart":pre_cart,"pre_orders":pre_orders,
                     "pre_aov":np.clip(rng.normal(42,8,n),18,None)})
    reducer=LLMCupedReducer(df,"orders_7d","treatment")
    best_cov,eval_df=reducer.select("Improve Amazon listing CVR and order conversion",
                                     ["pre_cart","pre_orders","pre_aov"])
    adj_df,theta=reducer.apply(best_cov)
    raw_var=df["orders_7d"].var(ddof=1); cuped_var=adj_df["cuped"].var(ddof=1)
    vr=1-cuped_var/raw_var
    print(eval_df.to_string(index=False))
    print(f"\n最佳协变量: {best_cov}, theta={theta:.4f}")
    print(f"方差缩减率: {vr:.2%}")
    assert vr > 0.05
    print("[✓] LLM-assisted CUPED variance reduction 测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-CUPED-Variance-Reduction]]、[[Skill-AB-Experimental-Design]]
- 延伸技能：[[Skill-Agentic-AB-Testing]]、分层随机化协变量优化
- 可组合：[[Skill-Contextual-Bandit-Dynamic-Pricing-Experiment]]

## ⑤ 商业价值评估

- ROI预估：样本量节省 20-35%，单年减少测试流量与机会成本约 30-80 万元
- 实施难度：⭐⭐☆☆☆
- 优先级评分：⭐⭐⭐⭐☆
- 评估依据：母婴跨境单次测试流量昂贵，敏感度提升带来更快决策闭环
