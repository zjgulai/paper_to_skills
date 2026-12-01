# paper2skills 网站 UI/UX 重构架构全景图

元素：知识与证据源 (Vault & Config) ｜ 暖粉色设计系统 (Warm Rose Tokens) ｜ 构建与门禁引擎 (Builder & Gate) ｜ 四大模式页面矩阵 (21 类页面模板) ｜ 前端交互与数据契约 (Runtime)  
流向：数据与契约注入 ｜ 设计 Token 与排版约束 ｜ 静态生成与门禁校验 ｜ 用户路径与 API 调用（虚线）

```mermaid
flowchart LR
  %% paper2skills · 上线前网站 UI/UX 全面重构 架构全景图
  subgraph g_design["层 1 · 暖粉色品牌视觉系统 (Warm Rose Editorial) · 零 Emoji · 零 AI 套路"]
    tokens["<b>色彩系统 · Warm Rose</b><br/>builders/css_builder.py (:root)<br/>Primary · 暖蔷薇主色<br/>Surface · 暖白与砂粉背景<br/>Ink · 暖炭正文 ≥4.5:1"]:::token
    typeset["<b>排版与空间节奏</b><br/>字阶 ≥12px · 8pt 间距韵律<br/>Font · 衬线标题+人文无衬线<br/>Floor · 清零 8,156 处微字<br/>Layout · 禁套娃卡片与左粗边"]:::token
    bans["<b>上线红线 · Distill</b><br/>全站硬性清除项<br/>Emoji · 全量替换 Phosphor SVG<br/>Indigo · 清除 #6366f1/#1C2B3A<br/>Kicker · 删除胶囊眉题与伪指标"]:::token
  end
  subgraph g_build["层 2 · 构建管线与 Impeccable 质量门禁"]
    vault["<b>知识库与业务配置</b><br/>vault/ + scripts/config/<br/>Skills · 25 域 + 论文锚点<br/>Config · 业务轴与 Agent 定义"]:::source
    builder["<b>生成器 · build_playbook.py</b><br/>统一 Shell + 模块化 Builders<br/>Shell · 统一暖白顶栏与侧栏<br/>Builders · css · biz · graph · sol"]:::engine
    gate["<b>质量门禁 · Impeccable</b><br/>构建后自动化拦截<br/>Detect · 对比度与字阶扫描<br/>Audit · 零 Emoji 与契约核验"]:::engine
  end
  subgraph g_pages["层 3 · 四大模式页面"]
    m_persuade["<b>Persuade · 品牌转化面</b><br/>叙事留白 · 证据信任<br/>首页 · 左输入右契约预览<br/>试点 · 三栏对比与边界<br/>战略 · 路线图与成熟度"]:::surface
    m_operate["<b>Operate · 诊断与智能体</b><br/>高信噪比 · 线性工作台<br/>诊断 · 分栏诊断与证据树<br/>智能体 · 列表+抽屉工作台<br/>控制台 · 报告/问答/设置/权限"]:::surface
    m_read["<b>Read · 知识与业务网络</b><br/>65ch 阅读宽 · 渐进披露<br/>技能 · 分域检索+五模块页<br/>手册 · 39 手册+20 方案页<br/>网络 · 业务/岗位/价值流/域"]:::surface
    m_exp["<b>Experience · 图谱探索</b><br/>画布主导 · 暖调谱系<br/>全景 · 302 节点 D3 图谱<br/>邻域 · 1-hop 关联子图<br/>合规 · 数据与隐私说明页"]:::surface
  end
  runtime["<b>前端运行时与后端契约服务 · Runtime & Evidence Contract</b><br/>assets/{search.js, capability-gate.js, graph.js, chat-page.js} ↔ paper2skills-services/app.py<br/>1. 症状/参数输入 → 2. capability-gate 能力校验 → 3. /api/diagnosis & /api/agent 契约调用 → 4. 证据声明卡片 (Fact / Inferred) → 5. 人工复核确认执行"]:::runtime
  tokens -->|"CSS 变量"| builder
  typeset -->|"排版规范"| builder
  bans -->|"红线规则"| gate
  vault -->|"MD/YAML"| builder
  builder -->|"HTML"| gate
  builder -->|"Persuade"| m_persuade
  builder -->|"Operate"| m_operate
  builder -->|"Read"| m_read
  builder -->|"Experience"| m_exp
  m_persuade -.->|"诊断提交"| runtime
  m_operate -.->|"Agent调用"| runtime
  m_read -.->|"检索/ROI"| runtime
  m_exp -.->|"图谱渲染"| runtime
  linkStyle 0 stroke:#e8b25d,stroke-width:1.5px
  linkStyle 1 stroke:#e8b25d,stroke-width:1.5px
  linkStyle 2 stroke:#e8b25d,stroke-width:1.5px
  linkStyle 3 stroke:#79a8ff,stroke-width:1.5px
  linkStyle 4 stroke:#5ad1e6,stroke-width:1.5px
  linkStyle 5 stroke:#5ad1e6,stroke-width:1.5px
  linkStyle 6 stroke:#5ad1e6,stroke-width:1.5px
  linkStyle 7 stroke:#5ad1e6,stroke-width:1.5px
  linkStyle 8 stroke:#5ad1e6,stroke-width:1.5px
  linkStyle 9 stroke:#b48cff,stroke-width:1.5px
  linkStyle 10 stroke:#b48cff,stroke-width:1.5px
  linkStyle 11 stroke:#b48cff,stroke-width:1.5px
  linkStyle 12 stroke:#b48cff,stroke-width:1.5px
  classDef source fill:#0e141b,stroke:#79a8ff,color:#c9d1d9
  classDef token fill:#0e141b,stroke:#e8b25d,color:#c9d1d9
  classDef engine fill:#0e141b,stroke:#5ad1e6,color:#c9d1d9
  classDef surface fill:#0e141b,stroke:#6fdc8c,color:#c9d1d9
  classDef runtime fill:#0e141b,stroke:#b48cff,color:#c9d1d9
  classDef none fill:#0e141b,stroke:#3a4450,color:#c9d1d9
  style g_design fill:transparent,stroke:#e8b25d,stroke-dasharray:0,color:#e8b25d
  style g_build fill:transparent,stroke:#5ad1e6,stroke-dasharray:5 4,color:#5ad1e6
  style g_pages fill:transparent,stroke:#6fdc8c,stroke-dasharray:0,color:#6fdc8c
```
