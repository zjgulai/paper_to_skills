---
title: Brand × Channel Spec Asset Acceptance Gate — 品牌×渠道规格素材验收门
doc_type: knowledge
module: 20-AI视频生成
topic: brand-channel-spec-asset-acceptance-gate
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2509.15241
roadmap_phase: phase4
expert_seats:
  - AGT-031
  - AGT-032
---

# Skill Card: Brand × Channel Spec Asset Acceptance Gate — 品牌×渠道规格素材验收门

> **论文**：主件 M-PACE: Mother Child Framework for Multimodal Compliance（Sprinklr AI，9 页预印本）＋ 补件 BannerAgency: Advertising Banner Design with Multimodal LLM Agents（Sony，EMNLP 2025 主会）
> **arXiv**：2509.15241 ＋ 2503.11060 | **桥梁**: 20-AI视频生成 ↔ 13-广告分析 ↔ 16-智能体工程 | **画布机制**: `C-033 内容策划与表达 / 素材向投放交接` | **席位**: `AGT-031`, `AGT-032`
> **反直觉来源**：M-PACE Table IV 里 GPT-4.1 在 21 项中拿 15 项第一、median 98.63 全场最高，但 Face Detection 只有 44.57（Gemini 2.5 Flash 97.89）；让它当裁判时该维 Cohen's κ=0.1303、acc 51.28%，换 Gemini 2.5 Pro 是 κ=0.9460、97.40%。按总分选型的验收门，会在儿童出镜这一维上静默放行。
> **业务桥**：母婴素材从内容岗交到投放岗时只有一句「看过了」，品牌符合度和渠道规格都没有机读结论；拒审回来才分清是 logo 越界还是宣称超纲，返工已经发生。

---

## ① 算法原理

### 核心思想

M-PACE 把「这张素材符不符合品牌」拆成 21 个可机读属性（True/False、5 分区方位、Top-3 主色、Suggestion 四类输出格式），8 个 child MLLM 单次前向 zero-shot 全量打标，mother 复核裁决；标注基线是 1,600+ 条真实广告、80+ 品牌、双标 500 张 Cohen's κ=0.71。阈值可直接抄进验收单：文字占图面积 >10% 才算显著 OCR 叠加层，Face Detection 限定真人脸并排除漫画插画头像。

### 数学直觉

关键实证锚点：总分口径不可用——GPT-4.1 median 98.63 最高却在 Face Detection 崩到 44.57，作裁判时该维 κ=0.1303，所以 child 与裁判都必须按属性分路由。放行写成合取：`pass = 无缺项 ∧ ∀属性: 扰动集最差分 ≥ 门限 ∧ 所用裁判 κ ≥ 0.6 ∧ 元素越界率 ≤ 1.5% ∧ 存在可超配宽高比`。门限取扰动集最差值而非基线单点：Table V 里 Gaussian Noise 把 Logo Position 从 91.0 拉到 84.0，而 Grayscale 使 OCR 从 98.5 升到 99.2，均值口径既漏放也误杀。

### 关键假设与迁移

- 规格维由 BannerAgency 补齐：400 请求 × 13 标准尺寸 = 5,200 条多模态规格；越界断言的分母用元素数（GPT-4o 41/2,220=1.85%，Claude-3.5 26/2,510=1.04%），背景 text-free 重生成上限 5 次后转人工。
- 两篇只覆盖图像与静态 banner 素材，视频时序、音频与口播宣称需另接镜头级门禁。
- 品牌基线由 LLM 抓公开资料生成，基线本身可能是幻觉，必须锚定品牌指南版本；BannerAgency 六项自动分里品牌维 BIS 的 Pearson 仅 0.877（LPS 0.955），品牌符合度仍要留人工终审。

**实测锚点**（M-PACE Table IV，Face Detection 维）：Gemini 2.5 Flash 该维 97.89，GPT-4.1 总分 median 98.63 全场最高却在此维只有 44.57；作裁判时该维 acc 51.28%、κ=0.1303，换 Gemini 2.5 Pro 作裁判是 κ=0.9460、acc 97.40%。

## ② 母婴出海应用案例

### 场景1：推车主图向三渠道批量交接

- **业务问题**：婴儿车 8 张主图要同时铺 Amazon PDP、Meta 信息流和 TikTok，尺寸与品牌色每渠道不同，人工抽检只覆盖个别渠道与个别属性，个别属性在压缩或旋转后失准无人发现。
- **预期产出**：输出逐属性逐尺寸的机读验收单，记录每项属性实际调用的 child 模型、扰动集最差分和越界元素数，未打标的必填属性记为 uncovered 而不是通过，三态结论 pass/reject/human_review 直接进投放工单。
- **三轨验证**：成本是千级素材批次的打标调用费；合规上是渠道规格可复查；风险是扰动集只有 11 种，覆盖不了平台再压缩。

### 场景2：儿童营养品素材的人脸与宣称门禁

- **业务问题**：DHA 与奶粉素材大量出现真人婴幼儿面部，平台对儿童出镜与功效宣称双敏感；单一总分最高的裁判模型在该维实际接近抛硬币，人工又默认「模型说通过」。
- **预期产出**：Face Detection 与功效文本维按属性路由到 κ 达标的裁判，裁判 κ 不足时该项强制转人工而非拒审，并把所用裁判与 κ 写进验收单留痕。
- **三轨验证**：成本是人工复核量集中在少数属性；合规上是儿童出镜与宣称的证据链；风险是品牌调性基线由 LLM 抓取，可能把竞品风格当成自身基线。

## ③ 代码模板

```python
TABLE_IV = {"gpt-4.1": {"Face": 44.57, "LogoPos": 90.28, "OCR": 99.41, "median": 98.63},
            "gemini-2.5-flash": {"Face": 97.89, "LogoPos": 89.85, "OCR": 98.02, "median": 96.22}}   # Table IV p.6
TABLE_V = {"LogoPos": {"actual": 91.0, "bright": 85.8, "gaussian": 84.0, "sharp": 84.9},
           "Face": {"actual": 96.9, "dim": 94.7, "gaussian": 93.6, "grayscale": 92.7},
           "OCR": {"actual": 98.5, "grayscale": 99.2, "dim": 97.0, "blurred": 97.5}}                 # Table V p.7
KAPPA = {"gpt-4.1": {"Face": 0.1303}, "gemini-2.5-pro": {"Face": 0.9460}}                         # Fig 4 p.6
FLOOR, RATIOS = {"Face": 90.0, "LogoPos": 85.0, "OCR": 95.0}, (0.5625, 1.0, 1.3333, 1.7778)
OVERFLOW_MAX, KAPPA_FLOOR = 1.5, 0.60   # 门限落在实测 Claude 1.04% 与 GPT-4o 1.85% 之间；κ<0.6 不足 substantial


def pick_ratio(w, h):
    """先超配再裁切：取 ≥ 目标宽高比的最小支持值，无解交人工（BannerAgency §3.2）。"""
    fits = [r for r in RATIOS if r >= w / h]
    return min(fits) if fits else None


def spec_fails(spec):
    out = []
    if spec["overflow"] / spec["elements"] * 100 > OVERFLOW_MAX:
        out.append("canvas_overflow")      # 分母用元素数，不用设计数
    if spec["textfree_attempts"] >= 5:
        out.append("textfree_to_human")    # Algorithm 1：attempts 到 5 转人工
    if pick_ratio(spec["w"], spec["h"]) is None:
        out.append("no_cover_ratio")       # 16:9 与 9:16 之间无合法缩放路径
    return out


def acceptance_sheet(req, reported, spec, judge):
    got = [a for a in req if a in reported]
    gaps = [a for a in req if a not in reported]                     # 缺项记为未覆盖，不算通过
    b = [a for a in got if min(TABLE_V[a].values()) < FLOOR[a]]      # 门限取扰动集最差值
    u = [a for a in got if a in KAPPA[judge] and KAPPA[judge][a] < KAPPA_FLOOR]
    s = spec_fails(spec)
    human = bool(gaps or u or "textfree_to_human" in s or "no_cover_ratio" in s)
    return {"state": "human_review" if human else ("reject" if b or s else "pass"),
            "gaps": gaps, "brand_fails": b, "spec_fails": s, "judge_fails": u,
            "child": {a: max(TABLE_IV, key=lambda m: TABLE_IV[m][a]) for a in got},   # child 按属性分路由
            "worst": {a: min(TABLE_V[a].values()) for a in got}, "ratio": pick_ratio(spec["w"], spec["h"])}


REQ = ["Face", "LogoPos", "OCR"]
OK = {"overflow": 8, "elements": 1000, "textfree_attempts": 3, "w": 1200, "h": 675}
base = acceptance_sheet(REQ, REQ, OK, "gemini-2.5-pro")
assert base["child"] == {"Face": "gemini-2.5-flash", "LogoPos": "gpt-4.1", "OCR": "gpt-4.1"}
assert acceptance_sheet(REQ, REQ, OK, "gpt-4.1")["child"]["Face"] == "gemini-2.5-flash"   # 裁判不换 child 路由
assert base["worst"] == {"Face": 92.7, "LogoPos": 84.0, "OCR": 97.0}                       # 最差值，非基线单点
assert base["brand_fails"] == ["LogoPos"] and base["state"] == "reject"
assert sum(TABLE_V["LogoPos"].values()) / 4 >= FLOOR["LogoPos"]                            # 均值口径会静默放行
assert base["judge_fails"] == [] and acceptance_sheet(REQ, REQ, OK, "gpt-4.1")["judge_fails"] == ["Face"]
assert acceptance_sheet(["Face"], ["Face"], OK, "gpt-4.1")["state"] == "human_review"      # 裁判失格不判拒审
assert acceptance_sheet(REQ, REQ[:2], OK, "gemini-2.5-pro")["state"] == "human_review"     # 缺项交人工
assert acceptance_sheet(["Face", "OCR"], ["Face", "OCR"], OK, "gemini-2.5-pro")["state"] == "pass"
assert pick_ratio(1600, 900) == 1.7778 and pick_ratio(1080, 1920) == 0.5625 and pick_ratio(3000, 1000) is None
assert spec_fails(OK) == [] and spec_fails({**OK, "overflow": 41, "elements": 2220}) == ["canvas_overflow"]
assert spec_fails({**OK, "overflow": 26, "elements": 2510}) == [] and spec_fails({**OK, "textfree_attempts": 5}) == ["textfree_to_human"]
print(f"state={base['state']} brand_fails={base['brand_fails']} face_child={base['child']['Face']}")
print("[✓] 品牌×渠道规格素材验收门测试通过")
```

运行：`python3 -I -W error` 三跑与 `PYTHONHASHSEED=<1|7|42> python3 -S -W error` 定盐三跑，stdout MD5 均为 `a9a1e5f998ec1f8352b0ecc465954740`、退出码 0、stderr 0 字节，结论是**输出与哈希盐无关**（不是「三颗种子一致」）。原记的 `-X hashseed=<1|7|42>` 在本机 CPython 3.12.13 钉不住种子——`hashseed` 与 `hash_seed` 都不是被识别的 `-X` 键，未知键被静默收下只落进 `sys._xoptions`，字符串哈希仍每进程随机，所以那「三跑」实为三次随机盐跑。定盐只能走环境变量且必须去掉 `-I`（`-I` 隐含 `-E`，会屏蔽 `PYTHONHASHSEED`；跳过站点改用 `-S`）；`-I` 已含 `-E`（隔离用户环境与站点目录），本模板只用标准库与字面数据、不依赖 `hash()`、无 set 迭代参与输出序，故不受盐影响。

## ④ 技能关联

- **上游规格来源**：[[Skill-Visual-Creative-Brief-Scene-Specification]] — 创意简报给出的场景与尺寸约束是本门 req 属性清单的输入，缺项在此暴露。
- **前置规则门禁**：[[Skill-Video-Production-Collaboration-Shot-Compliance]] — 镜头级规则门禁管时序，本门补品牌符合度与静态素材规格。
- **可组合**：[[Skill-Cross-Platform-Video-Repurposing]] — 跨渠道重排版必须按本门的超配宽高比与越界断言决定能否复用。
- **下游投放交接**：[[Skill-EndtoEnd-Agentic-Ad-Production-Consistency]] — 广告生产链路只在已过验收门的素材上继续生成变体。
- **可组合**：[[Skill-Brand-Safety-Video-Content-Filter]] — 品牌安全过滤给本门的禁词与调性属性提供判定口径。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：验收成本按论文口径外推——M-PACE child 打标 \$0.0005/图（对照 mother 直评 \$0.0159/图），BannerAgency 四变体摊薄 \$0.043/张，千级素材批次机读验收成本量级在 \$5–50（业务假设，取决于属性数与渠道数）；对照一次渠道拒审返工 0.5–2 人日与投放窗口错期损失，门本身在首月即可回本。更大价值是把「谁放行」变成可追责记录。
- **实施难度**：⭐⭐⭐☆☆；算法是门限与路由，成本在把品牌指南与渠道规格写成机读 req 清单、以及接入素材元素 bbox。
- **优先级**：⭐⭐⭐⭐☆；母婴儿童出镜与功效宣称属高风险维，且已有拒审返工损失的渠道优先落地。
