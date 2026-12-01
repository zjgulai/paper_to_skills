"""#5 收尾：给 6 张完好卡补 ps_override 行（数字全部取自各卡 ②/⑤ 原文，不另造）。

其余 5 张（4 thin + 1 prod-sync 空壳）不补——thin 卡应先补内容、空壳卡无原文可引用。
"""
import pathlib
import shutil
import sys

P = pathlib.Path("/Users/pray/project/paper_to_skills/paper2skills-skills/playbook-generator/"
                 "scripts/config/skill_ps_override.yaml")
BACKUP = pathlib.Path("/Users/pray/project/paper_to_skills/archive/p5-ps-fill-2026-10-03")
BACKUP.mkdir(parents=True, exist_ok=True)
shutil.copy2(P, BACKUP / P.name)

LINES = {
    "Skill-Geo-Incrementality-DML":
        '投放负责人面临"平台报表 ROAS 虚高、预算按错误口径分配"——Geo 级 DML 用交叉拟合还原因果增量'
        '（示例：平台报 6.8× 而真实差 3 倍），据此削减 40% 无效 SP 预算、利润率提升 8 个百分点',
    "Skill-Privacy-Preserving-Ad-Measurement":
        '广告分析师面临"要出聚合报表又不能碰用户级数据"——差分隐私测量在预算内完成效果分析，'
        '月成本 3200 元、首期集成 8 万、ROI 周期 4 个月，且符合 PIPL 匿名化与 GDPR 第 32 条',
    "Skill-LLM-Review-Manipulation-Detection":
        '风控运营面临"LLM 批量生成的虚假评论绕过传统 NLP 检测"——半监督图检测只要 1% 标注即可识别评论团伙，'
        '月成本约 3200 元、ROI 2.5 倍、月均挽回损失 8 万元',
    "Skill-ReAct-Agent-Data-Analysis":
        '经营分析师面临"缺货误判让断货与超储同时发生"——ReAct 智能体把多源数据串成可追溯推理链，'
        '按德国站奶粉线月均 GMV 180 万测算，每季度少一次误判断货年化保住 60~90 万销售额',
    "Skill-Supply-Chain-Carbon-Risk-GCN":
        '供应链负责人面临"CBAM 碳关税与供应商停产改造同时逼近"——碳风险 GCN 提前 12~18 个月点名高风险供应商，'
        '示例避开断货损失约 $180K、规避年化 CBAM 税费 >$220K',
    "Skill-Tool-Augmented-LLM-SQL":
        '数据分析师面临"业务方高频提数挤占分析时间"——工具增强的 LLM-SQL 把自然语言取数自动化，'
        '按每月 300 次、每次省 20 分钟测算，年化节省 12~18 万人力',
}

text = P.read_text(encoding="utf-8")
if not text.endswith("\n"):
    text += "\n"
added, skipped = [], []
for k, v in LINES.items():
    if f"\n{k}:" in "\n" + text:
        skipped.append(k)
        continue
    text += "%s: %s\n" % (k, v)
    added.append(k)
P.write_text(text, encoding="utf-8")

# 回读校验：逐行能被 YAML 解析且键数增加
import yaml  # noqa: E402
data = yaml.safe_load(P.read_text(encoding="utf-8"))
sys.path.insert(0, "/Users/pray/project/paper_to_skills/paper2skills-skills/playbook-generator/scripts")
import yaml as _y  # 再读一次确认
print("补入 %d 行：%s" % (len(added), [a.replace("Skill-", "") for a in added]))
if skipped:
    print("已存在跳过：", skipped)
print("YAML 解析键数 =", len(data), "（补前 1327）")
for k in LINES:
    print("   回读 %-46s %s" % (k.replace("Skill-", ""), (data.get(k) or "")[:60]))
