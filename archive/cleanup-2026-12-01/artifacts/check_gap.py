"""给补写 agent 用的单卡检查：确认自己负责的卡不再缺模块。"""
import sys

sys.path.insert(0, "/Users/pray/project/paper_to_skills/paper2skills-skills/playbook-generator/scripts")
import card_structure as cs  # noqa: E402

scn = cs.scan("/Users/pray/project/paper_to_skills/paper2skills-vault")
for stem in sys.argv[1:]:
    stem = stem.strip()
    key = stem if stem.startswith("Skill-") else "Skill-" + stem
    v = scn.get(key)
    print("%-52s 缺模块=%s" % (stem.replace("Skill-", ""), (v or {}).get("missing_modules", "找不到该卡")))
