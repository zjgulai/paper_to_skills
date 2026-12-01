"""Focused tests for explicit Skill-card input/output extraction."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location(
    "build_playbook_io_extraction_test",
    SCRIPT_PATH,
)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


class ExtractLabeledIoTests(unittest.TestCase):
    def test_plain_bold_scenario_and_heading_formats(self) -> None:
        body = "\n".join(
            [
                "## ② 母婴出海应用案例",
                "- 数据要求：历史订单与用户特征",
                "- **预期产出**: 每位用户的 CATE",
                "**数据需求**：",
                "- 实验分组标签",
                "预期输出：分层增益报告",
                "### 输入",
                "- 商品基础信息",
                "### 输出",
                "- 投放建议",
            ]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(
            inputs,
            ["历史订单与用户特征", "实验分组标签", "商品基础信息"],
        )
        self.assertEqual(
            outputs,
            ["每位用户的 CATE", "分层增益报告", "投放建议"],
        )

    def test_colon_inside_and_outside_bold_both_parse(self) -> None:
        body = "\n".join(
            [
                "- **数据要求：** 输入在粗体内冒号之后",
                "- **预期产出**：输出在粗体外冒号之后",
            ]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(inputs, ["输入在粗体内冒号之后"])
        self.assertEqual(outputs, ["输出在粗体外冒号之后"])

    def test_all_common_aliases_are_recognized(self) -> None:
        body = "\n".join(
            [
                "- 需要：输入一",
                "- 输入数据：输入二",
                "- 输出数据：输出一",
                "- 交付物：输出二",
                "- 输出：输出三",
            ]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(inputs, ["输入一", "输入二"])
        self.assertEqual(outputs, ["输出一", "输出二", "输出三"])

    def test_nested_multiline_bullets_stop_at_sibling_and_next_label(self) -> None:
        body = "\n".join(
            [
                "- **数据要求**：",
                "  - 面板格式：行=地理单元",
                "    - 干预标记：is_treated=1",
                "  - 季节指数",
                "- 兄弟说明：不是 I/O",
                "- **预期产出**：",
                "  - 增量销量",
                "- **业务价值**：",
                "  - 不应进入输出",
            ]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(
            inputs,
            ["面板格式：行=地理单元", "干预标记：is_treated=1", "季节指数"],
        )
        self.assertEqual(outputs, ["增量销量"])

    def test_code_fences_with_backtick_and_tilde_delimiters_are_skipped(self) -> None:
        body = "\n".join(
            [
                "````markdown",
                "```",
                "- 数据要求：嵌套围栏内的内容",
                "```",
                "````",
                "~~~python",
                "# 输入：Python 注释不是 I/O",
                "~~~",
                "~~~~",
                "- 预期产出：长波浪围栏内容",
                "~~~~",
                "- **数据要求**：真实输入",
                "- **预期产出**：真实输出",
            ]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(inputs, ["真实输入"])
        self.assertEqual(outputs, ["真实输出"])

    def test_unlabeled_guide_lists_are_not_io(self) -> None:
        guide = "\n".join(
            [
                "## ④ 使用指南",
                "- 参数说明",
                "- 调优流程",
                "- 部署建议",
            ]
        )

        self.assertEqual(build_playbook.extract_labeled_io(guide), ([], []))

    def test_label_without_content_yields_empty_field(self) -> None:
        body = "\n".join(
            [
                "- **数据要求**：",
                "## ③ 代码模板",
                "- 无关代码说明",
                "- **预期产出**：",
            ]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(inputs, [])
        self.assertEqual(outputs, [])

    def test_equal_input_and_output_are_both_preserved(self) -> None:
        body = "\n".join(
            [
                "- **数据要求**：同一份特征表",
                "- **预期产出**：同一份特征表",
            ]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(inputs, ["同一份特征表"])
        self.assertEqual(outputs, ["同一份特征表"])

    def test_list_and_item_length_limits(self) -> None:
        long_item = "长" * 260
        body = "\n".join(
            ["- **数据要求**："]
            + [f"  - 输入项 {index}" for index in range(1, 8)]
            + [f"  - {long_item}"]
        )

        inputs, outputs = build_playbook.extract_labeled_io(body)

        self.assertEqual(len(inputs), 5)
        self.assertEqual(inputs[-1], "输入项 5")
        long_inputs, _ = build_playbook.extract_labeled_io(
            "\n".join(["- **数据要求**：", f"  - {long_item}"])
        )
        self.assertEqual(len(long_inputs[0]), 180)
        self.assertEqual(outputs, [])

    def test_non_io_labeled_blocks_end_the_current_field(self) -> None:
        for body, expected in (
            ("### 输出\n- 预测值\n**注意**：仅示例\n- 无关说明", ([], ["预测值"])),
            ("**数据要求**：\n- 输入 A\n- **业务价值**：ROI 示例", (["输入 A"], [])),
            ("**数据要求**：\n- 输入 A\n- **业务价值：** ROI 示例", (["输入 A"], [])),
        ):
            with self.subTest(body=body):
                self.assertEqual(build_playbook.extract_labeled_io(body), expected)

    def test_input_subheadings_and_nested_field_labels_are_retained(self) -> None:
        body = "### 输入\n#### 用户表\n- user_id\n- **数据字段**：event_time\n### 输出\n- 预测值"
        self.assertEqual(
            build_playbook.extract_labeled_io(body),
            (["user_id", "数据字段：event_time"], ["预测值"]),
        )

    def test_inline_prose_mentions_are_not_anchors(self) -> None:
        body = "本方法的核心输入：用户特征，输出：预测值，均写在自然段里。"

        self.assertEqual(build_playbook.extract_labeled_io(body), ([], []))

    def test_build_skills_wires_labels_and_does_not_mutate_source(self) -> None:
        card = "\n".join(
            [
                "---",
                "title: Fixture IO Skill",
                "---",
                "## ① 算法原理",
                "示例算法说明。",
                "## ② 母婴出海应用案例",
                "- **数据要求**：输入甲",
                "- **预期产出**：输出乙",
                "## ④ 使用指南",
                "- 无标签步骤一",
                "- 无标签步骤二",
                "",
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            vault = root / "paper2skills-vault"
            skill_dir = vault / "01-因果推断"
            skill_dir.mkdir(parents=True)
            skill_path = skill_dir / "Skill-Fixture-IO.md"
            skill_path.write_text(card, encoding="utf-8")
            before = skill_path.read_text(encoding="utf-8")
            registry = SimpleNamespace(
                entries=[
                    SimpleNamespace(vault_dir="01-因果推断", key="causal_inference")
                ]
            )
            graph = SimpleNamespace(nodes={})

            with (
                patch.object(build_playbook, "load_domain_registry", return_value=registry),
                patch.object(build_playbook, "iter_skill_files", return_value=[skill_path]),
                patch.object(build_playbook, "detect_code_path", return_value=None),
            ):
                skills = build_playbook.build_skills(root, vault, graph)

            after = skill_path.read_text(encoding="utf-8")

        self.assertEqual(len(skills), 1)
        self.assertEqual(skills[0].inputs, ["输入甲"])
        self.assertEqual(skills[0].outputs, ["输出乙"])
        self.assertNotIn("无标签步骤一", skills[0].inputs + skills[0].outputs)
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()