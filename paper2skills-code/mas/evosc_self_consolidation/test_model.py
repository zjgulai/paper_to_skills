"""EvoSC 自我巩固确定性测试。"""
from .model import (
    AgentTrajectory,
    CompactPromptToken,
    ContrastiveReflector,
    ErrorPattern,
    OutcomeType,
    SelfConsolidator,
    Step,
)


def _trajectory(task, action, outcome):
    return AgentTrajectory(
        task=task,
        steps=[Step(action=action, observation="观察到库存不足")],
        outcome=outcome,
    )


def test_inject_into_prompt_empty_boundary():
    token = CompactPromptToken(content="")
    assert token.inject_into_prompt("基础提示") == "基础提示"
    assert "[进化经验]" in CompactPromptToken(content="经验A").inject_into_prompt("基础提示")


def test_reflect_finds_first_divergence():
    success = _trajectory("补货", "转人工", OutcomeType.SUCCESS)
    failure = _trajectory("补货", "自动拒绝", OutcomeType.FAILURE)
    pattern = ContrastiveReflector().reflect(success, failure)
    assert pattern.trigger == "当观察到: 观察到库存不足"
    assert pattern.wrong_action == "自动拒绝"
    assert pattern.correct_action == "转人工"
    assert pattern.confidence == 0.85


def test_consolidate_empty_and_token_cap():
    consolidator = SelfConsolidator(max_tokens=2)
    assert consolidator.consolidate([]).content == ""
    patterns = [
        ErrorPattern(f"触发{i}", f"错{i}", f"对{i}", confidence=float(i)) for i in range(1, 5)
    ]
    token = consolidator.consolidate(patterns)
    assert token.token_count == 2
    lines = token.content.splitlines()
    assert "触发4" in lines[0]
    assert "触发1" in lines[-1]
    assert token.source_patterns[0].startswith("触发4")
