"""user_lifecycle_stan 确定性测试：行为预处理、策略映射、AIPL 输出结构。"""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("torch")
from model import AIPLLabelSystem, STANLifecycleModel, UserBehavior
from datetime import datetime, timezone


def _behavior(user_id, event_type="click", category_id=5, baby_stage="0-6m", ts=1000):
    return UserBehavior(
        user_id=user_id,
        event_type=event_type,
        category_id=category_id,
        baby_stage=baby_stage,
        timestamp=datetime.fromtimestamp(ts, tz=timezone.utc),
    )


def test_preprocess_sorts_and_pads_single_behavior():
    system = AIPLLabelSystem(STANLifecycleModel(num_categories=10, embed_dim=16, hidden_dim=16))
    tensor = system._preprocess_behaviors([_behavior("U1", "purchase", 7, "1-3y", 2000)])
    assert tuple(tensor.shape) == (50, 3)
    assert tensor[-1].tolist() == [7, 2, 2]
    assert tensor[0].tolist() == [0, 0, 0]


def test_preprocess_empty_input_is_all_padding():
    system = AIPLLabelSystem(STANLifecycleModel(num_categories=10, embed_dim=16, hidden_dim=16))
    tensor = system._preprocess_behaviors([])
    assert tuple(tensor.shape) == (50, 3)
    assert set(tensor.flatten().tolist()) == {0}


def test_get_strategy_boundaries():
    system = AIPLLabelSystem(STANLifecycleModel(num_categories=10, embed_dim=16, hidden_dim=16))
    assert "品牌教育" in system._get_strategy(0)
    assert "忠诚度维护" in system._get_strategy(3)


def test_predict_stage_output_shape_and_probabilities():
    system = AIPLLabelSystem(STANLifecycleModel(num_categories=10, embed_dim=16, hidden_dim=16))
    result = system.predict_stage([
        _behavior("U2", ts=1000),
        _behavior("U2", "cart", ts=2000),
    ])
    assert result["user_id"] == "U2"
    assert result["stage"] in AIPLLabelSystem.STAGE_NAMES
    assert abs(sum(result["stage_distribution"].values()) - 1.0) < 1e-5
    assert abs(sum(result["task_weights"].values()) - 1.0) < 1e-5
