"""DQN 购买意图预测测试（需要 numpy/pandas/torch）。"""
import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
torch = pytest.importorskip("torch")

# 包的 __init__.py 会提前 import model；按文件路径加载以跳过其副作用
_spec = importlib.util.spec_from_file_location("_dqn_model", Path(__file__).with_name("model.py"))
model = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model)
AIPLPurchaseScorer = model.AIPLPurchaseScorer
DQNPurchasePredictor = model.DQNPurchasePredictor
ExperienceReplayBuffer = model.ExperienceReplayBuffer
UserSession = model.UserSession


def _session(uid: str, has_purchase: bool) -> UserSession:
    return UserSession(
        user_id=uid,
        session_id=f"S-{uid}",
        features=np.ones(4),
        sequence=[1, 2, 3],
        has_purchase=has_purchase,
        timestamp=pd.Timestamp("2024-01-01"),
    )


def _small_predictor() -> DQNPurchasePredictor:
    return DQNPurchasePredictor(input_dim=6, seq_length=3, hidden_dim=4, batch_size=2)


def test_replay_buffer_capacity_and_sample_shapes():
    buffer = ExperienceReplayBuffer(capacity=2)
    for i in range(3):
        buffer.push(np.ones(2) * i, i, float(i), np.zeros(2), i == 2)
    assert len(buffer) == 2  # deque(maxlen=2) 淘汰最旧记录
    states, actions, rewards, next_states, dones = buffer.sample(10)
    assert states.shape == (2, 2)
    assert actions.shape == (2,)
    assert rewards.shape == (2,)
    assert next_states.shape == (2, 2)
    assert dones.shape == (2,)
    assert ExperienceReplayBuffer().sample(1)[0].shape == (0,)


def test_preprocess_session_padding_and_action_range():
    predictor = _small_predictor()
    state = predictor.preprocess_session(_session("u1", True))
    assert state.shape == (3, 6)  # seq_length x input_dim
    np.testing.assert_array_equal(state[0, :4], np.ones(4))
    assert state[0, 4 + 1] == 1.0  # 行为 1 的 one-hot 位置
    np.testing.assert_array_equal(state[2], np.zeros(6))  # 短序列补零

    predictor.epsilon = 0.0  # 关闭探索，强制走 Q 网络分支
    action = predictor.select_action(state, training=True)
    assert action in (0, 1)


def test_train_step_boundary_and_predict_contract():
    predictor = _small_predictor()
    assert predictor.train_step() is None  # 回放区不足 batch_size 时不训练
    for i in range(4):
        predictor.replay_buffer.push(np.ones(6), i % 2, 1.0, np.ones(6), 0.0)
    loss = predictor.train_step()
    assert loss is not None and loss >= 0.0
    assert predictor.epsilon < 1.0  # 训练后探索率衰减

    result = predictor.predict(_session("u1", True))
    assert 0.0 <= result["purchase_probability"] <= 1.0
    assert result["predicted_action"] in (0, 1)
    assert len(result["q_values"]) == 2
    assert result["confidence"] in ("high", "medium", "low")

    scorer = AIPLPurchaseScorer(predictor)
    scored = scorer.score_session(_session("u1", True))
    assert scored["user_id"] == "u1"
    assert scored["aipr_stage"] in ("Awareness", "Interest", "Purchase-High", "Purchase-Med", "Purchase-Low")
    assert 1 <= scored["urgency_score"] <= 10
