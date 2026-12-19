"""TimeCMA 各模块的确定性形状与数值契约测试。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("torch")

import torch

from model import (
    CrossModalityAlignment,
    ForecastHead,
    MockLLMBranch,
    PatchEncoder,
    encode_prompt,
)


def test_encode_prompt_is_deterministic_and_unit_norm():
    texts = ["母亲节临近", "正常销售期"]
    v1 = encode_prompt(texts, prompt_dim=16)
    v2 = encode_prompt(texts, prompt_dim=16)
    assert torch.allclose(v1, v2)
    assert tuple(v1.shape) == (2, 16)
    assert torch.allclose(torch.norm(v1, dim=1), torch.ones(2), atol=1e-6)
    assert tuple(encode_prompt([], prompt_dim=8).shape) == (0, 8)


def test_patch_encoder_truncates_to_full_patches():
    torch.manual_seed(0)
    enc = PatchEncoder(seq_len=8, patch_len=4, d_model=16, n_heads=4, n_layers=1)
    out = enc(torch.randn(3, 12, 2))  # 12 → 只取前 8 个时间步
    assert tuple(out.shape) == (3, 16)


def test_llm_branch_output_shape():
    torch.manual_seed(0)
    branch = MockLLMBranch(d_model=16, d_llm=32, prompt_dim=8)
    out = branch(torch.randn(4, 16), torch.randn(4, 8))
    assert tuple(out.shape) == (4, 32)


def test_alignment_and_forecast_head_shapes():
    torch.manual_seed(0)
    align = CrossModalityAlignment(d_model=16, d_llm=32, d_align=16)
    fused, loss = align(torch.randn(2, 16), torch.randn(2, 32))
    assert tuple(fused.shape) == (2, 16)
    assert loss.item() > 0
    head = ForecastHead(d_align=16, pred_len=3, n_vars=2)
    assert tuple(head(fused).shape) == (2, 3, 2)


if __name__ == "__main__":
    test_encode_prompt_is_deterministic_and_unit_norm()
    test_patch_encoder_truncates_to_full_patches()
    test_llm_branch_output_shape()
    test_alignment_and_forecast_head_shapes()
    print("OK")
