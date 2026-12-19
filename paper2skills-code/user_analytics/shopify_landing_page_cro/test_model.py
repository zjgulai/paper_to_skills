"""落地页 CRO 的确定性测试：后验更新、排名与 UTM 路由。"""
import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from model import LandingPageBayesianOptimizer, ShopifyUTMPersonalizer


def make_optimizer():
    return LandingPageBayesianOptimizer({"headline": ["A", "B"]})


def test_configs_and_prior_conversion_rate():
    opt = make_optimizer()
    assert opt.configs == [("A",), ("B",)]
    stats = opt.get_conversion_rate(("A",))
    assert stats["mean"] == 0.5
    assert stats["impressions"] == 0
    assert stats["conversions"] == 0
    assert stats["ci_95"][0] < 0.5 < stats["ci_95"][1]


def test_update_changes_posterior_and_ranking():
    opt = make_optimizer()
    for _ in range(5):
        opt.update(("A",), True)
    for _ in range(3):
        opt.update(("B",), False)
    a = opt.get_conversion_rate(("A",))
    b = opt.get_conversion_rate(("B",))
    assert a["mean"] == 6 / 7
    assert b["mean"] == 1 / 5
    assert (a["impressions"], a["conversions"]) == (5, 5)
    assert opt.get_best_config()[0] == ("A",)
    assert [c for c, _ in opt.get_ranking(top_n=1)] == [("A",)]


def test_empty_history_is_a_tie_and_select_config_returns_known_config():
    opt = make_optimizer()
    assert opt.get_best_config()[0] in opt.configs
    assert opt.select_config() in opt.configs
    assert len(opt.get_ranking(top_n=1)) == 1


def test_utm_routing_and_unknown_source_fallback():
    personalizer = ShopifyUTMPersonalizer()
    assert personalizer.get_config("email_blast")["headline"] == "老客专属升级优惠"
    assert personalizer.get_config("google", "loyalty_vip")["headline"] == "老客专属升级优惠"
    assert personalizer.get_config("TikTok")["headline"] == "夜晚安心，妈妈放心睡"
    assert personalizer.get_config("instagram")["hero_style"] == "lifestyle"
    assert personalizer.get_config("google_brand")["hero_style"] == "product_specs"
    assert personalizer.get_config("unknown") == personalizer.SOURCE_CONFIGS["tiktok"]


if __name__ == "__main__":
    test_configs_and_prior_conversion_rate()
    test_update_changes_posterior_and_ranking()
    test_empty_history_is_a_tie_and_select_config_returns_known_config()
    test_utm_routing_and_unknown_source_fallback()
    print("OK")
