"""规则运营、实机动作屏蔽、预设保护与推理失败的离线回归。"""
from unittest.mock import Mock

import pytest

from agent.main import StrongholdAgentController
from agent.onnx_brain import (
    ACT_BUY_START, ACT_END_BALANCED, ACT_FREEZE, ACT_REFRESH, ACT_SELL_START,
    BENCH_CAPACITY, OnnxStrongholdBrain, ShopCard, UnitInst,
)


@pytest.fixture
def brain():
    b = OnnxStrongholdBrain(brain_mode="rule", focus_faction="炎")
    b.env.round_num = 5
    b.env.money = 1
    b.env.upgrade_cost = 9
    b.env.level = 3
    return b


def unit(brain, name):
    return UnitInst(spec=brain.env.catalog.operators[name], elite=False)


def put(brain, name, price, slot=0):
    spec = brain.env.catalog.operators[name]
    card = ShopCard(slot=slot, kind="operator", name=name, tier=spec.tier, price=price, op_spec=spec)
    brain.env.shop[slot] = card
    return card


def preset(brain, *, sell=True):
    brain.set_custom_preset({
        "name": "测试阵容", "mode": "strict", "auto_sell_non_preset": sell,
        "units": [{"name": "截云", "priority": "must", "col": 1, "row": 0}],
        "reserve_ops": ["伊桑"],
    })


def test_real_proceeds_before_auto_sell_even_when_full(brain):
    preset(brain)
    env = brain.env
    put(brain, "截云", 4)
    env.board = [unit(brain, "烈夏") for _ in range(env.deploy_cap)]
    env.bench = [unit(brain, "银灰") for _ in range(BENCH_CAPACITY)]
    assert brain._find_preset_buy_action(env.action_mask()) is None
    env.bench[3] = unit(brain, "温蒂")
    assert brain.predict_action()[0] == ACT_SELL_START + 3
    assert "收回 3 金" in brain.last_decision["reason"]


def test_fund_purchase_uses_only_available_sales_and_leaves_buy_step(brain):
    env = brain.env
    env.bench = [unit(brain, "霜叶"), unit(brain, "温蒂")]
    mask = env.action_mask()
    mask[ACT_SELL_START + 1] = False
    assert brain.teacher._fund_purchase(env, mask, "炎", 3) == -1
    env.steps_this_round = 43
    assert brain.teacher._fund_purchase(env, env.action_mask(), "炎", 3) == ACT_SELL_START + 1
    env.steps_this_round = 44
    assert brain.teacher._fund_purchase(env, env.action_mask(), "炎", 1) == -1


def test_blocked_shop_slot_cannot_trigger_funding_or_persist(brain):
    preset(brain)
    env = brain.env
    card = put(brain, "截云", 3)
    env.bench = [unit(brain, "温蒂")]
    assert brain._find_preset_buy_action(env.action_mask())[0] == ACT_SELL_START
    with pytest.MonkeyPatch.context() as patch:
        def check(_env):
            assert card.bought and not _env.action_mask()[ACT_BUY_START]
            raise RuntimeError("interrupt")
        patch.setattr(brain.teacher, "select_action", check)
        with pytest.raises(RuntimeError, match="interrupt"):
            brain.predict_live_action({ACT_BUY_START})
    assert not card.bought and "action_mask" not in env.__dict__


def test_must_buy_survives_onnx_failure_and_resets(brain):
    preset(brain)
    put(brain, "截云", 1, slot=4)
    brain.session = Mock()
    brain.session.run.side_effect = RuntimeError("session failed")
    assert brain.predict_action()[0] == ACT_BUY_START + 4
    assert brain.session is None and "截云" in brain.last_decision["label"]
    brain.reset_for_new_match()
    assert not brain.last_decision


def test_locked_critical_card_not_lost_to_free_roll(brain):
    env = brain.env
    env.board = [unit(brain, "截云")]
    env.bench = [unit(brain, "截云")]
    env.free_refreshes = 1
    put(brain, "截云", 3)
    assert brain.predict_action()[0] == ACT_FREEZE
    assert "保留" in brain.last_decision["reason"]
    env.frozen = True
    assert brain.predict_action()[0] not in (ACT_FREEZE, ACT_REFRESH)


def test_preset_applies_to_emergency_sale_paths(brain):
    ctrl = StrongholdAgentController(data_dir=brain.data_dir)
    ctrl.live_bench_slots = [(0, "截云"), (2, "伊桑"), (3, "霜叶")]
    preset(brain, sell=False)
    assert ctrl._choose_bench_sale(brain, [0, 1, 2, 3], "rule:auto") is None
    preset(brain)
    assert ctrl._choose_bench_sale(brain, [0, 1, 2], "rule:auto") is None
    assert ctrl._choose_bench_sale(brain, [0, 1, 2, 3], "rule:auto") == (3, "霜叶")


def test_no_legal_sale_in_full_promo_preserves_reserve(brain):
    preset(brain)
    env = brain.env
    env.board = [unit(brain, "烈夏") for _ in range(env.deploy_cap)]
    env.bench = [unit(brain, "伊桑")]
    # Only one bench identity is verified. All other slots are blocked by live recognition.
    env.bench.extend(unit(brain, "霜叶") for _ in range(BENCH_CAPACITY - 1))
    env._saved_shop_before_promo = env.shop.copy()
    put(brain, "诗怀雅", 0)
    blocked = {ACT_SELL_START + i for i in range(1, BENCH_CAPACITY)}
    assert brain.predict_live_action(blocked)[0] == ACT_END_BALANCED
    assert "禁卖保护" in brain.last_decision["reason"]


@pytest.mark.parametrize("tile", [False, True])
def test_complete_match_action_legality(brain, tile):
    from env import StrongholdRLEnv
    env = StrongholdRLEnv(data_dir=brain.data_dir, seed=33, enable_tile_placement=tile)
    env.reset(seed=33)
    for _ in range(1200):
        action = brain.teacher.select_action(env)
        assert env.action_mask()[action] and brain.teacher.last_reason
        _, _, done, truncated, _ = env.step(action)
        if done or truncated:
            return
    pytest.fail("规则未能结束对局")
