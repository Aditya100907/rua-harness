from policy.libero import full_system as F


def test_skill_text_and_lookup():
    k = "KITCHEN_SCENE3_turn_on_the_stove"
    assert F.skill_text(k) == "turn on the stove"
    assert F.skill_by_text("Turn on the stove.") == k
    assert F.skill_by_text("make coffee") is None


def test_plan_ok_order():
    a, b = (F.skill_text(k) for k in F.EXPECTED[3]["steps"])
    assert F.plan_ok(3, [a, b]) and not F.plan_ok(3, [b, a])
    c, d = (F.skill_text(k) for k in F.EXPECTED[0]["steps"])
    assert F.plan_ok(0, [d, c]) and not F.plan_ok(0, [c]) and not F.plan_ok(0, [c, d, c])


def test_place_name():
    assert F.place_name("basket_1_contain_region") == "basket_1"
    assert F.place_name("flat_stove_1_cook_region") == "flat_stove_1"
    assert F.place_name("white_cabinet_1_bottom_region") == "white_cabinet_1_bottom"
