"""Warmup / constant lr schedule, scheduler resume, and the noise-shifted time sampler (litreview 47)."""
import math
import types

import pytest

torch = pytest.importorskip("torch")   # CI runs without torch; full runs use the dem env

from policy.model import set_time_sampler, shifted_sample_rt
from policy.train import lr_lambda, parse_args


def test_args_aliases():
    a = parse_args(["--out", "x", "--warmup-steps", "2000", "--lr-schedule", "constant", "--grad-accum", "4",
                    "--time-sampler", "shift4"])
    assert (a.warmup, a.lr_schedule, a.grad_accum, a.time_sampler) == (2000, "constant", 4, "shift4")
    b = parse_args(["--out", "x"])
    assert (b.warmup, b.lr_schedule, b.grad_accum, b.time_sampler) == (0, "cosine", 1, "logitnormal")


def test_lr_lambda():
    assert lr_lambda(0, 20000, 2000, "constant") == 1 / 2000
    assert lr_lambda(999, 20000, 2000, "constant") == 0.5
    for s in (2000, 5000, 19999, 25000):
        assert lr_lambda(s, 20000, 2000, "constant") == 1.0
    assert lr_lambda(2000, 20000, 2000, "cosine") == 1.0
    assert math.isclose(lr_lambda(11000, 20000, 2000, "cosine"), 0.5)
    assert lr_lambda(20000, 20000, 2000, "cosine") == 0.0
    assert lr_lambda(0, 5000, 0) == 1.0           # old default unchanged


def _opt_sched(schedule):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([{"params": [p], "lr": 1e-4}, {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 5e-5}])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_lambda(s, 100, 10, schedule))
    return opt, sch


def test_scheduler_resume_keeps_position():
    for schedule in ("constant", "cosine"):
        opt, sch = _opt_sched(schedule)
        for _ in range(7):
            opt.step(); sch.step()
        state = sch.state_dict()
        opt2, sch2 = _opt_sched(schedule)
        opt2.load_state_dict(opt.state_dict()); sch2.load_state_dict(state)
        for _ in range(30):
            opt.step(); sch.step(); opt2.step(); sch2.step()
            assert [g["lr"] for g in opt.param_groups] == [g["lr"] for g in opt2.param_groups]
        if schedule == "constant":     # held at each group's base lr after warmup
            assert [g["lr"] for g in opt.param_groups] == [1e-4, 5e-5]


def test_shifted_sampler():
    torch.manual_seed(0)
    obj = types.SimpleNamespace(ratio=0.5)
    r, t = shifted_sample_rt(obj, 400_000, "cpu")
    assert (r <= t).all() and (t <= 1).all() and (r >= 0).all()
    eq = r == t
    assert abs(eq.float().mean() - 0.5) < 0.01
    # single draw on r = t rows: P(t > 0.9) = P(u < 0.4 / 1.3) = 0.3077, median t = 0.8
    assert abs((t[eq] > 0.9).float().mean() - 0.4 / 1.3) < 0.01
    assert abs(t[eq].median() - 0.8) < 0.01
    # r != t rows: t = max of two draws
    assert abs((t[~eq] > 0.9).float().mean() - (1 - (1 - 0.4 / 1.3) ** 2)) < 0.01


def test_set_time_sampler_patches_objective():
    from dem.head import MeanFlowObjective
    pol = types.SimpleNamespace(objective=MeanFlowObjective(ratio_r_eq_t=0.5))
    torch.manual_seed(0)
    _, t0 = pol.objective.sample_rt(100_000, "cpu")
    set_time_sampler(pol, "shift4")
    _, t1 = pol.objective.sample_rt(100_000, "cpu")
    assert (t0 > 0.9).float().mean() < 0.05 < 0.3 < (t1 > 0.9).float().mean()
    set_time_sampler(types.SimpleNamespace(), "shift4")       # no objective: no-op
