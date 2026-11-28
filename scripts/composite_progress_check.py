"""Replay test for the composite progress checks: a demo's recorded actions should score lifted, placed, pressed.

    python scripts/composite_progress_check.py --task PrepareCoffee --episodes 3
"""
import argparse

from policy import sim
from policy.composite import coffee_progress, composite_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="PrepareCoffee")
    ap.add_argument("--episodes", type=int, default=3)
    a = ap.parse_args()
    ds = composite_dir(a.task)
    env = sim.make_env(ds, cams=None)
    from robocasa.utils.subtask_labeling import get_labeler
    for ep in range(a.episodes):
        sim.reset_to_episode(env, ds, ep)
        lab = get_labeler(type(env).__name__)
        lab.setup(env, env.get_ep_meta())
        hist, ok = [], False
        for t, act in enumerate(sim.episode_actions(ds, ep)):
            env.step(sim.lerobot_to_env_action(act[None])[0])
            hist.append(lab.per_step(env, t))
            ok = ok or bool(env._check_success())
        print("REPLAY", a.task, ep, "success", int(ok), coffee_progress(lab, hist), flush=True)
    env.close()


if __name__ == "__main__":
    main()
