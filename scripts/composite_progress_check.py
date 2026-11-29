"""Replay test for the composite progress checks: a demo's recorded actions should succeed and turn every
stage of policy.composite.progress() to 1 (PrepareCoffee: lifted, placed, pressed; the other tasks: see there).

    python scripts/composite_progress_check.py --task PrepareCoffee --episodes 3
    python scripts/composite_progress_check.py --task StackBowlsCabinet KettleBoiling --episodes 5

Prints one REPLAY line per demo and a PASS / FAIL line per task (PASS: every replayed demo that succeeds has
all stages at 1, and at least one demo succeeds).
"""
import argparse

from policy import sim
from policy.composite import composite_dir, get_labeler_for, progress, reset_composite, stages_done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", nargs="+", default=["PrepareCoffee"])
    ap.add_argument("--episodes", type=int, default=3)
    a = ap.parse_args()
    for task in a.task:
        ds = composite_dir(task)
        env = sim.make_env(ds, cams=None)
        n_ok, n_full_ok, n_bad = 0, 0, 0
        for ep in range(a.episodes):
            reset_composite(env, ds, ep)
            lab = get_labeler_for(env)
            hist, ok = [], False
            for t, act in enumerate(sim.episode_actions(ds, ep)):
                env.step(sim.lerobot_to_env_action(act[None])[0])
                hist.append(lab.per_step(env, t))
                ok = ok or bool(env._check_success())
            st = progress(lab, hist, env)
            done, n = stages_done(st)
            n_ok += int(ok)
            n_full_ok += int(ok and done == n)
            n_bad += int(ok and done < n)
            print("REPLAY", task, ep, "success", int(ok), st, flush=True)
        verdict = "PASS" if n_ok and not n_bad else "FAIL"
        print(f"{verdict} {task}: {n_ok}/{a.episodes} replays succeed, {n_full_ok} of them with every stage at 1",
              flush=True)
        env.close()


if __name__ == "__main__":
    main()
