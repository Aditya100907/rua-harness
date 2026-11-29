"""NavigateKitchen diagnostics (STANDING_ORDERS "More avenues" item 6: why NavigateKitchen is 0%).

Three checks, CPU or GPU:

  replay   the demo's recorded actions through `sim.lerobot_to_env_action`, scored two ways: with the target
           `env.target_pos` as left by `sim.reset_to_episode`, and with the target recomputed from the loaded
           scene. `reset_to_episode` calls `env.reset()` (which samples a fresh kitchen and computes the target
           pose from it) and then loads the demo's XML without re-running `_setup_kitchen_references`, so the
           target pose of a counter accessory (coffee machine, kettle, stand mixer, toaster oven) is stale.
  rollout  the policy in seeded scenes (as policy/eval.py), logging the base pose every step: start and final
           distance to the target pose, the closest approach, path length, heading error, and the fraction of
           steps in base mode. Seeded resets build the scene and the target together, so the check is valid.
  (open loop: use policy/openloop_check.py --task NavigateKitchen; its per_dim_mae covers the base dims 0-2.)

    python -m policy.nav_check replay --n 20
    python -m policy.nav_check rollout --ckpt CKPT --episodes 10 --out runs/nav_check/rollout.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy import paths, sim

TASK = "NavigateKitchen"


def base_pose(env) -> tuple[np.ndarray, float]:
    import robosuite.utils.transform_utils as T
    rid = env.sim.model.body_name2id("mobilebase0_base")
    yaw = T.mat2euler(np.array(env.sim.data.body_xmat[rid]).reshape(3, 3))[2]
    return np.array(env.sim.data.body_xpos[rid][:2]), float(yaw)


def sync_target(env) -> None:
    """Recompute env.target_pos/target_ori from the fixture poses actually in the simulator."""
    import robosuite.utils.transform_utils as T
    from robocasa.utils import env_utils as EnvUtils
    for f in env.fixtures.values():
        try:
            bid = env.sim.model.body_name2id(f.root_body)
        except Exception:
            continue
        f.set_pos(np.array(env.sim.data.body_xpos[bid]))
        if hasattr(f, "set_euler"):
            f.set_euler(T.mat2euler(np.array(env.sim.data.body_xmat[bid]).reshape(3, 3)))
    env.target_pos, env.target_ori = EnvUtils.compute_robot_base_placement_pose(env, env.target_fixture)


def target_errors(env) -> tuple[float, float]:
    p, y = base_pose(env)
    return float(np.linalg.norm(env.target_pos[:2] - p)), float(np.cos(env.target_ori[2] - y))


def cmd_replay(a) -> None:
    ds = paths.task_dir(TASK)
    env = sim.make_env(ds, cams=None)
    ok_stale = ok_sync = 0
    rows = []
    for ep in range(a.start, a.start + a.n):
        sim.reset_to_episode(env, ds, ep)
        stale_t, stale_o = env.target_pos.copy(), env.target_ori.copy()
        sync_target(env)
        shift = float(np.linalg.norm(stale_t[:2] - env.target_pos[:2]))
        acts = sim.lerobot_to_env_action(sim.episode_actions(ds, ep))
        s_sync = s_stale = False
        for act in acts:
            env.step(act)
            s_sync = s_sync or bool(env._check_success())
            sync_t, sync_o = env.target_pos, env.target_ori
            env.target_pos, env.target_ori = stale_t, stale_o
            s_stale = s_stale or bool(env._check_success())
            env.target_pos, env.target_ori = sync_t, sync_o
        d, c = target_errors(env)
        r = {"episode": ep, "steps": len(acts), "success_synced_target": int(s_sync),
             "success_stale_target": int(s_stale), "stale_target_shift_m": round(shift, 3),
             "final_dist_m": round(d, 3), "final_cos": round(c, 4), "target": env.target_fixture.name}
        rows.append(r)
        ok_sync += s_sync
        ok_stale += s_stale
        print(json.dumps(r), flush=True)
    print(f"REPLAY {TASK}: synced target {ok_sync}/{a.n}, stale target {ok_stale}/{a.n}", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def cmd_rollout(a) -> None:
    import torch
    from policy.eval import PolicyRunner
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runner = PolicyRunner(a.ckpt, device=dev)
    ds = paths.task_dir(TASK)
    env = sim.make_env(ds, cams=sorted(set(runner.cams) | {"left", "right"}), size=256)
    H = a.horizon or paths.horizon(TASK)
    out = Path(a.out) if a.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("")
    for i in range(a.episodes):
        seed = a.seed0 + i
        torch.manual_seed(seed)
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
        instr = env.get_ep_meta().get("lang", "")
        runner.set_task(TASK, instr, env=env)
        p0, y0 = base_pose(env)
        d0, c0 = target_errors(env)
        dists, coss, modes, base_cmd, path = [d0], [c0], [], [], 0.0
        prev, t, success = p0, 0, False
        while t < H and not success:
            chunk = np.asarray(runner.act(obs))[:a.execute]
            for raw in chunk:
                modes.append(float(raw[4]))
                base_cmd.append(raw[:3].tolist())
                obs, _, _, _ = env.step(sim.lerobot_to_env_action(raw))
                t += 1
                p, _ = base_pose(env)
                path += float(np.linalg.norm(p - prev))
                prev = p
                d, c = target_errors(env)
                dists.append(d)
                coss.append(c)
                if env._check_success():
                    success = True
                    break
                if t >= H:
                    break
        dists, coss, bc = np.array(dists), np.array(coss), np.abs(np.array(base_cmd))
        k = int(np.argmin(dists))
        pf, yf = base_pose(env)
        # direction of travel relative to the target: positive = net progress toward it
        r = {"episode": i, "seed": seed, "instruction": instr, "target": env.target_fixture.name,
             "success": int(success), "steps": t,
             "start_dist_m": round(d0, 3), "final_dist_m": round(float(dists[-1]), 3),
             "min_dist_m": round(float(dists[k]), 3), "cos_at_min": round(float(coss[k]), 3),
             "ever_within_0p2": int((dists <= 0.2).any()), "ever_within_0p5": int((dists <= 0.5).any()),
             "ever_pos_and_heading_0p5": int(((dists <= 0.5) & (coss >= 0.98)).any()),
             "net_displacement_m": round(float(np.linalg.norm(pf - p0)), 3), "path_m": round(path, 3),
             "yaw_change_deg": round(float(np.degrees(np.angle(np.exp(1j * (yf - y0))))), 1),
             "frac_base_mode": round(float(np.mean(np.array(modes) > 0)), 3),
             "frac_base_cmd_gt_0p1": round(float(np.mean(bc.max(1) > 0.1)), 3),
             "mean_abs_base_cmd": [round(float(x), 3) for x in bc.mean(0)],
             "steps_to_min": k}
        print(json.dumps(r), flush=True)
        if out:
            with open(out, "a") as f:
                f.write(json.dumps(r) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--n", type=int, default=20)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--out", default="")
    o = sub.add_parser("rollout")
    o.add_argument("--ckpt", required=True)
    o.add_argument("--episodes", type=int, default=10)
    o.add_argument("--seed0", type=int, default=1000)
    o.add_argument("--execute", type=int, default=8)
    o.add_argument("--horizon", type=int, default=0)
    o.add_argument("--device", default=None)
    o.add_argument("--out", default="")
    a = ap.parse_args()
    {"replay": cmd_replay, "rollout": cmd_rollout}[a.cmd](a)


if __name__ == "__main__":
    main()
