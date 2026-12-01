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
  goal     information test: a small MLP maps the goal base pose in the robot's frame (hindsight label: the demo's
           final base pose) to the base command, trained on demos 0-449, then driven closed loop in seeded scenes
           with the goal from env.target_pos (an oracle command, as policy/commands_gt.py gives other formats).
           High success here means the DEM policy fails for lack of goal information, not for lack of control.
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
    sim.sync_navigation_target(env)


def target_errors(env) -> tuple[float, float]:
    p, y = base_pose(env)
    return float(np.linalg.norm(env.target_pos[:2] - p)), float(np.cos(env.target_ori[2] - y))


def cmd_replay(a) -> None:
    ds = paths.task_dir(TASK)
    env = sim.make_env(ds, cams=None)
    ok_stale = ok_sync = 0
    rows = []
    for ep in range(a.start, a.start + a.n):
        sim.reset_to_episode(env, ds, ep, sync_target=False)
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


def yaw_of(quat_xyzw) -> float:
    return float(2 * np.arctan2(quat_xyzw[2], quat_xyzw[3]))


def goal_features(pos, yaw, gpos, gyaw) -> np.ndarray:
    d = np.asarray(gpos[:2]) - np.asarray(pos[:2])
    c, s = np.cos(-yaw), np.sin(-yaw)
    dx, dy = c * d[0] - s * d[1], s * d[0] + c * d[1]
    e = gyaw - yaw
    return np.array([dx, dy, np.sin(e), np.cos(e), np.hypot(dx, dy)], np.float32)


def cmd_goal(a) -> None:
    import pandas as pd
    import torch
    ds = paths.task_dir(TASK)
    X, Y, Xh, Yh = [], [], [], []
    for ep in range(500):
        df = pd.read_parquet(next(ds.glob(f"data/*/episode_{ep:06d}.parquet")), columns=["observation.state", "action"])
        st, ac = np.stack(df["observation.state"].to_list()), np.stack(df["action"].to_list())
        gp, gy = st[-1, :2], yaw_of(st[-1, 3:7])
        f = np.stack([goal_features(s[:2], yaw_of(s[3:7]), gp, gy) for s in st])
        (X if ep < a.train_eps else Xh).append(f)
        (Y if ep < a.train_eps else Yh).append(ac[:, :3].astype(np.float32))
    X, Y, Xh, Yh = map(lambda z: torch.as_tensor(np.concatenate(z)), (X, Y, Xh, Yh))
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(5, 256), torch.nn.ReLU(), torch.nn.Linear(256, 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 3), torch.nn.Tanh())
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for it in range(a.iters):
        idx = torch.randint(0, len(X), (1024,))
        loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mae_h = (net(Xh) - Yh).abs().mean(0).numpy()
        mae_mean = (Y.mean(0) - Yh).abs().mean(0).numpy()
    print("GOALNET held-out demo MAE base dims", np.round(mae_h, 3), "mean-action baseline", np.round(mae_mean, 3),
          flush=True)
    env = sim.make_env(ds, cams=None)
    H = a.horizon or paths.horizon(TASK)
    ok = 0
    rows = []
    for i in range(a.episodes):
        seed = a.seed0 + i
        env.rng = np.random.default_rng(seed)
        env.reset()
        d0, _ = target_errors(env)
        success, t = False, 0
        while t < H and not success:
            p, y = base_pose(env)
            f = torch.as_tensor(goal_features(p, y, env.target_pos, float(env.target_ori[2])))[None]
            with torch.no_grad():
                b = net(f)[0].numpy()
            raw = np.zeros(12)
            raw[:3], raw[4], raw[11] = b, 1.0, -1.0
            env.step(sim.lerobot_to_env_action(raw))
            t += 1
            success = bool(env._check_success())
        d, c = target_errors(env)
        ok += success
        r = {"episode": i, "seed": seed, "target": env.target_fixture.name, "success": int(success), "steps": t,
             "start_dist_m": round(d0, 3), "final_dist_m": round(d, 3), "final_cos": round(c, 3)}
        rows.append(r)
        print(json.dumps(r), flush=True)
    print(f"GOALNET {TASK}: {ok}/{a.episodes} with the oracle goal, seeds {a.seed0}..{a.seed0 + a.episodes - 1}",
          flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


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
    g = sub.add_parser("goal")
    g.add_argument("--train-eps", type=int, default=450)
    g.add_argument("--iters", type=int, default=4000)
    g.add_argument("--episodes", type=int, default=20)
    g.add_argument("--seed0", type=int, default=1000)
    g.add_argument("--horizon", type=int, default=0)
    g.add_argument("--out", default="")
    a = ap.parse_args()
    {"replay": cmd_replay, "rollout": cmd_rollout, "goal": cmd_goal}[a.cmd](a)


if __name__ == "__main__":
    main()
