"""Re-run policy-alone composite episodes with per-step simulator traces and frames, for failure classification.

Same code path as `python -m policy.composite` (policy.composite.run_chain, same checkpoint, budget and scenes),
plus a diagnosis-only hook that reads the simulator after every step. Simulator state is used for grading and
diagnosis only; nothing here feeds back into the policy.

Per episode it writes OUT/<task>_ep<NN>/:
  trace.npz   per step: t, seg, eef (world), base pos, base yaw, gripper finger qpos, every object's position,
              grasped flag per object (robocasa check_obj_grasped), and every hinge/slide joint qpos of the fixtures
              (sampled every step; small)
  demo.json   per segment, from the demo's own saved simulator states: start/end frame, base pose and eef at
              start and end, the demo's "key point" (eef where the demo first closes the gripper in the segment,
              else at the segment's end), and base displacement within the segment
  chain.json  run_chain's result (same fields as the composite CSV's chain column)
  frames/     left and wrist camera every FRAME_EVERY steps and at each segment end (PNG, side by side)

    python scripts/composite_failure_trace.py --ckpt CKPT --task DeliverStraw --episodes 0 3 6 --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from policy import composite, sim

FRAME_EVERY = 50


def _yaw(q_xyzw) -> float:
    from scipy.spatial.transform import Rotation as R
    return float(R.from_quat(np.asarray(q_xyzw, float)).as_euler("xyz")[2])


def _eef(env) -> np.ndarray:
    return np.array(env.sim.data.site_xpos[env.robots[0].eef_site_id["right"]], float)


def _fingers(env) -> np.ndarray:
    m = env.sim.model
    return np.array([env.sim.data.qpos[m.get_joint_qpos_addr(j)] for j in
                     ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2")], float)


def _fixture_joints(env) -> list[tuple[str, int]]:
    """(name, qpos address) of 1-dof fixture joints (doors, drawers, knobs, handles); robot and free joints excluded."""
    m = env.sim.model
    out = []
    for j in range(m.njnt):
        name = m.joint_id2name(j) or ""
        if m.jnt_type[j] in (2, 3) and not name.startswith(("robot0", "gripper0", "mobilebase0")) \
                and not any(name.startswith(o) for o in env.objects):
            out.append((name, int(m.jnt_qposadr[j])))
    return out


def demo_reference(env, ds: Path, ep: int, segs: list[dict]) -> list[dict]:
    """Base pose and eef at each segment's start and end in the demo, the demo's key point, base displacement."""
    states, _, _ = sim.episode_extras(ds, ep)
    acts = sim.episode_actions(ds, ep)              # LeRobot order; gripper_close is slot 11
    composite.reset_composite(env, ds, ep)

    def at(t):
        env.sim.set_state_from_flattened(states[min(t, len(states) - 1)])
        env.sim.forward()
        o = env._get_observations(force_update=True)
        return {"base": [round(float(x), 4) for x in o["robot0_base_pos"]], "yaw": round(_yaw(o["robot0_base_quat"]), 4),
                "eef": [round(float(x), 4) for x in _eef(env)]}

    out = []
    for g in segs:
        s, e = g["start"], g["start"] + g["len"] - 1
        closes = [t for t in range(s, e + 1) if acts[t, 11] > 0]
        key_t = closes[0] if closes else e
        a, b, kp = at(s), at(e), at(key_t)
        path = [at(t)["base"] for t in range(s, e + 1, 10)] + [b["base"]]
        out.append({"name": g["name"], "lang": g["lang"], "start": s, "end": e, "start_state": a, "end_state": b,
                    "key_t": key_t, "key_closes": bool(closes), "key_eef": kp["eef"],
                    "base_disp": round(float(np.linalg.norm(np.subtract(b["base"], a["base"])[:2])), 4),
                    "base_path_max": round(float(max(np.linalg.norm(np.subtract(p, a["base"])[:2]) for p in path)), 4),
                    "yaw_change": round(float(abs(np.angle(np.exp(1j * (b["yaw"] - a["yaw"]))))), 4)})
    return out


def demo_trace(env, ds: Path, ep: int, out: Path, every: int = 2) -> None:
    """The demo itself in the rollout trace's format (every `every` frames), from its saved simulator states:
    which object it grasps and which fixture joint it moves in each segment, for the classifier."""
    from robocasa.utils import object_utils as OU
    states, _, _ = sim.episode_extras(ds, ep)
    composite.reset_composite(env, ds, ep)
    objs, fx = list(env.objects), _fixture_joints(env)
    rec = {k: [] for k in ("t", "eef", "base", "yaw", "fingers", "obj", "grasped", "fxq")}
    for t in range(0, len(states), every):
        env.sim.set_state_from_flattened(states[t])
        env.sim.forward()
        o = env._get_observations(force_update=True)
        rec["t"].append(t)
        rec["eef"].append(_eef(env))
        rec["base"].append(np.asarray(o["robot0_base_pos"], float))
        rec["yaw"].append(_yaw(o["robot0_base_quat"]))
        rec["fingers"].append(_fingers(env))
        rec["obj"].append([env.sim.data.body_xpos[env.obj_body_id[n]].copy() for n in objs])
        rec["grasped"].append([bool(OU.check_obj_grasped(env, n)) for n in objs])
        rec["fxq"].append([env.sim.data.qpos[a] for _, a in fx])
    np.savez_compressed(out / "demo_trace.npz", **{k: np.asarray(v) for k, v in rec.items()},
                        objs=np.array(objs), fx_names=np.array([n for n, _ in fx]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    ap.add_argument("--budget", default="horizon", choices=["demo", "horizon"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--demo-only", action="store_true", help="only write demo_trace.npz (no policy, no rendering)")
    args = ap.parse_args()
    from PIL import Image

    if args.demo_only:
        ds = composite.composite_dir(args.task)
        env = sim.make_env(ds, cams=None)
        for ep in args.episodes:
            d = Path(args.out) / f"{args.task}_ep{ep:02d}"
            d.mkdir(parents=True, exist_ok=True)
            demo_trace(env, ds, ep, d)
            print("demo", args.task, ep, flush=True)
        env.close()
        return

    from policy.run_skill import _runner, default_device
    _runner(args.ckpt, default_device())             # policy before env, as policy.composite
    ds = composite.composite_dir(args.task)
    cfg_p = Path(args.ckpt).parent / "config.json"
    ck_cams = json.loads(cfg_p.read_text()).get("cams", ["left", "right"]) if cfg_p.exists() else ["left", "right"]
    cams = list(dict.fromkeys(list(ck_cams) + ["left", "right", "wrist"]))
    env = sim.make_env(ds, cams=cams)
    for ep in args.episodes:
        d = Path(args.out) / f"{args.task}_ep{ep:02d}"
        (d / "frames").mkdir(parents=True, exist_ok=True)
        segs = [g for g in composite.subtask_segments(ds, ep) if "task complete" not in g["lang"].lower()]
        ref = demo_reference(env, ds, ep, segs)
        (d / "demo.json").write_text(json.dumps(ref, indent=1))
        objs = list(env.objects)
        rec = {k: [] for k in ("t", "seg", "eef", "base", "yaw", "fingers", "obj", "grasped", "fxq")}
        state = {"fx": None, "last_seg": 0}

        def snap(env_, name):
            o = env_._get_observations(force_update=False)
            im = np.concatenate([sim.images(o, ["left"])[0], sim.images(o, ["wrist"])[0]], axis=1)
            Image.fromarray(im).save(d / "frames" / f"{name}.png")

        def trace(env_, t, k):
            if state["fx"] is None:
                state["fx"] = _fixture_joints(env_)
            o = env_._get_observations(force_update=False)
            rec["t"].append(t)
            rec["seg"].append(k)
            rec["eef"].append(_eef(env_))
            rec["base"].append(np.asarray(o["robot0_base_pos"], float))
            rec["yaw"].append(_yaw(o["robot0_base_quat"]))
            rec["fingers"].append(_fingers(env_))
            rec["obj"].append([env_.sim.data.body_xpos[env_.obj_body_id[n]].copy() for n in objs])
            g = []
            for n in objs:
                try:
                    from robocasa.utils import object_utils as OU
                    g.append(bool(OU.check_obj_grasped(env_, n)))
                except Exception:
                    g.append(False)
            rec["grasped"].append(g)
            rec["fxq"].append([env_.sim.data.qpos[a] for _, a in state["fx"]])
            if k != state["last_seg"]:              # first step of a new segment: frame at the seam
                state["last_seg"] = k
                snap(env_, f"t{t:05d}_s{k}_seam")
            elif t % FRAME_EVERY == 0:
                snap(env_, f"t{t:05d}_s{k}")

        composite.reset_composite(env, ds, ep)       # run_chain resets again; this one only clears demo_reference
        snap(env, "t00000_start")
        r = composite.run_chain(env, ds, ep, args.ckpt, budget=args.budget, trace=trace)
        snap(env, f"t{r['steps']:05d}_end")
        np.savez_compressed(d / "trace.npz", **{k: np.asarray(v) for k, v in rec.items()},
                            objs=np.array(objs), fx_names=np.array([n for n, _ in (state["fx"] or [])]))
        (d / "chain.json").write_text(json.dumps({k: v for k, v in r.items()}, indent=1, default=str))
        print(args.task, ep, r["success"], r["progress"], r["steps"], flush=True)
    env.close()


if __name__ == "__main__":
    main()
