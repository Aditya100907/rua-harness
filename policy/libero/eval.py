"""Evaluate a DEM checkpoint on LIBERO, mirroring `policy.eval`.

Standard LIBERO protocol: each task's 50 fixed benchmark init states (`get_task_init_states`), episode i
uses init state i; 10 no-op steps first so objects settle; then each control cycle feeds agentview +
wrist (rendered at 128 as in the demos, flipped upright, resized to 256) and the 8-number state,
predicts 16 actions and executes the first 8, until success or the suite's step limit
(`sim.MAX_STEPS`). One CSV row per episode with the columns of results/README.md.

    python -m policy.libero.eval --ckpt CK --suite libero_spatial --episodes 50
    python -m policy.libero.eval --wiring --suite libero_spatial --tasks 0 --episodes 5   # demo actions, no policy
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

from policy import paths
from policy.libero import sim

COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens",
        "cost_usd", "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction"]


class LiberoPolicyRunner:
    """Checkpoint + norm_stats: raw LIBERO obs in, raw 7-number actions out."""

    def __init__(self, ckpt: str, device: str = "cuda", nfe: int = 1):
        import torch
        from policy.data import load_norm_stats
        from policy.model import load_policy
        self.torch, self.device, self.nfe = torch, device, nfe
        self.policy = load_policy(ckpt).to(device).eval()
        d = Path(ckpt).parent
        self.stats = load_norm_stats(d / "norm_stats.json")
        cfg_p = d / "config.json"
        self.cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        self.cams = list(self.cfg.get("cams") or sim.DEFAULT_CAMS)
        c = self.policy.config
        self.spline = None
        if (d / "spline_stats.json").exists():      # B-spline pilot: the head predicts K x 13 spline tokens
            from policy.libero import spline_glue as SG
            self.spline = SG.TokenStats.load(d)
            assert (c.action_dim, c.chunk) == (SG.TOKEN_DIM, SG.N_CTRL), (c.action_dim, c.chunk)
        else:
            assert (c.action_dim, c.proprio_dim) == (sim.ACTION_DIM, sim.STATE_DIM), \
                f"checkpoint has action/proprio dims {(c.action_dim, c.proprio_dim)}, LIBERO needs (7, 8)"
        self.quant = None
        self.format = self.cfg.get("format", "sentence")
        self.objective = self.cfg.get("objective", "meanflow")
        self.z0 = "zero" if self.objective == "mse" else "random"   # regression: the action is -u(0)
        self.env, self.cmd, self.mark_check = None, None, None

    def set_task(self, task: str, instruction: str) -> None:
        from policy.data import task_quantiles
        if task not in self.stats["per_task"]:
            raise KeyError(f"{task} was not in this checkpoint's training tasks")
        self.quant = task_quantiles(self.stats, task)
        self.policy.set_instruction(instruction)

    # ---- points_3d_dist (whole task, arm A) and primitives (arm P): base-frame command points, live point maps
    def task_command(self) -> dict:
        """Perfect whole-task 3D command from the simulator (as points_2d's): BDDL goal -> grasp / place."""
        from policy.libero import prims as P
        spec = P.goal_spec(self.env)
        base = P.base_pose(self.env)
        _, main = P.target_bodies(self.env, spec)
        e = self.env.env
        gw = np.asarray(e.sim.data.body_xpos[main], np.float64)
        if getattr(self, "grasp_shift", None) is not None:      # D79 target-move test: world-frame, grasp only
            gw = gw + self.grasp_shift
        g = P.to_base(gw, base)
        pl = P.place_point(self.env, spec)
        return {"kv_text": P.command_text(spec), "grasp": g.tolist(),
                "place": None if pl is None else P.to_base(pl, base).tolist(), "spec": spec}

    def set_points(self, text: str, grasp, place) -> None:
        """Command for the next act() calls (primitives: 'primitive: <name>' + target / goal, base frame)."""
        self.cmd = {"kv_text": text, "grasp": None if grasp is None else list(grasp),
                    "place": None if place is None else list(place)}
        self.policy.set_instruction(text)

    def dist_images(self, obs: dict) -> np.ndarray:
        import cv2
        from policy.libero import prims as P
        from policy.variants import distmap_to_image
        if self.cmd is None:
            c = self.task_command()
            self.set_points(c["kv_text"], c["grasp"], c["place"])
        base = P.base_pose(self.env)
        out = []
        for c in self.cams:
            pm = P.point_map(self.env, P.CAM_NAMES[c], P.PM_SIZE, base)
            im = distmap_to_image(pm, self.cmd["grasp"], self.cmd["place"])
            out.append(cv2.resize(im, (256, 256), interpolation=cv2.INTER_NEAREST))
        return np.stack(out)

    def pm_images(self, obs: dict) -> np.ndarray:
        """sentence_pm: live xyz point maps (base frame) per camera, as in training; the sentence is the command."""
        import cv2
        from policy.libero import prims as P
        from policy.variants import pointmap_to_image
        base = P.base_pose(self.env)
        return np.stack([cv2.resize(pointmap_to_image(P.point_map(self.env, P.CAM_NAMES[c], P.PM_SIZE, base)),
                                    (256, 256), interpolation=cv2.INTER_NEAREST) for c in self.cams])

    def act(self, obs: dict) -> np.ndarray:
        torch = self.torch
        from dem import preprocess_images
        qs, qa = self.quant
        raw = sim.images(obs, self.cams)
        if self.format == "points_2d":
            from policy.libero import points
            if self.cmd is None:        # first call of the episode, after the settle steps: perfect command
                self.cmd = points.command(self.env, size=256)
                self.policy.set_instruction(self.cmd["kv_text"])
            raw = np.stack([points.mark(im, self.cmd, int(self.cfg.get("mark_radius", 4) or 4))
                            if c == points.CAM else im for c, im in zip(self.cams, raw)])
            if self.mark_check is None:
                self.mark_check = raw[self.cams.index(points.CAM)]
        if self.format == "points_3d_dist":
            raw = self.dist_images(obs)
        if self.format == "sentence_pm":
            raw = self.pm_images(obs)
        imgs = preprocess_images(raw, size=256, device=self.device)[None]
        st = torch.as_tensor(qs.normalize(sim.state8(obs)), dtype=torch.float32, device=self.device)[None]
        c = self.policy.config
        extra = {"z0": torch.zeros(1, c.chunk, c.action_dim, device=self.device)} if self.z0 == "zero" else {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            vis = self.policy.encode_vision(imgs)
            a = self.policy.act(None, st, vis_tokens=vis.float(), nfe=self.nfe, **extra)
        if self.spline is not None:     # tokens -> the remaining segment's actions [h, 7] (his decoder)
            from policy.libero import spline_glue as SG
            return SG.decode(self.spline.unnormalize(a[0].float().cpu().numpy()))
        return qa.unnormalize(a[0].float().cpu().numpy())        # [16, 7]


def pro_task(suite: str, tid: int, pro_dir: Path) -> dict:
    """A LIBERO-PRO task (e.g. libero_goal_swap t0) for our LIBERO: the BDDL and init states that
    policy.libero.pro_simcheck copied out of liberopro, and the base task it perturbs (same instruction,
    same goal, same task order), whose name is the checkpoint's task key."""
    base = suite.rsplit("_", 1)[0]
    tag = f"{suite}_t{tid}"
    b = sim.task_info(base, tid)
    bddl = pro_dir / f"{tag}.bddl"
    lang = b["language"]
    if suite.endswith("_task"):     # _task changes the instruction and goal (research 423 / 410 amended):
        lang = bddl_language(bddl)  # the sentence model gets the perturbed instruction; 3D targets come from
    return {"tag": tag, "bddl": str(bddl), "init_states": np.load(pro_dir / f"{tag}_init.npy"),   # the env's goal
            "key": f"{base}/{b['name']}", "language": lang, "base": base, "base_language": b["language"]}


def bddl_language(path) -> str:
    """The (:language ...) string of a BDDL file."""
    import re
    m = re.search(r"\(:language\s+([^)]*)\)", Path(path).read_text())
    if not m:
        raise ValueError(f"no (:language ...) in {path}")
    return " ".join(m.group(1).split())


def fixture_ids(env) -> list[int]:
    """Bodies placed at reset by LIBERO's fixture sampler: children of the world body with no joint of their
    own (cabinet, stove, wine rack, ...), not the robot."""
    m = env.env.sim.model
    out = []
    for i in range(1, m.nbody):
        name = m.body_id2name(i) or ""
        if m.body_parentid[i] == 0 and m.body_jntnum[i] == 0 and not name.startswith(("robot", "mount", "gripper")):
            out.append(i)
    return out


def pro_reset(env, info: dict, seed: int, pro_dir: Path):
    """HexaShell's LIBERO-PRO reset (benches/libero/sim.py): np.random.seed(s), env.seed(s), reset,
    init state s % 50. robosuite 1.4.1 places the fixtures 1-2.3 cm away from liberopro's robosuite 1.5.2
    for the same seed (pro_simcheck, Dec 4; movable objects and robot joints match exactly), so the fixture
    bodies are then moved to liberopro's positions for this seed, read from the pro_simcheck dump.
    Returns (obs, the dump's settled fixture positions by body name) for the after-settle check."""
    from robosuite.utils.errors import RandomizationError
    np.random.seed(seed)
    env.seed(seed)
    for _ in range(20):
        try:
            env.env.reset()
            break
        except RandomizationError:
            continue
    obs = env.set_init_state(info["init_states"][seed % len(info["init_states"])])
    d = np.load(pro_dir / f"pro_{info['tag']}_s{seed}.npz")
    ref = {str(n): (p, q) for n, p, q in zip(d["names"], d["xpos"], d["xquat"])}
    e = env.env
    moved = {}
    for i in fixture_ids(env):
        n = e.sim.model.body_id2name(i)
        if n in ref:
            e.sim.model.body_pos[i] = ref[n][0]
            e.sim.model.body_quat[i] = ref[n][1]
            moved[n] = ref[n][0]
    e.sim.forward()
    return obs, moved


def fixture_err_cm(env, moved: dict) -> float:
    e = env.env
    if not moved:
        return float("nan")
    return float(max(np.linalg.norm(e.sim.data.body_xpos[e.sim.model.body_name2id(n)] - p) for n, p in moved.items()) * 100)


def run_episode(env, init_state, act_fn, horizon: int, execute: int = 8, video=None,
                wait: int = sim.WAIT_STEPS, eef=None, grip=None) -> dict:
    """act_fn(obs, t) -> [H, 7] raw actions (t counts policy steps, after the wait). Returns a result dict."""
    t0 = time.time()
    obs = init_state() if callable(init_state) else sim.reset_to_state(env, init_state)
    for _ in range(wait):
        obs, _, _, _ = env.step(sim.NOOP)
    success, t, model_s = False, 0, 0.0
    bodies0 = None
    if eef is not None:     # object positions after the settle steps (grading/analysis only, never fed to the policy)
        m = env.env.sim.model
        bodies0 = {m.body_id2name(i): env.env.sim.data.body_xpos[i].copy() for i in range(1, m.nbody)}
    while t < horizon and not success:
        tm = time.time()
        chunk = act_fn(obs, t)
        model_s += time.time() - tm
        if chunk is None or len(chunk) == 0:
            break
        for a in np.asarray(chunk, np.float64)[:execute]:
            a = a.copy()
            a[6] = 1.0 if a[6] > 0 else -1.0          # gripper is binary in the demos
            obs, _, _, _ = env.step(np.clip(a, -1, 1))
            t += 1
            if eef is not None:         # --log-eef: world-frame end-effector position after each policy step
                eef.append(np.asarray(obs["robot0_eef_pos"], np.float64).copy())
            if grip is not None:
                grip.append(float(a[6]))
            if video is not None:
                video.append(np.concatenate(list(sim.images(obs, size=None)), axis=1))
            if env.check_success():
                success = True
                break
            if t >= horizon:
                break
    return {"success": int(success), "steps": t, "seconds": round(time.time() - t0, 2),
            "model_seconds": round(model_s, 2), "bodies0": bodies0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--suite", default="libero_spatial")
    ap.add_argument("--tasks", nargs="+", type=int, default=None, help="task ids (default: all in the suite)")
    ap.add_argument("--episodes", type=int, default=50, help="per task; init state i for episode i")
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--wiring", action="store_true", help="play demo i's actions through this loop (no policy)")
    ap.add_argument("--video", type=int, default=2)
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--shard", type=int, default=0, help="run episodes shard, shard + nshards, ...")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--reuse-env", action="store_true",
                    help="keep one env per task across episodes (pre Dec 18 behaviour); default: a fresh env per "
                         "episode (Adi, Dec 18: all new LIBERO runs)")
    ap.add_argument("--pro", action="store_true", help="--suite is a LIBERO-PRO suite (e.g. libero_goal_swap): "
                    "its BDDL + init states from --pro-dir, HexaShell's seed protocol, liberopro's fixture positions; "
                    "episode i is seed i")
    ap.add_argument("--log-eef", action="store_true", help="save each episode's per-step end-effector position "
                    "(world frame) and all body positions after the settle steps to <out>_eef/task<tid>_ep<i>.npz")
    ap.add_argument("--grasp-shift-cm", type=float, default=0.0,
                    help="D79 target-move test: move the commanded grasp point this far, horizontally (world), "
                         "direction from default_rng(episode + 5179); logged as grasp_shift_xyz; use with --log-eef")
    ap.add_argument("--pro-dir", default=None, help="policy.libero.pro_simcheck output (default $SCR/pro_simcheck)")
    args = ap.parse_args()
    import torch
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    runner, step, run_id, fmt = None, "", "", "sentence"
    if not args.wiring:
        runner = LiberoPolicyRunner(args.ckpt, device=dev)
        ck = Path(args.ckpt)
        step = int(ck.stem.split("_")[-1]) if ck.stem.startswith("ckpt_") else ""
        run_id = ck.parent.name
    note = args.note or ("wiring" if args.wiring else f"{run_id}_{step}")
    out = Path(args.out) if args.out else paths.REPO / "results" / f"{dt.date.today()}_libero_{args.suite}_{note}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    commit = paths.code_commit()
    new = not out.exists()
    f = open(out, "a", newline="")
    if runner:
        fmt = runner.format
    w = csv.DictWriter(f, fieldnames=COLS + ["suite", "model_seconds", "objective", "z0", "fixture_err_cm", "grasp_shift_xyz", "fresh_env"], extrasaction="ignore")
    if new:
        w.writeheader()
    tids = args.tasks if args.tasks is not None else list(range(sim.n_tasks(args.suite)))
    pro_dir = Path(args.pro_dir) if args.pro_dir else paths.BOUCHET_SCRATCH / "pro_simcheck"
    H = sim.MAX_STEPS[args.suite.rsplit("_", 1)[0] if args.pro else args.suite]
    for tid in tids:
        if args.pro:
            info = pro_task(args.suite, tid, pro_dir)
            key = info["key"]
        else:
            info = sim.task_info(args.suite, tid)
            key = f"{args.suite}/{info['name']}"
        env = sim.make_env(info["bddl"], size=sim.RAW_SIZE)
        if runner:
            runner.set_task(key, info["language"])
        n_ok = 0
        first = True
        for i in range(args.shard, args.episodes, args.nshards):
            if not args.reuse_env and not first:     # fresh env per episode: nothing carries over from the last one
                env.close()
                env = sim.make_env(info["bddl"], size=sim.RAW_SIZE)
            first = False
            frames = [] if i < args.video else None
            torch.manual_seed(i)
            if args.wiring:
                import h5py
                with h5py.File(info["demo"], "r") as h:
                    d = h["data"][sim.demo_keys(h)[i]]
                    acts = d["actions"][()]
                    # the demo's own scene XML and first state; no settle wait, the actions start there
                    r = run_episode(env, lambda: sim.reset_to_demo(env, d), lambda o, t: acts[t:t + 16],
                                    len(acts) + 50, args.execute, frames, wait=0)
            else:
                init = info["init_states"][i % len(info["init_states"])]
                moved = {}
                if args.pro:
                    def init(i=i):
                        obs, m = pro_reset(env, info, i, pro_dir)
                        moved.update(m)
                        return obs
                runner.env, runner.cmd = env, None          # points_2d: command from this episode's scene
                runner.grasp_shift = None
                if args.grasp_shift_cm > 0:
                    ang = np.random.default_rng(i + 5179).uniform(0, 2 * np.pi)
                    runner.grasp_shift = args.grasp_shift_cm / 100.0 * np.array([np.cos(ang), np.sin(ang), 0.0])
                act = lambda o, t: runner.act(o)
                if args.pro:     # after the settle steps: the scene must be liberopro's (fixtures within 0.1 cm)
                    def act(o, t, inner=act):
                        if t == 0:
                            ferr = fixture_err_cm(env, moved)
                            row_extra["fixture_err_cm"] = round(ferr, 3)
                        return inner(o, t)
                row_extra = {}
                if runner.grasp_shift is not None:
                    row_extra["grasp_shift_xyz"] = " ".join(f"{v:.4f}" for v in runner.grasp_shift)
                eef = [] if args.log_eef else None
                grip = [] if args.log_eef else None
                r = run_episode(env, init, act, H, args.execute, frames, eef=eef, grip=grip)
                if eef is not None:
                    ed = Path(str(out.with_suffix("")) + "_eef")
                    ed.mkdir(parents=True, exist_ok=True)
                    b0 = r.get("bodies0") or {}
                    np.savez(ed / f"task{tid:02d}_ep{i:03d}.npz", eef=np.asarray(eef), grip=np.asarray(grip), body_names=np.array(list(b0)),
                             body_xpos0=np.asarray(list(b0.values())))
                if runner.mark_check is not None and i == 0:     # what the policy saw: check the marks by eye
                    import imageio
                    vd = out.with_suffix("")
                    vd.mkdir(parents=True, exist_ok=True)
                    imageio.imwrite(vd / f"task{tid:02d}_marks.png", runner.mark_check)
                runner.mark_check = None
            n_ok += r["success"]
            row = dict(task=key, episode=i, seed=i, success=r["success"], seconds=r["seconds"], llm_calls=0,
                       input_tokens=0, output_tokens=0, cost_usd=0, code_commit=commit, checkpoint_step=step,
                       format=fmt, run_id=run_id or "wiring", steps=r["steps"],
                       instruction=(runner.cmd or {}).get("kv_text", info["language"]) if runner else info["language"],
                       suite=args.suite, model_seconds=r["model_seconds"],
                       objective=getattr(runner, "objective", ""), z0=getattr(runner, "z0", ""),
                       fresh_env=int(not args.reuse_env),
                       **(row_extra if not args.wiring else {}))
            if args.pro:
                row["task"], row["suite"] = info["tag"], args.suite
            w.writerow(row)
            f.flush()
            pr = {k: row[k] for k in ("task", "episode", "success", "steps", "seconds")}
            if args.pro:     # research 423: the command must match the perturbed task (instruction, 3D target)
                c = (runner.cmd or {}) if runner else {}
                pr.update(instruction=row["instruction"], base_language=info.get("base_language"),
                          goal=(c.get("spec") or {}).get("goal"), grasp_base=c.get("grasp"), place_base=c.get("place"))
            print(json.dumps(pr, default=str), flush=True)
            if frames:
                import imageio
                vd = out.with_suffix("")
                vd.mkdir(parents=True, exist_ok=True)
                imageio.mimsave(vd / f"task{tid:02d}_ep{i:03d}_{'ok' if r['success'] else 'fail'}.mp4", frames, fps=20)
        env.close()
        print(f"EVAL {key}: {n_ok}/{len(range(args.shard, args.episodes, args.nshards))} succeeded", flush=True)
    f.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
