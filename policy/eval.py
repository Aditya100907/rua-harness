"""Evaluate a DEM checkpoint on RoboCasa target-split episodes.

The environment comes from `policy.sim.make_env` (the dataset's own env kwargs,
as in the replay test), reset with a per-episode seed, so kitchens come from the
target layouts 1..10 and the target object split. Each control cycle feeds the
left and right agent views (flipped to dataset orientation) and the 16-number
state, predicts 16 actions and executes the first 8, until success or the task's
horizon from `dataset_registry.py`.

One CSV row per episode in `results/` (columns of results/README.md, plus
checkpoint_step, format, run_id, steps, instruction).

    python -m policy.eval --ckpt runs/x/ckpt_0020000.pt --tasks OpenDrawer --episodes 50
    python -m policy.eval --wiring --tasks OpenDrawer --episodes 10      # D1 test 1: demo actions, no policy
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens",
        "cost_usd", "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction"]


class PolicyRunner:
    """Wraps a checkpoint + norm_stats: raw obs in, raw LeRobot-order actions out."""

    def __init__(self, ckpt: str, device: str = "cuda", cams=("left", "right"), nfe: int = 1, z0: str = "random"):
        import torch
        from policy.data import load_norm_stats
        from policy.model import load_policy
        self.torch, self.device, self.cams, self.nfe = torch, device, list(cams), nfe
        self.z0 = z0          # "random" (fresh noise per call) or "zero" (deterministic, the noise mean)
        self.policy = load_policy(ckpt).to(device).eval()
        ck_dir = Path(ckpt).parent
        self.stats = load_norm_stats(ck_dir / "norm_stats.json")
        cfg_p = ck_dir / "config.json"
        self.cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        if self.cfg.get("cams"):
            self.cams = list(self.cfg["cams"])
        import torch as _t
        ck_fmt = _t.load(ckpt, map_location="cpu", weights_only=True).get("rua_format")
        self.format = ck_fmt or self.cfg.get("format", "sentence")
        # sampling follows the training objective unless the caller asked for something else
        obj = self.cfg.get("objective", "meanflow")
        self.objective = obj
        if obj == "mse" and z0 == "random":
            self.z0 = "zero"                  # regression: the action is -u(0); noise would be wrong
        if obj == "fm" and nfe == 1:
            self.nfe = 10                     # plain flow matching needs several integration steps
        if ck_fmt and self.cfg.get("format") and ck_fmt != self.cfg["format"]:
            raise ValueError(f"checkpoint format {ck_fmt} != config.json format {self.cfg['format']}")
        self.quant = None
        self.env = None
        self.pickplace = "primitives_pp" in str(self.cfg.get("primitives_dir") or "")     # policy/pickplace.py
        if os.environ.get("RUA_SEG_STATS"):           # eval-only per-subtask statistics for an older checkpoint
            self.add_segment_stats(os.environ["RUA_SEG_STATS"])

    def add_segment_stats(self, path: str) -> bool:
        """Per-subtask composite statistics from a JSON file (a norm_stats.json with `segment_stats`, or the
        `segment_stats` dict itself, as scripts/composite_seg_stats.py --write gives). Only when the checkpoint
        has none of its own (a checkpoint trained with them keeps its own). Returns True if added."""
        if (self.stats.get("segment_stats") or {}).get("per_subtask"):
            return False
        d = json.loads(Path(path).read_text())
        self.stats["segment_stats"] = d.get("segment_stats", d)
        return True

    def use_subtask_stats(self, subtask: str | None = None, skill: str | None = None) -> str:
        """After set_task: switch stage 1 to per-subtask composite statistics when this checkpoint (or
        RUA_SEG_STATS) has them. Returns the label of the statistics used ('' = the atomic task's, unchanged)."""
        from policy.data import find_subtask_stats
        hit = find_subtask_stats(self.stats, subtask, skill)
        if hit is None:
            return ""
        self.quant = hit[1]
        return hit[0]

    def set_task(self, task: str, instruction: str, env=None, cmd_opts: dict | None = None,
                 rng: np.random.Generator | None = None) -> dict:
        """Returns the command used (for formats other than `sentence`, built from ground truth at reset)."""
        from policy.data import task_quantiles
        stats_task = task
        if task not in self.stats["per_task"]:       # a virtual task (twin scenes) uses its source's stats
            stats_task = paths.source_task(task)
        if stats_task not in self.stats["per_task"]:
            src = [t for t, s in paths.VIRTUAL_TASKS.items() if s == task and t in self.stats["per_task"]]
            if not src:
                raise KeyError(f"{task} was not in this checkpoint's training tasks")
            stats_task = src[0]                       # trained on the twin task, evaluated on the stock one
        self.quant = task_quantiles(self.stats, stats_task)
        self.cmd = None
        self.env = env
        if self.format == "diffusion_policy":         # no language input: one-hot task id
            self.policy.set_task(stats_task)
            return {"text": instruction}
        if self.format in ("sentence", "sentence_pm"):
            if (cmd_opts or {}).get("sentence_rename") and env is not None:
                # agent-wording test for sentence checkpoints: the sentence run_skill would send
                # (to_sentence of the command with the given name), optionally canonicalized
                from policy.commands_gt import perfect_command
                instruction = perfect_command(env, task, rng=rng, **(cmd_opts or {}))["sentence"]
            if (cmd_opts or {}).get("drop") == "all":
                instruction = ""                       # control: no command
            self.policy.set_instruction(instruction)
            return {"text": instruction}
        if self.format == "sentence_goal":
            # the sentence, plus the goal base pose for NavigateKitchen: env.target_pos / target_ori, the pose the
            # success check grades against (an oracle command, as commands_gt gives the point formats)
            from policy.variants import GOAL_TASKS
            goal = None
            if paths.source_task(task) in GOAL_TASKS and env is not None and (cmd_opts or {}).get("drop") != "point":
                goal = [float(env.target_pos[0]), float(env.target_pos[1]), float(env.target_ori[2])]
            if (cmd_opts or {}).get("drop") == "all":
                instruction, goal = "", None
            self.cmd = {"goal_world": goal}
            self.policy.set_instruction(instruction)
            return {"text": instruction, "goal_world": goal}
        if self.format == "sentence_spatial":
            # P2 third arm: in twin scenes add the spatial word for the commanded copy (the twin with --twin-point)
            text = instruction
            try:
                from policy.twin_data import twin_position
                from policy.variants import spatial_sentence, spatial_word
                from simlib.truth import object_position
                tw, tg = twin_position(env), object_position(env, "obj")
                st0 = sim.state16(env._get_observations(force_update=True))
                cmd_twin = bool((cmd_opts or {}).get("twin"))
                word = spatial_word(tw, tg, st0) if cmd_twin else spatial_word(tg, tw, st0)
                cat = (env.get_ep_meta().get("object_cfgs") and "") or ""
                from policy.label_commands import ep_names
                cat = ep_names(env.get_ep_meta())["objects"].get("obj", "")
                text = spatial_sentence(instruction, cat, word)
            except Exception:
                pass                                   # no twin in this scene: plain instruction
            if (cmd_opts or {}).get("drop") == "all":
                text = ""
            self.policy.set_instruction(text)
            return {"text": text}
        if self.format == "pose_path":
            # demo-scene evaluation: the "perfect" path is the held-out demo's own future (time-indexed)
            self.cmd = {"kv_text": (cmd_opts or {}).get("kv_text", instruction)}
            self.policy.set_instruction(self.cmd["kv_text"])
            return {"text": self.cmd["kv_text"]}
        from policy.commands_gt import perfect_command
        self.cmd = perfect_command(env, task, rng=rng, **(cmd_opts or {}))
        self.policy.set_instruction(self.cmd["kv_text"])
        return {"text": self.cmd["kv_text"], **self.cmd}

    def set_demo(self, states: np.ndarray, t_ref: list):
        """pose_path: recorded 16-number states of the demo whose scene is being replayed."""
        self.demo_states, self.t_ref = states, t_ref

    def demo_path(self, obs: dict) -> np.ndarray:
        from scipy.spatial.transform import Rotation as R
        from policy.variants import PATH_LEN, PATH_STRIDE
        t = self.t_ref[0]
        st = sim.state16(obs)
        n = len(self.demo_states)
        fut = self.demo_states[np.minimum(t + PATH_STRIDE * np.arange(1, PATH_LEN + 1), n - 1)]
        p_w = fut[:, 0:3] + R.from_quat(fut[:, 3:7]).apply(fut[:, 7:10])
        p_b = R.from_quat(st[3:7]).inv().apply(p_w - st[0:3])
        q_b = R.from_quat(st[3:7]).inv() * (R.from_quat(fut[:, 3:7]) * R.from_quat(fut[:, 10:14]))
        return np.concatenate([p_b, q_b.as_quat()], 1).astype(np.float32)

    def _images(self, obs: dict) -> np.ndarray:
        if getattr(self, "blank_images", False):          # control: no visual input
            return np.zeros((len(self.cams), 256, 256, 3), np.uint8)
        if self.format in ("points_3d", "points_3d_dist", "sentence_pm", "points_3d_pmdist"):   # geometric image from live depth
            from policy.variants import pointmap_to_image
            from simlib.camera import views
            if self.env is None:
                raise RuntimeError("points_3d needs the env (build it with depth=True)")
            v = views(self.env, obs, [sim.CAMERAS[c] for c in self.cams])
            lvl = getattr(self, "depth_noise", "")
            if lvl and lvl != "clean":
                from policy.noise.depth_noise import apply_level
                for name, view in v.items():
                    rng = getattr(self, "noise_rng", None) or np.random.default_rng()   # per-episode seed from main()
                    noisy = apply_level(lvl, np.nan_to_num(view.depth, nan=0.0), rng, fx=float(view.K[0, 0]))
                    view.depth = np.where(noisy > 0, noisy, np.nan)
            st = sim.state16(obs)
            from scipy.spatial.transform import Rotation as R
            out = []
            for c in self.cams:
                pm = v[sim.CAMERAS[c]].point_map()                      # [H, W, 3] world
                pb = R.from_quat(st[3:7]).inv().apply(pm.reshape(-1, 3) - st[0:3]).reshape(pm.shape)
                if self.format in ("points_3d_dist", "points_3d_pmdist"):
                    from policy.variants import distmap_to_image, pmdist_to_image, world_to_base
                    gp, pp = [world_to_base(self.cmd[k], st) if h else None
                              for k, h in zip(("grasp_world", "place_world"), self.cmd["has"])]
                    f = pmdist_to_image if self.format == "points_3d_pmdist" else distmap_to_image
                    out.append(f(pb.transpose(2, 0, 1), gp, pp))
                else:
                    out.append(pointmap_to_image(pb.transpose(2, 0, 1)))
            pmi = np.stack(out)
            if getattr(self, "masker", None) is not None:
                # test-time masking on the point-map image (was skipped before Nov 30 23:58: oracle-mask cells of
                # point-map checkpoints equalled the unmasked ones); SAM 3 reads the color images
                pmi = self.masker(self.env, obs, pmi, self.cams, rgb=sim.images(obs, self.cams))
            return pmi
        imgs = sim.images(obs, self.cams)
        if self.format == "points_2d" and self.cmd is not None:
            from policy.variants import CAM_IN_BASE, base_to_pixel, draw_points, world_to_base
            st = sim.state16(obs)
            r = int(self.cfg.get("mark_radius", 4) or 4)
            out = []
            for k, cam in enumerate(self.cams):
                if self.cfg.get("mark_all_cams") and self.env is not None:
                    from simlib.camera import camera_K, camera_T, world_to_pixel
                    name = sim.CAMERAS[cam]
                    K, T = camera_K(self.env.sim, name, 256, 256), camera_T(self.env.sim, name)
                    uv = []
                    for key, h in zip(("grasp_world", "place_world"), self.cmd["has"]):
                        if not h:
                            uv.append(None)
                            continue
                        (u, v), z = world_to_pixel(self.cmd[key], K, T)
                        uv.append((u, v, z))
                    out.append(draw_points(imgs[k], uv, r=r))
                elif cam in CAM_IN_BASE:
                    uv = [base_to_pixel(world_to_base(self.cmd[key], st), cam) if h else None
                          for key, h in zip(("grasp_world", "place_world"), self.cmd["has"])]
                    out.append(draw_points(imgs[k], uv, r=r))
                else:
                    out.append(imgs[k])
            imgs = np.stack(out)
        if getattr(self, "masker", None) is not None and self.env is not None:
            imgs = self.masker(self.env, obs, imgs, self.cams)      # test-time masking (policy/masking.py)
        return imgs

    def act(self, obs: dict, extra: dict | None = None, n: int = 1) -> np.ndarray:
        """One chunk [16, 12] (raw LeRobot order); with n > 1, n chunks [n, 16, 12] drawn in one batch from the same
        observation (one image encoding; MeanFlow draws its own noise per row; N1 gate A)."""
        torch = self.torch
        from policy.variants import prep_images as preprocess_images   # 5-channel points_3d_pmdist frames too
        qs, qa = self.quant
        sn = qs.normalize(sim.state16(obs))
        if self.stats.get("clip"):
            sn = np.clip(sn, -self.stats["clip"], self.stats["clip"])
        if self.format == "diffusion_policy":         # same images, state and unnormalization; DP's own sampler
            return qa.unnormalize(self.policy.predict(self._images(obs), sn))
        imgs = preprocess_images(self._images(obs), size=256, device=self.device)[None]
        st = torch.as_tensor(sn, dtype=torch.float32, device=self.device)[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            vis = self.policy.encode_vision(imgs)
        self._last_vis, self._last_sn = vis, sn          # read by the progress monitor (--monitor)
        if extra is None and self.format == "pose_path":
            extra = {"path": torch.as_tensor(self.demo_path(obs), device=self.device)[None]}
        if extra is None and self.format == "sentence_goal":
            from policy.variants import goal_input
            g = (self.cmd or {}).get("goal_world")
            extra = {"points": torch.as_tensor(goal_input(g, sim.state16(obs)), device=self.device)[None]}
        if extra is None and self.format in ("points_3d", "points_3d_rgb"):
            from policy.commands_gt import points_tensor_input
            extra = {"points": torch.as_tensor(points_tensor_input(self.cmd, sim.state16(obs)), device=self.device)[None]}
        extra = dict(extra or {})
        if self.z0 == "zero":
            extra["z0"] = torch.zeros(1, 16, 12, device=self.device)
        if n > 1:
            vis, st = vis.expand(n, *vis.shape[1:]), st.expand(n, -1)
            extra = {k: v.expand(n, *v.shape[1:]) for k, v in extra.items()}
            a = self.policy.act(None, st, vis_tokens=vis.float(), nfe=self.nfe, **extra)
            return qa.unnormalize(a.float().cpu().numpy())            # [n, 16, 12]
        a = self.policy.act(None, st, vis_tokens=vis.float(), nfe=self.nfe, **extra)
        return qa.unnormalize(a[0].float().cpu().numpy())          # [16, 12] raw LeRobot order


N1_STEP_M = 0.0114        # N1 gate A: hand move per unit of commanded position per step (base frame); measured Dec 20
                          # (8 steps at 1.0 moved 9.1-9.4 cm, at 0.3 moved 2.4-2.8 cm: the controller reaches ~23%
                          # of the 5 cm/step commanded delta). A0 checks the prediction on the policy's own chunks.


def n1_predict_end(o: dict, chunks: np.ndarray, execute: int) -> np.ndarray:
    """World end points of the hand after `execute` steps of each chunk [n, 16, 12] (LeRobot order: 5:8 = eef
    position delta in the base frame). Base motion is ignored (base held still in the probed tasks)."""
    from policy.variants import base_to_world
    s16 = sim.state16(o)
    eb = np.asarray(o["robot0_base_to_eef_pos"], float)
    ends_b = eb[None] + N1_STEP_M * np.asarray(chunks)[:, :execute, 5:8].sum(1)
    return np.stack([base_to_world(e, s16) for e in ends_b])


def n1_probe(env, runner, o, t, ch, task, seed, slog, g_cmd, g_true, holder, args) -> None:
    """N1 gate A (orders addendum Dec 20; research file 405). Every --n1-every-th query: draw --n1-n chunks from the
    same observation, predict each hand end point after --execute steps, and log them with the phase. On the first
    --n1-exec probed queries of an episode, also run sample 0 for --execute steps from a saved simulator state, record
    the actual hand end point (A0), and restore the state. The episode itself goes on with the policy's own chunk
    `ch` (the extra draws change later noise, so probe episodes are not scored)."""
    import json as _json
    k = holder.setdefault("n1_q", 0)
    holder["n1_q"] = k + 1
    g = np.asarray(sim.lerobot_to_env_action(np.asarray(ch)[:args.execute])[:, 6]) > 0
    closed_before = holder.get("n1_closed", False)
    holder["n1_closed"] = closed_before or bool(g.any())
    if k % args.n1_every:
        return
    many = runner.act(o, n=args.n1_n)
    ends = n1_predict_end(o, many, args.execute)
    eef = np.asarray(o["robot0_eef_pos"], float)
    rec = {"task": task, "seed": int(seed), "t": int(t), "closed_before": bool(closed_before),
           "dist_target": None if slog is None or not slog.rec["dist"] else round(float(slog.rec["dist"][-1]), 4),
           "eef": np.round(eef, 4).tolist(), "ends": np.round(ends, 4).tolist(),
           "g_cmd": None if g_cmd is None else np.round(np.asarray(g_cmd, float), 4).tolist(),
           "g_true": None if g_true is None else np.round(np.asarray(g_true, float), 4).tolist()}
    # base command per sample, summed over the executed steps (LeRobot 0:4 = base motion); states where it is large are
    # flagged in the readout, since the prediction ignores base motion
    rec["base_cmd"] = np.round(np.abs(np.asarray(many)[:, :args.execute, 0:3]).sum(1).max(1), 3).tolist()
    n_exec = holder.setdefault("n1_exec", 0)
    late = closed_before and not holder.get("n1_late_done", False)        # one check after the first close
    if n_exec < args.n1_exec or late:
        if n_exec < args.n1_exec:
            holder["n1_exec"] = n_exec + 1
        else:
            holder["n1_late_done"] = True
            rec["a0_late"] = True
        st, ts = env.sim.get_state().flatten(), getattr(env, "timestep", None)
        o2 = o
        for a in sim.lerobot_to_env_action(many[0][:args.execute]):
            o2, _, _, _ = env.step(a)
        rec["a0_pred"] = np.round(ends[0], 4).tolist()
        rec["a0_actual"] = np.round(np.asarray(o2["robot0_eef_pos"], float), 4).tolist()
        rec["a0_base_move"] = round(float(np.linalg.norm(np.asarray(o2["robot0_base_pos"], float)
                                                         - np.asarray(o["robot0_base_pos"], float))), 4)
        env.sim.set_state_from_flattened(st)
        env.sim.forward()
        if ts is not None:
            env.timestep = ts
    with open(args.n1_probe.format(task=task, shard=args.shard), "a") as f:      # one file per shard (NFS appends)
        f.write(_json.dumps(rec) + "\n")


class score_on_referent:
    """D84b: the env's own success check, with the referent in the target's slot. Pick tasks: the distractor object
    takes the place of "obj" in env.objects and env.obj_body_id during the check; drawer tasks: the other drawer
    takes the place of env.drawer. Instance-level override, removed by restore(); original() runs the unswapped check."""

    def __init__(self, env, name: str):
        self.env, self.name = env, name
        self.kind = ("obj" if name in getattr(env, "objects", {}) and "obj" in env.objects else
                     "drawer" if name in getattr(env, "fixtures", {}) and hasattr(env, "drawer") else None)
        if self.kind is None:
            raise ValueError(f"referent {name} is neither an object nor a drawer fixture of this env")
        self._orig = type(env)._check_success
        env._check_success = self.check

    def _swap(self):
        # only the "obj" keys change: robocasa's checks also look objects up by their own name (obj.name)
        e = self.env
        if self.kind == "obj":
            self._saved = (e.objects["obj"], e.obj_body_id["obj"])
            e.objects["obj"], e.obj_body_id["obj"] = e.objects[self.name], e.obj_body_id[self.name]
        else:
            self._drawer, e.drawer = e.drawer, e.fixtures[self.name]

    def _unswap(self):
        e = self.env
        if self.kind == "obj":
            e.objects["obj"], e.obj_body_id["obj"] = self._saved
        else:
            e.drawer = self._drawer

    def check(self):
        self._swap()
        try:
            return self._orig(self.env)
        finally:
            self._unswap()

    def original(self):
        return self._orig(self.env)

    def restore(self):
        self.env.__dict__.pop("_check_success", None)


def run_episode(env, task: str, seed: int, act_fn, horizon: int, execute: int = 8, video=None,
                reset_obs: dict | None = None, record: bool = False, on_step=None, blend: int = 0,
                slog=None, post_success: int = 0, replan=None) -> dict:
    """act_fn(obs, t) -> [H, 12] raw LeRobot actions. Returns a result dict. replan() is called after every step;
    when it returns True the rest of the chunk is dropped and the policy is asked again (pick to place)."""
    t0 = time.time()
    if reset_obs is None:
        env.rng = np.random.default_rng(seed)
        obs = env.reset()
    else:
        obs = reset_obs
    traj = {"eef": [], "grip_cmd": [], "obj": []} if record else None
    success, t, model_s = False, 0, 0.0
    prev = None
    t_succ, extra = None, 0      # post_success (T4a): keep acting this many steps after the first success
    while t < horizon + extra and (not success or (t_succ is not None and t < t_succ + post_success)):
        tm = time.time()
        chunk = act_fn(obs, t)
        model_s += time.time() - tm
        if chunk is None or len(chunk) == 0:
            break
        chunk = np.asarray(chunk)
        if blend > 0:
            # receding horizon with bridging (Adi, Dec 4): each chunk's executed horizon is `execute` steps, and the
            # next chunk is queried `blend` steps before that horizon ends, so steps run in periods of
            # execute - blend. In each period the step k < blend is a linear cross-fade from the previous chunk
            # (its steps execute-blend .. execute-1) to the new chunk (its steps 0 .. blend-1).
            period = execute - blend
            run = chunk[:period].copy()
            if prev is not None:
                for k in range(min(blend, period)):
                    w = (k + 1) / (blend + 1)
                    run[k] = (1 - w) * prev[period + k] + w * chunk[k]
            prev = chunk
        else:
            run = chunk[:execute]
        for a in sim.lerobot_to_env_action(run):
            obs, _, _, _ = env.step(a)
            t += 1
            if slog is not None:        # D82 state log (grading only)
                slog.step(float(a[6]))
            if on_step is not None:
                on_step(obs)
            if video is not None:
                video.append(np.concatenate(list(sim.images(obs, ["left", "right"])), axis=1))
            if record:
                traj["eef"].append(np.array(obs.get("robot0_eef_pos", np.zeros(3)), copy=True))
                traj["grip_cmd"].append(a[6])
                o = env.objects.get("obj") if hasattr(env, "objects") else None
                traj["obj"].append(np.array(env.sim.data.body_xpos[env.obj_body_id["obj"]], copy=True)
                                   if o is not None and "obj" in getattr(env, "obj_body_id", {}) else np.zeros(3))
                # other objects (distractors), for the wrong-object failure class (research D12)
                ob = getattr(env, "obj_body_id", {})
                traj.setdefault("others", []).append(np.stack(
                    [np.asarray(env.sim.data.body_xpos[ob[k]]) for k in sorted(ob) if k != "obj"])
                    if len(ob) > 1 else np.zeros((0, 3)))
            if t_succ is not None:
                if t >= t_succ + post_success:
                    break
                continue
            if env._check_success():
                success = True
                if post_success <= 0:
                    break
                t_succ, extra = t, post_success
                continue
            if t >= horizon:
                break
            if replan is not None and replan():
                prev = None
                break
    if t_succ is not None:
        t = t_succ               # the outcome and its step count are those of the first success
    out = {"success": int(success), "steps": t, "seconds": round(time.time() - t0, 2),
           "model_seconds": round(model_s, 2)}
    if record:
        out["traj"] = {k: np.asarray(v) for k, v in traj.items()}
    return out



def _nav_signals(runner, obs: dict, chunk, execute: int) -> dict:
    """--log-signals extras (research D78 trace): base pose, executed base/mode actions, the point token, and
    whether the place (goal) point projects inside each agent-view camera. Empty when the command has no place point."""
    from scipy.spatial.transform import Rotation as R
    from policy.variants import world_to_base, base_to_pixel
    cmd = getattr(runner, "cmd", None) or {}
    st = sim.state16(obs)
    ch = np.asarray(chunk)[:execute]
    out = {"base": np.round(st[0:3], 3).tolist(),
           "yaw": round(float(R.from_quat(st[3:7]).as_euler("xyz")[2]), 3),
           "base_act": np.round(ch[:, 0:3].mean(0), 3).tolist(), "mode": round(float(ch[:, 4].mean()), 2)}
    pw = cmd.get("place_world")
    if pw is None:
        return out
    pb = world_to_base(np.asarray(pw, float), st)
    out["goal_base"] = np.round(pb, 3).tolist()
    for cam in ("left", "right"):
        u, v, d = base_to_pixel(pb, cam)
        out[f"goal_in_{cam}"] = int(d > 0 and 0 <= u < 256 and 0 <= v < 256)
    if runner.format in ("points_3d", "points_3d_rgb"):
        from policy.commands_gt import points_tensor_input
        out["token"] = np.round(points_tensor_input(cmd, st), 3).tolist()
    return out


def needs_header(out) -> bool:
    """True for a missing or empty output CSV. A preempted try can leave an empty file; rows added to it without a
    header are unreadable for done_seeds and for the merge."""
    from pathlib import Path as _P
    return not _P(out).exists() or _P(out).stat().st_size == 0


def done_seeds(out, task: str) -> set:
    """RUA_RESUME=1 (scavenge with --requeue): (task, seed) episodes already in the output CSV, so a preempted and
    requeued job redoes only the missing ones. A row cut off mid-write (no success value) does not count."""
    import csv as _csv
    import os as _os
    from pathlib import Path as _P
    if _os.environ.get("RUA_RESUME") != "1" or not _P(out).exists():
        return set()
    done = set()
    with open(out, newline="") as fh:
        for r in _csv.DictReader(fh):
            if r.get("task") == task and r.get("seed") not in (None, "") and r.get("success") in ("0", "1"):
                done.add(int(r["seed"]))
    return done

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--groot", default="", help="host:port of a policy/groot.py server: score GR00T instead of --ckpt")
    ap.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1000, help="episode i uses seed seed0 + i")
    ap.add_argument("--execute", type=int, default=8)
    ap.add_argument("--blend", type=int, default=0, help="receding horizon: query the next chunk this many steps before the executed horizon ends and cross-fade the overlap (0 = off; Adi Dec 4: --execute 8 --blend 4)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--wiring", action="store_true", help="D1 test 1: play demo actions through this loop")
    ap.add_argument("--video", type=int, default=2, help="save videos of the first N episodes per task")
    ap.add_argument("--save-traj", action="store_true", help="save per-episode trajectories (failure sorting)")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=None, help="results CSV (default results/<date>_policy_only_<note>.csv)")
    ap.add_argument("--outdir", default=None, help="videos and trajectories")
    ap.add_argument("--horizon", type=int, default=0, help="override the task horizon")
    ap.add_argument("--shard", type=int, default=0, help="run episodes shard, shard + nshards, ...")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--point-error-cm", type=float, default=0.0, help="N1: shift command points by this much")
    ap.add_argument("--waypoint-cm", type=float, default=0.0,
                    help="research D44 baseline: before the policy runs, a scripted move to this far short of the "
                         "perfect grasp point (home rotation); 0 = off")
    ap.add_argument("--place-error-cm", type=float, default=0.0,
                    help="research D21: shift only the place point by this much, random horizontal direction")
    ap.add_argument("--state-log", action="store_true", help="D82: per-step simulator state (distance to the "
                    "target, contact, lift, forces) and a stage label per episode; grading only")
    ap.add_argument("--grasp-shift-cm", type=float, default=0.0,
                    help="D79 target-move test: move only the grasp point this far, horizontally, direction seeded by "
                         "the episode seed (default_rng(seed + 5179)); the vector is logged (grasp_shift_xyz)")
    ap.add_argument("--point-noise-cm", type=float, default=0.0, help="ICML item 4: error added to each command point")
    ap.add_argument("--wrong-fixture", action="store_true",
                    help="ICML item 4: with --distractor, fixture tasks get the part on another fixture (commands_gt)")
    ap.add_argument("--point-noise-mode", default="random", choices=["random", "ray"])
    ap.add_argument("--distractor", action="store_true", help="N2/F6: grasp point on a distractor object")
    ap.add_argument("--referent-clean", action="store_true",
                    help="D84b (with --distractor --referent-min-cm): text names the distractor too, and success is "
                         "scored on it (the task's own check with the distractor in the target's slot); success on the "
                         "original target logged as success_on_target")
    ap.add_argument("--referent-min-cm", type=float, default=0.0,
                    help="D84: with --distractor, only objects at least this far from the target (pick tasks); "
                         "drawer tasks then move the point to the nearest other drawer's handle. Logs referent and "
                         "went_to (referent / target / neither, 5 cm)")
    ap.add_argument("--distractor-rate", type=float, default=0.0,
                    help="referent axis: per episode (by seed), put the grasp point on a distractor with this probability")
    ap.add_argument("--drop", default="", choices=["", "point", "name", "source", "all"],
                    help="N3: drop a field; 'all' = no command (control)")
    ap.add_argument("--blank-images", action="store_true", help="control: the policy's camera images are zeroed")
    ap.add_argument("--depth-noise", default="",
                    help="point-map formats: depth-noise level at test (policy/noise SWEEP). Default: the level the "
                         "checkpoint was trained with (config depth_noise), else clean; 'clean' forces clean depth")
    ap.add_argument("--rename", default="", help="N4: call the object by this name (underscores become spaces)")
    ap.add_argument("--canonicalize", action="store_true",
                    help="map command names onto the task's training words first (policy/hexashell_tool/canon.py)")
    ap.add_argument("--sentence-rename", action="store_true",
                    help="sentence checkpoints: send to_sentence of the (renamed) command, as run_skill does")
    ap.add_argument("--name-swap", action="store_true",
                    help="referent test: name another object in the scene, keep the point on the true target")
    ap.add_argument("--no-determinism-fix", action="store_true",
                    help="run without HexaShell's counter-region determinism fix (policy/determinism.py)")
    ap.add_argument("--log-signals", action="store_true",
                    help="write per-chunk signals (chunk overlap disagreement, hand position, gripper, monitor "
                         "progress) to <outdir>/signals_<task>_shard<k>.jsonl; actions unchanged")
    ap.add_argument("--monitor", default="", help="progress head from policy/done_head.py (logged, not acted on)")
    ap.add_argument("--n1-probe", default="", help="N1 gate A: append sampled chunk end points to this jsonl (n1_probe); "
                    "{task} and {shard} in the path are filled in")
    ap.add_argument("--n1-n", type=int, default=64, help="N1 gate A: chunks drawn per probed query")
    ap.add_argument("--n1-every", type=int, default=3, help="N1 gate A: probe every k-th query")
    ap.add_argument("--n1-exec", type=int, default=2, help="N1 gate A: probed queries per episode whose sample 0 is "
                    "executed from a saved state and compared with its prediction (A0)")
    ap.add_argument("--only-seeds", type=int, nargs="+", default=None,
                    help="retry test: run only these episode seeds (seed0 + i), e.g. the failed ones")
    ap.add_argument("--policy-seed-offset", type=int, default=0,
                    help="retry test (Xiatao, Dec 18): same kitchen and start (env seed), policy noise seeded with "
                         "seed + offset; logged as policy_seed_offset")
    ap.add_argument("--save-frames", type=int, default=0,
                    help="T4a done/stuck data: every N env steps (and at reset) save the RGB images of every rendered "
                         "camera, depth when rendered, and the 16-number state to <outdir>/frames/<task>_s<seed>.npz "
                         "with the outcome and the command; actions unchanged")
    ap.add_argument("--post-success", type=int, default=0,
                    help="T4a: after the first success keep acting this many steps (snapshots only; the row keeps the "
                         "first success and its step count)")
    ap.add_argument("--z0", default="random", choices=["random", "zero"], help="sampling noise")
    ap.add_argument("--nfe", type=int, default=1, help="MeanFlow steps per action chunk")
    ap.add_argument("--demo-scenes", default="", help="JSON task -> demo episode ids: replay those initial scenes")
    ap.add_argument("--twin", action="store_true",
                    help="with --demo-scenes: add the target's twin to each scene (policy/twin_data.py; "
                         "on by default for the task PickPlaceCounterToCabinetTwin)")
    ap.add_argument("--twin-point", action="store_true",
                    help="twin scenes: the command's grasp point is on the twin (counterfactual command)")
    ap.add_argument("--twin-swap", action="store_true",
                    help="swapped twin scenes (evaluation only): the twin at the target's demo start pose, the "
                         "true target moved to the twin's off-path spot; the command points at the moved target")
    ap.add_argument("--mask", default="", choices=["", "oracle", "sam3", "sam3_ball"],
                    help="test-time masking (policy/masking.py): keep only the target object, target fixture and "
                         "robot. oracle = simulator segmentation (labelled upper bound); sam3 = SAM 3 on the images "
                         "with the sentence's names")
    ap.add_argument("--mask-fill", default="gray", choices=["gray", "blur"])
    ap.add_argument("--mask-refresh", type=int, default=1, help="sam3: run SAM 3 every N policy calls")
    ap.add_argument("--mask-dilate", type=int, default=2, help="grow the keep-mask by this many pixels")
    args = ap.parse_args()
    if args.no_determinism_fix:
        import os as _os
        _os.environ["RUA_DETERMINISM_FIX"] = "0"
    import torch
    dev = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    runner, step, run_id, fmt = None, "", "", "sentence"
    if args.groot:
        from policy.groot import GrootRunner
        runner = GrootRunner(args.groot)
        runner.blank_images, runner.masker, runner.depth_noise = False, None, ""
        fmt, run_id = runner.format, "gr00t_n15_target_only_atomic_seen"
    elif not args.wiring:
        runner = PolicyRunner(args.ckpt, device=dev, nfe=args.nfe, z0=args.z0)
        runner.blank_images = args.blank_images
        runner.masker = None
        if args.mask:
            from policy.masking import Masker
            runner.masker = Masker(args.mask, fill=args.mask_fill, dilate_px=args.mask_dilate,
                                   refresh=args.mask_refresh)
        # a noise-trained checkpoint is scored at its training noise unless a level is given (Nov 29: on clean
        # depth the d435-trained point-map runs scored 1/300 and 0/300; internal notes)
        runner.depth_noise = args.depth_noise or (runner.cfg.get("depth_noise") or "")
        fmt = runner.format
        ck = Path(args.ckpt)
        step = int(ck.stem.split("_")[-1]) if ck.stem.startswith("ckpt_") else ""
        run_id = ck.parent.name
    note = args.note or ("wiring" if args.wiring else f"{run_id}_{step}")
    out = Path(args.out) if args.out else paths.REPO / "results" / f"{dt.date.today()}_policy_only_{note}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    outdir = Path(args.outdir) if args.outdir else out.with_suffix("")
    commit = paths.code_commit()
    new = needs_header(out)
    f = open(out, "a", newline="")
    import os as _os2
    scene_cols = bool(_os2.environ.get("RUA_SCENES") or _os2.environ.get("RUA_SPLIT"))
    w = csv.DictWriter(f, fieldnames=COLS + (["pp_lift_step"] if getattr(runner, "pickplace", False) else []) + ["model_seconds", "state_err0", "image_err0", "command_mode", "point_error_cm",
                                       "min_dist_cmd_cm", "min_dist_true_cm", "demo_episode", "img_rowdiff0", "waypoint_steps", "waypoint_err_cm",
                                       "objective", "nfe", "z0", "determinism_fix", "depth_noise"]
                       + (["min_dist_twin_cm", "went_to", "twin_moved_cm"]
                          if (args.twin or args.twin_point or args.twin_swap or any(t in paths.VIRTUAL_TASKS for t in args.tasks)) else [])
                       + (["execute", "blend"] if args.blend > 0 else [])
                       + (["policy_seed_offset"] if args.policy_seed_offset or args.only_seeds else [])
                       + (["grasp_shift_xyz"] if args.grasp_shift_cm > 0 else [])
                       + (["point_noise", "grasp_noise_xyz", "place_noise_xyz"] if args.point_noise_cm > 0 else [])
                       + (["wrong_name", "wrong_rule", "wrong_class"] if args.wrong_fixture else [])
                       + (["referent", "referent_dist_cm", "went_to"] if args.referent_min_cm > 0 else [])
                       + (["referent_scored", "referent_category", "success_on_target", "referent_done_at_reset"] if args.referent_clean else [])
                       + (__import__("policy.state_log", fromlist=["x"]).LABEL_COLS if args.state_log else [])
                       + (["swap_ok", "swap_target_px_left", "swap_twin_px_left", "swap_contacts"] if args.twin_swap else [])
                       + (["scenes", "layout_id", "style_id"] if scene_cols else [])
                       + (["mask", "mask_fill", "mask_refresh", "mask_prompts", "mask_keep_frac", "mask_iou",
                           "mask_found_obj", "mask_found_fix", "mask_sam_calls"] if args.mask else []),
                       extrasaction="ignore")
    if new:
        w.writeheader()
    cams = runner.cams if runner else ["left", "right"]
    monitor = None
    if args.monitor:
        from policy.done_head import Monitor
        monitor = Monitor(args.monitor)
        if runner is not None and Path(monitor.ckpt).parent.name != Path(args.ckpt).parent.name:
            raise SystemExit(f"monitor was fit on {monitor.ckpt}, not this checkpoint's run")
    for task in args.tasks:
        ds = paths.task_dir(task)
        H = args.horizon or paths.horizon(task)
        env = sim.make_env(ds, cams=sorted(set(cams) | {"left", "right"}), size=256,
                           depth=bool(runner and (runner.format in ("points_3d", "points_3d_dist", "sentence_pm", "points_3d_pmdist") or args.mask in ("sam3", "sam3_ball"))))
        n_ok = 0
        skip = done_seeds(out, task)
        for i in range(args.shard, args.episodes, args.nshards):
            seed = args.seed0 + i
            if seed in skip or (args.only_seeds is not None and seed not in args.only_seeds):
                continue
            frames = [] if i < args.video else None
            torch.manual_seed(seed + args.policy_seed_offset)   # policy noise is reproducible per episode seed
            if runner is not None:               # depth noise too: every checkpoint sees the same noise per seed
                runner.noise_rng = np.random.default_rng(seed + 31)
                runner.episode_seed = seed + args.policy_seed_offset      # GR00T's noise (policy/groot.py)
            extra_row = {"policy_seed_offset": args.policy_seed_offset} if args.policy_seed_offset or args.only_seeds else {}
            if args.wiring:
                # demo i: reset to its saved state, check the obs pipeline against the recording,
                # then play its actions through the same chunked loop
                obs0 = sim.reset_to_episode(env, ds, i)
                acts = sim.episode_actions(ds, i)
                from policy.data import load_task_table  # noqa: F401  (dataset state for comparison)
                import pandas as pd
                pq = next(ds.glob(f"data/*/episode_{i:06d}.parquet"))
                rec_state0 = np.asarray(pd.read_parquet(pq, columns=["observation.state"]).iloc[0, 0])
                extra_row["state_err0"] = float(np.abs(sim.state16(obs0) - rec_state0).max())
                from policy.extract_frames import decode_video, video_path
                v0 = decode_video(video_path(ds, "left", i))[0].astype(int)
                extra_row["image_err0"] = float(np.abs(sim.images(obs0, ["left"])[0].astype(int) - v0).mean())
                instr = sim.episode_extras(ds, i)[2].get("lang", "")
                r = run_episode(env, task, seed, lambda o, t: acts[t:t + 16], len(acts) + 50,
                                execute=args.execute, blend=args.blend, video=frames, reset_obs=obs0, record=args.save_traj)
            elif runner.format == "pose_path":
                # held-out demo scenes: episodes not in the run's training split
                tr = runner.cfg.get("episodes_json")
                from policy.extract_frames import episode_lengths
                n_eps = len(episode_lengths(ds))
                # no split recorded: the run trained on every demo, so every scene is a training scene
                train_eps = set(json.loads(Path(tr).read_text()).get(task, [])) if tr else set(range(n_eps))
                held = [e for e in range(n_eps) if e not in train_eps] or list(range(n_eps))
                ep = held[i % len(held)]
                obs0 = sim.reset_to_episode(env, ds, ep)
                from policy.data import load_task_table
                if not hasattr(runner, "_tables"):
                    runner._tables = {}
                if task not in runner._tables:
                    runner._tables[task] = load_task_table(task)
                tb = runner._tables[task]
                n = int(tb["lens"][ep]); g0 = int(tb["starts"][ep])
                from policy.label_commands import load_labels
                lbl = {l["episode"]: l for l in load_labels(task, paths.frames_base().parent / "labels")}[ep]
                t_ref = [0]
                runner.set_task(task, lbl["kv_text"], env=env, cmd_opts={"kv_text": lbl["kv_text"]})
                runner.set_demo(tb["states"][g0:g0 + n], t_ref)
                instr = lbl["kv_text"]

                def act_fn(o, t):
                    t_ref[0] = t
                    return runner.act(o)
                r = run_episode(env, task, seed, act_fn, H, execute=args.execute, blend=args.blend, video=frames,
                                reset_obs=obs0, record=args.save_traj)
                extra_row.update(command_mode=f"demo_scene_{ep}" + ("_TRAINED" if ep in train_eps else ""))
            else:
                twin = args.twin or args.twin_point or args.twin_swap or task in paths.VIRTUAL_TASKS
                if twin and not args.demo_scenes:
                    raise SystemExit("twin scenes need --demo-scenes (e.g. runs/twin_heldout50.json)")
                if args.demo_scenes:
                    eps = json.loads(Path(args.demo_scenes).read_text())[task]
                    if i >= len(eps):
                        continue
                    if twin:
                        from policy import twin_data
                        if not hasattr(runner, "_twin_meta"):
                            runner._twin_meta = twin_data.load_meta()
                        obs0 = twin_data.reset_to_twin_episode(env, ds, eps[i], runner._twin_meta.get(eps[i]),
                                                               swap=args.twin_swap)
                        if args.twin_swap:
                            sc = env.twin_swap_check
                            extra_row.update(swap_ok=int(sc["ok"]), swap_target_px_left=sc["target_px_left"],
                                             swap_twin_px_left=sc["twin_px_left"],
                                             swap_contacts=sc["target_contacts"] + sc["twin_contacts"])
                            if not sc["ok"]:
                                print(f"WARNING swapped scene {eps[i]} failed a check: {sc}", flush=True)
                    else:
                        obs0 = sim.reset_to_episode(env, ds, eps[i])
                    extra_row["demo_episode"] = eps[i]
                else:
                    env.rng = np.random.default_rng(seed)
                    obs0 = env.reset()
                instr = env.get_ep_meta().get("lang", "")
                wrong = args.distractor or (args.distractor_rate > 0 and
                                            np.random.default_rng(seed + 991).random() < args.distractor_rate)
                opts = dict(point_error_cm=args.point_error_cm, place_error_cm=args.place_error_cm,
                            distractor=wrong, drop=args.drop, referent_min_cm=args.referent_min_cm,
                            rename=args.rename.replace("_", " "), name_swap=args.name_swap)
                if args.referent_clean:
                    opts["referent_clean"] = True
                if args.wrong_fixture:
                    opts["wrong_fixture"] = True
                if args.canonicalize:
                    opts["canonicalize"] = True
                if args.sentence_rename:
                    opts["sentence_rename"] = True
                if args.twin_point:
                    opts["twin"] = True
                if args.grasp_shift_cm > 0:
                    ang = np.random.default_rng(seed + 5179).uniform(0, 2 * np.pi)
                    opts["grasp_shift"] = args.grasp_shift_cm / 100.0 * np.array([np.cos(ang), np.sin(ang), 0.0])
                    extra_row["grasp_shift_xyz"] = " ".join(f"{v:.4f}" for v in opts["grasp_shift"])
                cmd = runner.set_task(task, instr, env=env, cmd_opts=opts, rng=np.random.default_rng(seed + 7))
                if args.wrong_fixture:
                    extra_row.update(wrong_name=(runner.cmd or {}).get("distractor_name") or "",
                                     wrong_rule=(runner.cmd or {}).get("wrong_rule") or ("object" if wrong else ""),
                                     wrong_class=(runner.cmd or {}).get("wrong_class") or "")
                if args.point_noise_cm > 0 and runner.cmd is not None and "has" in runner.cmd:
                    # ICML item 4 (research 410): a fixed-size error on every present command point. random: uniform
                    # direction; ray: along the left agent camera's ray, behind on even seeds, in front on odd
                    rn = np.random.default_rng(seed + 9091)
                    for k_, key_ in enumerate(("grasp_world", "place_world")):
                        if not runner.cmd["has"][k_] or runner.cmd.get(key_) is None:
                            continue
                        p_ = np.asarray(runner.cmd[key_], float)
                        if args.point_noise_mode == "random":
                            d_ = rn.normal(size=3)
                        else:
                            from simlib.camera import camera_T
                            d_ = p_ - camera_T(env.sim, sim.CAMERAS["left"])[:3, 3]
                            d_ = d_ * (1.0 if seed % 2 == 0 else -1.0)
                        off_ = args.point_noise_cm / 100.0 * d_ / max(float(np.linalg.norm(d_)), 1e-9)
                        runner.cmd[key_] = p_ + off_
                        cmd[key_] = runner.cmd[key_]
                        extra_row[f"{key_.split('_')[0]}_noise_xyz"] = " ".join(f"{v:.4f}" for v in off_)
                    extra_row["point_noise"] = f"{args.point_noise_mode}_{args.point_noise_cm:g}cm"
                instr = cmd["text"]
                from policy.pickplace import commander
                pp = commander(env, runner, task)        # pick / place checkpoints only, else None
                if runner.masker is not None:
                    runner.masker.snap_dir = (outdir / "mask_snaps") if i < max(args.video, 3) else None
                    runner.masker.reset(env, task, instr, tag=f"{task}_ep{i:03d}")
                    if args.mask == "sam3_ball":
                        runner.masker.ball_center = cmd.get("grasp_world")
                track = {"cmd": [], "true": [], "twin": []}
                g_cmd, g_true = cmd.get("grasp_world"), cmd.get("true_grasp_world")
                if twin:
                    from policy.twin_data import twin_position
                    twin0 = twin_position(env).copy()
                    if g_true is None:          # sentence format: no command points; the target at reset
                        g_true = np.asarray(env.sim.data.body_xpos[env.obj_body_id["obj"]]).copy()

                def on_step(o):
                    e = np.asarray(o["robot0_eef_pos"])
                    if twin:
                        track["twin"].append(np.linalg.norm(e - twin_position(env)))
                    if g_cmd is not None:
                        track["cmd"].append(np.linalg.norm(e - g_cmd))
                    if g_true is not None:
                        track["true"].append(np.linalg.norm(e - g_true))
                sig, holder = [], {"prev": None, "last": obs0}

                def act_logged(o, t):
                    ch = runner.act(o)
                    if args.n1_probe:
                        n1_probe(env, runner, o, t, ch, task, seed, slog, g_cmd, g_true, holder, args)
                    if snaps is not None and getattr(runner, "_last_vis", None) is not None:
                        from policy.done_head import pool       # T4: the policy's own pooled vision features
                        snaps["feat_t"].append(int(t))
                        snaps["feat"].append(pool(runner._last_vis, len(runner.cams))[0].cpu().numpy().astype(np.float16))
                        snaps["feat_sn"].append(np.asarray(runner._last_sn, np.float32))
                    if args.log_signals:
                        cn = runner.quant[1].normalize(np.asarray(ch))
                        rec = {"t": int(t), "eef": np.round(np.asarray(o["robot0_eef_pos"]), 4).tolist(),
                               "grip": round(float(np.abs(np.asarray(o.get("robot0_gripper_qpos", [0.0]))).sum()), 4)}
                        k = len(cn) - args.execute
                        if holder["prev"] is not None and k > 0:
                            rec["dis"] = round(float(np.sqrt(((holder["prev"][args.execute:] - cn[:k]) ** 2).mean())), 4)
                        if monitor is not None:
                            rec["prog"] = round(monitor.progress(runner._last_vis, runner._last_sn, task), 4)
                        rec.update(_nav_signals(runner, o, ch, args.execute))
                        holder["prev"] = cn
                        sig.append(rec)
                    return ch

                snaps = None
                if args.save_frames > 0:
                    snaps = {"t": [], "rgb": [], "depth": [], "state": [], "succ": [], "n": 0,
                             "feat_t": [], "feat": [], "feat_sn": []}
                    snap_cams = sorted(set(cams) | {"left", "right"})

                    def _snap(o, t_):
                        snaps["t"].append(t_)
                        snaps["rgb"].append(sim.images(o, snap_cams))
                        dk = [f"{sim.CAMERAS.get(c, c)}_depth" for c in snap_cams]
                        if all(k in o for k in dk):
                            snaps["depth"].append(np.stack([np.asarray(o[k])[::-1] for k in dk]).astype(np.float16))
                        snaps["state"].append(sim.state16(o))
                        snaps["succ"].append(int(bool(env._check_success())))   # goal predicate g(t), labels only
                    _snap(obs0, 0)

                def on_step_l(o):
                    holder["last"] = o
                    on_step(o)
                    if snaps is not None:
                        snaps["n"] += 1
                        if snaps["n"] % args.save_frames == 0:
                            _snap(o, snaps["n"])
                H_run, wp = H, {}
                if args.waypoint_cm > 0:
                    # research D44 (baseline): scripted move to a pre-grasp pose short of the perfect grasp point
                    # along the line from the home pose to it (home rotation), then the policy runs from there;
                    # the move counts against the horizon. Uses simulator truth: an oracle hand-off, for comparison.
                    from policy import homing
                    from policy.commands_gt import perfect_command
                    from policy.variants import world_to_base
                    gw = perfect_command(env, task, rng=np.random.default_rng(seed + 7)).get("grasp_world")
                    if gw is not None:
                        hp = homing.home_pose(None)
                        st0 = sim.state16(obs0)
                        gb = world_to_base(np.asarray(gw, float), st0)
                        d = gb - np.asarray(hp["pos"], float)
                        pre = gb - args.waypoint_cm / 100.0 * d / max(1e-6, float(np.linalg.norm(d)))
                        box = {"o": obs0}

                        def _st(a12):
                            box["o"] = env.step(sim.lerobot_to_env_action(a12))[0]
                            return True
                        hr = homing.drive_home(_st, lambda: sim.state16(box["o"]), {"pos": pre.tolist(), "quat": hp["quat"]},
                                               grip="open", max_steps=int(os.environ.get("RUA_WAYPOINT_MAX", "150")), tol=0.015)
                        obs0 = box["o"]
                        H_run = max(H - hr["home_steps"], 1)
                        ep_, er_ = homing.pose_error(sim.state16(obs0), pre, hp["quat"])
                        wp = {"waypoint_steps": hr["home_steps"],
                              "waypoint_err_cm": round(100 * float(np.linalg.norm(ep_)), 1)}
                slog = None
                if args.state_log:
                    from policy.state_log import RoboCasaStateLog
                    slog = RoboCasaStateLog(env, task)
                    gw_ = (getattr(runner, "cmd", None) or {}).get("grasp_world")
                    slog.T = None if gw_ is None else list(np.asarray(gw_, float))      # D83: T = commanded point
                swapped = None
                if args.referent_clean and wrong and cmd.get("distractor_name"):
                    swapped = score_on_referent(env, cmd["distractor_name"])
                    extra_row["referent_done_at_reset"] = int(bool(swapped.check()))   # excluded in the readout
                try:
                    r = run_episode(env, task, seed, act_logged, H_run, execute=args.execute, blend=args.blend,
                                    video=frames, reset_obs=obs0, record=args.save_traj, on_step=on_step_l, slog=slog,
                                    post_success=args.post_success, replan=pp.switched if pp else None)
                finally:
                    if swapped is not None:
                        extra_row["success_on_target"] = int(bool(swapped.original()))
                        swapped.restore()
                if args.referent_clean:
                    extra_row.update(referent_scored=int(swapped is not None),
                                     referent_category=cmd.get("referent_category", ""))
                r.update(wp)
                if snaps is not None:
                    fd = outdir / "frames"
                    fd.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(fd / f"{task}_s{seed}.npz", t=np.asarray(snaps["t"]), rgb=np.stack(snaps["rgb"]),
                                        state=np.stack(snaps["state"]), cams=np.array(snap_cams),
                                        succ=np.asarray(snaps["succ"]), post_success=args.post_success,
                                        feat_t=np.asarray(snaps["feat_t"]), feat_sn=np.asarray(snaps["feat_sn"]),
                                        **({"feat": np.stack(snaps["feat"])} if snaps["feat"] else {}),
                                        success=r["success"], steps=r["steps"], horizon=H_run, seed=seed,
                                        command=json.dumps(getattr(runner, "cmd", None) or {}, default=str),
                                        **({"depth": np.stack(snaps["depth"])} if snaps["depth"] else {}))
                if slog is not None:
                    extra_row.update(slog.label(H_run, r["steps"], bool(r["success"])))
                    outdir.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(outdir / f"{task}_ep{i:03d}_state.npz", **slog.arrays())
                if args.log_signals:
                    fin = {}
                    if monitor is not None:          # the state the episode ended in (success or horizon)
                        runner.act(holder["last"])
                        fin["prog_final"] = round(monitor.progress(runner._last_vis, runner._last_sn, task), 4)
                    sp = outdir / f"signals_{task}_shard{args.shard}.jsonl"
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    with open(sp, "a") as fh:
                        fh.write(json.dumps({"task": task, "seed": seed, "success": r["success"], "steps": r["steps"],
                                             "execute": args.execute, **fin, "signals": sig}) + "\n")
                mode = "name_swap" if args.name_swap else "blank_images" if args.blank_images else ("distractor" if wrong else "perfect") + (f"_rate{args.distractor_rate:g}" if args.distractor_rate else "") \
                    if (args.distractor or args.distractor_rate) else (f"drop_{args.drop}" if args.drop else
                                                             (f"rename" if args.rename else "perfect"))
                if args.canonicalize:
                    mode += "_canon"
                smode = "sentence" + ("_rename" if args.sentence_rename and args.rename else "") + \
                    ("_canon" if args.sentence_rename and args.canonicalize else "")
                extra_row.update(command_mode={"sentence": smode, "diffusion_policy": "task_onehot"}.get(runner.format, mode),
                                 point_error_cm=args.point_error_cm or (f"place{args.place_error_cm:g}"
                                                                         if args.place_error_cm else 0.0),
                                 min_dist_cmd_cm=round(100 * min(track["cmd"]), 1) if track["cmd"] else "",
                                 min_dist_true_cm=round(100 * min(track["true"]), 1) if track["true"] else "")
                if args.referent_min_cm > 0 and wrong:
                    dc_, dt_ = min(track["cmd"] or [np.inf]), min(track["true"] or [np.inf])
                    extra_row.update(referent=cmd.get("distractor_name") or "",
                                     referent_dist_cm=round(100 * float(np.linalg.norm(np.asarray(g_cmd) - np.asarray(g_true))), 1)
                                     if g_cmd is not None and g_true is not None else "",
                                     went_to=("neither" if min(dc_, dt_) > 0.05 else "referent" if dc_ < dt_ else "target"))
                if args.waypoint_cm > 0:
                    extra_row["command_mode"] = f'{extra_row["command_mode"]}_waypoint{args.waypoint_cm:g}'
                    extra_row.update({k: r.get(k, "") for k in ("waypoint_steps", "waypoint_err_cm")})
                if twin:
                    # which copy the gripper went to: the one it came closer to, if within 5 cm (as the N2
                    # distractor test); the twin's live position, the target's position at reset
                    dt_, dw_ = min(track["true"] or [np.inf]), min(track["twin"] or [np.inf])
                    extra_row.update(command_mode=("twin_swap_" if args.twin_swap else "")
                                     + ("twin_point" if args.twin_point else "twin_perfect")
                                     + ("" if runner.format != "sentence" else "_sentence"),
                                     min_dist_twin_cm=round(100 * dw_, 1),
                                     went_to=("neither" if min(dt_, dw_) > 0.05 else "target" if dt_ < dw_ else "twin"),
                                     twin_moved_cm=round(100 * float(np.linalg.norm(twin_position(env) - twin0)), 1))
            # render sanity at reset: mean change between neighbouring pixel rows (about 6 clean, 25+ corrupt)
            extra_row["img_rowdiff0"] = round(float(np.abs(np.diff(sim.images(obs0, ["left"])[0].astype(np.int16),
                                                                   axis=0)).mean()), 1)
            if extra_row["img_rowdiff0"] > 20:
                print(f"WARNING corrupt-looking render at reset: rowdiff {extra_row['img_rowdiff0']}", flush=True)
            if scene_cols:
                extra_row.update(scenes=_os2.environ.get("RUA_SCENES") or _os2.environ.get("RUA_SPLIT"),
                                 layout_id=int(getattr(env, "layout_id", -1)), style_id=int(getattr(env, "style_id", -1)))
            if runner is not None and runner.masker is not None:
                extra_row.update(runner.masker.summary(), mask_refresh=args.mask_refresh)
            if getattr(runner, "pickplace", False):
                extra_row["pp_lift_step"] = "" if pp is None or pp.t_lift is None else pp.t_lift
            n_ok += r["success"]
            row = dict(task=task, episode=i, seed=seed, success=r["success"], seconds=r["seconds"], llm_calls=0,
                       input_tokens=0, output_tokens=0, cost_usd=0, code_commit=commit, checkpoint_step=step,
                       format=fmt, run_id=run_id or "wiring", steps=r["steps"], instruction=instr,
                       model_seconds=r["model_seconds"],
                       objective=getattr(runner, "objective", ""), nfe=getattr(runner, "nfe", ""),
                       z0=getattr(runner, "z0", ""),
                       determinism_fix=int(__import__("policy.determinism", fromlist=["x"]).enabled()),
                       depth_noise=(getattr(runner, "depth_noise", "") or "clean") if runner else "",
                       **({"execute": args.execute, "blend": args.blend} if args.blend > 0 else {}),
                       **extra_row)
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row[k] for k in ("task", "episode", "success", "steps", "seconds", "instruction")}
                             | extra_row), flush=True)
            if frames:
                import imageio
                outdir.mkdir(parents=True, exist_ok=True)
                imageio.mimsave(outdir / f"{task}_ep{i:03d}_{'ok' if r['success'] else 'fail'}.mp4", frames, fps=20)
            if args.save_traj and "traj" in r:
                outdir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(outdir / f"{task}_ep{i:03d}_traj.npz", success=r["success"],
                                    final_state=env.sim.get_state().flatten(), **r["traj"])
        env.close()
        n_run = len(range(args.shard, args.episodes, args.nshards))
        print(f"EVAL {task}: {n_ok}/{n_run} succeeded", flush=True)
    f.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
