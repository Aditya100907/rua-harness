"""Policy-led hand-off: signals that tell, at run time, that the policy is unsure or stuck (STANDING_ORDERS
"More avenues" item 2, Nov 29).

The agent today decides when to call the policy and how long to let it run; a failed call runs to its time
limit. Here the policy itself says "I am stuck / unsure, hand back". No training: every signal is computed
from what the policy already outputs at inference.

Signals, one record per action chunk (predict 16, execute 8), all in the policy's normalized action units:
  dis    overlap disagreement: RMS between the 8 actions the previous chunk planned but did not execute and the
         first 8 actions of the new chunk (both are plans for the same 8 control steps)
  ens    ensemble disagreement: RMS between this chunk's first 8 actions and the mean of the other members'
         chunks on the same observation (members: the same recipe trained with other seeds; --members)
  svar   sample spread (MeanFlow / flow matching only, random noise): mean per-dimension std of the first 8
         actions over --samples extra noise draws on the same observation
  eef, grip   hand position (world, m) and gripper opening, for the stall signal (computed offline: how far
         the hand moved over the last W steps)

Modes:
  log      run the policy to the horizon (stopping on the simulator's success check, grading only), write
           per-chunk signals to <outdir>/signals_<task>_shard<k>.jsonl and a results CSV
  analyze  AUC of each signal for final failure at matched times, and a two-fold hand-back rule
           (threshold set on one half of the seeds, scored on the other) against a plain time cap
  loop     the policy-led hand-off loop: run_skill stops early with reason "stuck"/"unsure" when a signal
           crosses its threshold, and a scripted caller re-commands (see `loop` below)

    python -m policy.unsure log --ckpt CK [--members CK1 CK2] [--samples 4] --tasks OpenDrawer --episodes 50
    python -m policy.unsure analyze DIR [DIR ...]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import time
from pathlib import Path

import numpy as np

from policy import paths, sim

SIGNALS = ("dis", "ens", "svar")


def rms(a, b) -> float:
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).mean()))


class Signals:
    """Per-chunk uncertainty signals for one PolicyRunner (the one whose actions are executed)."""

    def __init__(self, runner, execute: int = 8, members=(), samples: int = 0):
        self.runner, self.execute, self.members, self.samples = runner, execute, list(members), samples
        if samples and runner.z0 == "zero":
            raise SystemExit("--samples needs a checkpoint that samples noise (MeanFlow or flow matching)")
        self.prev = None

    def reset(self, task, instruction, env, cmd_opts, seed):
        self.prev = None
        for m in self.members:          # same command (same rng seed) as the main runner
            m.set_task(task, instruction, env=env, cmd_opts=cmd_opts, rng=np.random.default_rng(seed + 7))

    def _resample(self):
        """`samples` extra chunks on the observation the runner just saw (reuses its vision tokens)."""
        r, torch = self.runner, self.runner.torch
        k = self.samples
        vis = r._last_vis.float().repeat(k, 1, 1)
        st = torch.as_tensor(r._last_sn, dtype=torch.float32, device=r.device)[None].repeat(k, 1)
        with torch.no_grad():
            a = r.policy.act(None, st, vis_tokens=vis, nfe=r.nfe)
        return a.float().cpu().numpy()          # the policy's output space is the quantile-normalized space

    def record(self, obs, t, chunk_raw) -> dict:
        qa = self.runner.quant[1]
        cn = qa.normalize(np.asarray(chunk_raw))
        e = self.execute
        rec = {"t": int(t), "eef": np.round(np.asarray(obs["robot0_eef_pos"]), 4).tolist(),
               "grip": round(float(np.abs(np.asarray(obs.get("robot0_gripper_qpos", [0.0]))).sum()), 4)}
        if self.prev is not None and len(cn) > e:
            rec["dis"] = round(rms(self.prev[e:], cn[:len(cn) - e]), 4)
        self.prev = cn
        if self.members:
            others = np.stack([qa.normalize(np.asarray(m.act(obs))) for m in self.members])
            rec["ens"] = round(rms(cn[:e], others[:, :e].mean(0)), 4)
        if self.samples:
            s = self._resample()                                     # [k, 16, 12], normalized
            rec["svar"] = round(float(np.concatenate([s, cn[None]])[:, :e].std(0).mean()), 4)
        return rec


# ---------------------------------------------------------------- log mode

def _runner(ck, device):
    from policy.eval import PolicyRunner
    return PolicyRunner(ck, device=device)


def log(args) -> None:
    import torch
    dev = args.device or "cpu"
    runner = _runner(args.ckpt, dev)
    members = [_runner(c, dev) for c in args.members]
    sig = Signals(runner, args.execute, members, args.samples)
    ck = Path(args.ckpt)
    step, run_id = int(ck.stem.split("_")[-1]), ck.parent.name
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    import os
    commit = os.environ.get("UNSURE_COMMIT") or paths.code_commit()   # files-only sync: the job passes its commit
    from policy.eval import COLS
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS + ["model_seconds", "signal_seconds", "members", "samples"],
                       extrasaction="ignore")
    if new:
        w.writeheader()
    done = {(e["task"], e["seed"]) for e in load([outdir])}          # resume: skip episodes already logged
    for task in args.tasks:
        ds = paths.task_dir(task)
        H = args.horizon or paths.horizon(task)
        env = sim.make_env(ds, cams=sorted(set(runner.cams) | {"left", "right"}), size=256)
        for i in range(args.shard, args.episodes, args.nshards):
            seed = args.seed0 + i
            if (task, seed) in done:
                continue
            torch.manual_seed(seed)
            env.rng = np.random.default_rng(seed)
            obs = env.reset()
            instr = env.get_ep_meta().get("lang", "")
            cmd = runner.set_task(task, instr, env=env, cmd_opts={}, rng=np.random.default_rng(seed + 7))
            sig.reset(task, instr, env, {}, seed)
            recs, t, success, t0, model_s, sig_s = [], 0, False, time.time(), 0.0, 0.0
            while t < H and not success:
                tm = time.time()
                chunk = runner.act(obs)
                model_s += time.time() - tm
                tm = time.time()
                recs.append(sig.record(obs, t, chunk))
                sig_s += time.time() - tm
                for a in sim.lerobot_to_env_action(np.asarray(chunk)[:args.execute]):
                    obs, _, _, _ = env.step(a)
                    t += 1
                    if env._check_success():          # grading only: ends the episode, never a signal input
                        success = True
                        break
                    if t >= H:
                        break
            with open(outdir / f"signals_{task}_shard{args.shard}.jsonl", "a") as fh:
                fh.write(json.dumps({"task": task, "seed": seed, "success": int(success), "steps": t, "horizon": H,
                                     "execute": args.execute, "run_id": run_id, "signals": recs}) + "\n")
            row = dict(task=task, episode=i, seed=seed, success=int(success), seconds=round(time.time() - t0, 2),
                       llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0, code_commit=commit,
                       checkpoint_step=step, format=runner.format, run_id=run_id, steps=t, instruction=cmd["text"],
                       model_seconds=round(model_s, 2), signal_seconds=round(sig_s, 2),
                       members=" ".join(Path(c).parent.name for c in args.members), samples=args.samples)
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row[k] for k in ("task", "seed", "success", "steps", "seconds", "signal_seconds")}),
                  flush=True)
        env.close()
    f.close()


# ---------------------------------------------------------------- analyze mode

def load(dirs) -> list[dict]:
    eps = []
    for d in dirs:
        for fn in sorted(glob.glob(str(Path(d) / "signals_*.jsonl"))):
            eps += [json.loads(l) for l in open(fn) if l.strip()]
    return list({(e["task"], e["seed"]): e for e in eps}.values())


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def series(e: dict, name: str, window: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """(chunk start times, score known at that time; higher = more likely failing).
    dis/ens/svar: mean over the chunks of the last `window` steps.  stallW: minus how far (cm) the hand
    moved over the last W steps.  Before any value exists the score is NaN."""
    s = e["signals"]
    ts = np.array([r["t"] for r in s])
    if name.startswith("stall"):
        W = int(name[5:] or 40)
        p = np.array([r["eef"] for r in s])
        out = np.full(len(s), np.nan)
        for i in range(len(s)):
            if ts[i] < W:
                continue
            j = np.searchsorted(ts, ts[i] - W)
            out[i] = -100 * np.linalg.norm(p[j:i + 1] - p[i], axis=1).max()
        return ts, out
    base = name.split("_")[0]
    v = np.array([r.get(base, np.nan) for r in s], float)
    if name.endswith("_cum"):                          # running mean from the start
        c = np.nancumsum(v)
        n = np.cumsum(~np.isnan(v))
        return ts, np.where(n > 0, c / np.maximum(n, 1), np.nan)
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        j = np.searchsorted(ts, ts[i] - window + 1)
        seg = v[j:i + 1]
        if np.isfinite(seg).any():
            out[i] = np.nanmean(seg)
    return ts, out


def value_at(e, name, t) -> float:
    ts, v = series(e, name)
    i = np.searchsorted(ts, t, side="right") - 1
    return float(v[i]) if i >= 0 else float("nan")


def auc_over_time(eps, name, times) -> list[dict]:
    """At each time t: among episodes still running at t (not yet succeeded), AUC of the score for final
    failure. Failures run to the horizon, so they are all still running; successes drop out as they finish."""
    out = []
    for t in times:
        live = [e for e in eps if e["steps"] > t]
        ok = [value_at(e, name, t) for e in live if e["success"]]
        bad = [value_at(e, name, t) for e in live if not e["success"]]
        ok, bad = [x for x in ok if np.isfinite(x)], [x for x in bad if np.isfinite(x)]
        out.append({"t": t, "n_ok": len(ok), "n_fail": len(bad),
                    "auc": round(auroc(bad, ok), 3) if len(ok) >= 3 and len(bad) >= 3 else None})
    return out


def fire_time(e, name, thr, t_min) -> int | None:
    """First chunk time >= t_min where the score is above thr (cap: name 'cap', thr = the step)."""
    if name == "cap":
        return int(thr) if e["steps"] > thr else None
    ts, v = series(e, name)
    for t, x in zip(ts, v):
        if t >= t_min and np.isfinite(x) and x > thr:
            return int(t)
    return None


def pick_threshold(eps, name, t_min, max_false: float):
    """Lowest threshold (or earliest cap) that fires on at most max_false of the successes before they succeed."""
    ok = [e for e in eps if e["success"]]
    if name == "cap":
        H = max(e["horizon"] for e in eps)
        for c in range(t_min, H + 1, 8):
            if sum(e["steps"] > c for e in ok) <= max_false * len(ok):
                return c
        return H
    # candidate thresholds: each success's peak score before it succeeded
    peaks = []
    for e in ok:
        ts, v = series(e, name)
        m = v[(ts >= t_min) & np.isfinite(v)]
        peaks.append(m.max() if len(m) else -np.inf)
    peaks = np.sort(peaks)[::-1]
    k = int(np.floor(max_false * len(ok)))          # allow k successes to fire
    return float(peaks[k]) if k < len(peaks) else float(peaks[-1])


def rule_eval(eps, name, thr, t_min) -> dict:
    ok = [e for e in eps if e["success"]]
    bad = [e for e in eps if not e["success"]]
    ft = (lambda e: fire_time_combo(e, name[:-4], thr[0], thr[1], t_min)) if name.endswith("+cap") \
        else (lambda e: fire_time(e, name, thr, t_min))
    fo = [ft(e) for e in ok]
    fb = [ft(e) for e in bad]
    lost = sum(x is not None and x < e["steps"] for e, x in zip(ok, fo))
    fired = [x for x in fb if x is not None]
    saved = sum(e["steps"] - x for e, x in zip(bad, fb) if x is not None)
    total_fail = sum(e["steps"] for e in bad)
    return {"ok": len(ok), "fail": len(bad), "succ_lost": lost, "fail_fired": len(fired),
            "median_fire_step": int(np.median(fired)) if fired else None,
            "fail_steps_saved_frac": round(saved / max(total_fail, 1), 3),
            "all_steps_saved_frac": round((saved - sum(e["steps"] - x for e, x in zip(ok, fo) if x is not None
                                                        and x < e["steps"])) / max(sum(e["steps"] for e in eps), 1), 3)}


def fire_time_combo(e, name, thr_sig, cap, t_min):
    a = fire_time(e, name, thr_sig, t_min)
    b = fire_time(e, "cap", cap, t_min)
    xs = [x for x in (a, b) if x is not None]
    return min(xs) if xs else None


def twofold(eps, name, t_min, max_false) -> dict:
    """Threshold from even seeds scored on odd seeds and the reverse; counts summed."""
    tot = {}
    thrs = []
    for a, b in ((0, 1), (1, 0)):
        cal = [e for e in eps if e["seed"] % 2 == a]
        test = [e for e in eps if e["seed"] % 2 == b]
        if not any(e["success"] for e in cal):
            return {}
        if name.endswith("+cap"):                 # signal OR cap, each allowed half of the false budget
            sname = name[:-4]
            thr = (pick_threshold(cal, sname, t_min, max_false / 2), pick_threshold(cal, "cap", t_min, max_false / 2))
            thrs.append([round(x, 4) for x in thr])
            r = rule_eval(test, name, thr, t_min)
        else:
            thr = pick_threshold(cal, name, t_min, max_false)
            thrs.append(round(thr, 4))
            r = rule_eval(test, name, thr, t_min)
        for k, v in r.items():
            if k == "median_fire_step":
                tot.setdefault(k, []).append(v)
            elif k.endswith("frac"):
                tot.setdefault(k, []).append(v)
            else:
                tot[k] = tot.get(k, 0) + v
    tot["median_fire_step"] = [x for x in tot["median_fire_step"] if x is not None]
    tot["median_fire_step"] = int(np.mean(tot["median_fire_step"])) if tot["median_fire_step"] else None
    for k in ("fail_steps_saved_frac", "all_steps_saved_frac"):
        tot[k] = round(float(np.mean(tot[k])), 3)
    tot["thresholds"] = thrs
    return tot


def analyze(args) -> None:
    eps = load(args.dirs)
    have = {k for e in eps for r in e["signals"] for k in r}
    names = [n for n in SIGNALS if n in have]
    names = [v for n in names for v in (n, n + "_cum")] + ["stall40", "stall80"]
    times = [int(x) for x in args.times.split(",")]
    groups = [(t, [e for e in eps if e["task"] == t]) for t in sorted({e["task"] for e in eps})]
    if len(groups) > 1:
        groups.append(("pooled", eps))
    res = {"dirs": args.dirs, "n": len(eps), "groups": {}}
    for g, ge in groups:
        gr = {"n": len(ge), "success": sum(e["success"] for e in ge), "auc": {}, "rule": {}}
        for n in names:
            gr["auc"][n] = auc_over_time(ge, n, times)
            gr["rule"][n] = twofold(ge, n, args.t_min, args.max_false)
        gr["rule"]["cap"] = twofold(ge, "cap", args.t_min, args.max_false)
        for n in names:
            gr["rule"][n + "+cap"] = twofold(ge, n + "+cap", args.t_min, args.max_false)
        res["groups"][g] = gr
        print(f"== {g}: {gr['success']}/{gr['n']} succeed")
        print("  AUC for failure among episodes still running at t (n_ok/n_fail):")
        print("   " + " ".join(f"{t:>6}" for t in times))
        for n in names:
            print(f"   {n:<9}" + " ".join(f"{(a['auc'] if a['auc'] is not None else float('nan')):6.2f}"
                                          for a in gr["auc"][n]))
        print("   live    " + " ".join(f"{a['n_ok']:>2}/{a['n_fail']:<3}" for a in gr["auc"][names[0]]))
        print(f"  hand-back rule, two-fold, <= {args.max_false:.0%} successes cut, t >= {args.t_min}:")
        for n, r in gr["rule"].items():
            if r:
                print(f"   {n:<13} succ lost {r['succ_lost']}/{r['ok']}  fail fired {r['fail_fired']}/{r['fail']}"
                      f"  median fire {r['median_fire_step']}  fail steps saved {r['fail_steps_saved_frac']:.0%}"
                      f"  all steps saved {r['all_steps_saved_frac']:.0%}  thr {r['thresholds']}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- loop mode (policy-led hand-off)

class HandBack:
    """stop_check for run_skill: score this call's signals as `analyze` does; fire once the score is above
    `thr` at a call-local time >= t_min. Returns "stuck" for the stall signal, "unsure" for the others."""

    def __init__(self, signals: Signals, name: str, thr: float, t_min: int):
        self.sig, self.name, self.thr, self.t_min = signals, name, thr, t_min
        self.recs = []
        if signals is not None:
            self.sig.prev = None
        self.fired_at = None

    def __call__(self, obs, chunk, steps):
        if self.name != "cap":
            self.recs.append(self.sig.record(obs, steps, chunk))
        else:                                      # hand motion only (for the agent's report)
            self.recs.append({"t": int(steps), "eef": np.asarray(obs["robot0_eef_pos"]).tolist(),
                              "grip": float(np.abs(np.asarray(obs.get("robot0_gripper_qpos", [0.0]))).sum())})
        if self.name == "cap":                    # the fixed-time hand-back: thr is the step limit of one call
            if steps >= self.thr:
                self.fired_at = steps
                return "time"
            return None
        if steps < self.t_min:
            return None
        ts, v = series({"signals": self.recs}, self.name)
        if np.isfinite(v[-1]) and v[-1] > self.thr:
            self.fired_at = steps
            return "stuck" if self.name.startswith("stall") else "unsure"
        return None


def _lerobot(pos=(0, 0, 0), rot=(0, 0, 0), grip=-1.0) -> np.ndarray:
    a = np.zeros(12)
    a[4] = -1.0                 # arm mode (as in every demo)
    a[5:8], a[8:11], a[11] = pos, rot, grip
    return a


def recover(env, obs, goal: np.ndarray, budget: int) -> tuple[dict, int, bool]:
    """Scripted recovery move: open the gripper (8 steps), then drive the hand (state16[7:14], base frame) to
    `goal` with a proportional controller. Real control steps, counted against the episode's time."""
    from scipy.spatial.transform import Rotation as R
    t, success = 0, False
    for k in range(budget):
        st = sim.state16(obs)
        dp = goal[0:3] - st[7:10]
        dr = (R.from_quat(goal[3:7]) * R.from_quat(st[10:14]).inv()).as_rotvec()
        if k >= 8 and np.linalg.norm(dp) < 0.01 and np.linalg.norm(dr) < 0.05:
            break
        a = _lerobot() if k < 8 else _lerobot(np.clip(dp / 0.05 * 0.5, -0.4, 0.4), np.clip(dr / 0.5 * 0.5, -0.4, 0.4))
        obs, _, _, _ = env.step(sim.lerobot_to_env_action(a))
        t += 1
        if env._check_success():              # grading only
            success = True
            break
    return obs, t, success


def load_rules(path: str, signal: str) -> dict:
    """Per-task threshold for `signal` from an `analyze --json` file: the mean of the two folds' thresholds."""
    res = json.loads(Path(path).read_text())
    return {g: float(np.mean(r["rule"][signal]["thresholds"])) for g, r in res["groups"].items()
            if r["rule"].get(signal)}


AGENT_PROMPT = """You supervise a robot arm in a kitchen. A learned skill policy is doing this task: "{task}".
The policy has handed control back to you: it reports that it is {reason} ({why}). It has used {used:.1f} s of the
{total:.1f} s budget; {left:.1f} s remain. Hand position change over the last 2 s: {moved:.1f} cm. Gripper: {grip}.
Earlier hand-backs this episode: {history}.
The camera images below show the scene now.

Choose one action:
- "retry_here": give the same command again from where the hand is now
- "retry_home": open the gripper, move the hand back to its start pose, then give the command again
- "retry_backoff": open the gripper, move the hand 8 cm up and 5 cm back, then give the command again
- "stop": end the episode now (the task is done, or more tries will not help)
Answer with JSON only: {{"action": "<one of the four>", "reason": "<short>"}}"""


class AgentCaller:
    """Qwen3.8-Flash-Next (ycrc-llm, free) picks the recovery after a hand-back. Sees the task text, the
    policy's own report (reason, time, hand motion, gripper) and the left and right camera images; never
    simulator ground truth."""

    def __init__(self, log_path: Path, model: str = "Qwen3.8-Flash-Next", effort: str = "high"):
        import os
        from policy.commander.open_model import Chat, server_url
        self.chat = Chat(url=server_url(os.environ["OPENAI_BASE_URL"]), model=model, max_tokens=8000, timeout=600,
                         log_path=log_path, api_key=os.environ.get("OPENAI_API_KEY", ""), json_schema=None,
                         extra={"reasoning_effort": effort} if effort else {}, retries=3)

    def __call__(self, task, reason, why, used, total, moved, grip, history, imgs) -> str:
        from policy.commander.open_model import parse_json, png_b64
        text = AGENT_PROMPT.format(task=task, reason=reason, why=why, used=used, total=total, left=total - used,
                                   moved=moved, grip=grip, history=history or "none")
        content = [{"type": "text", "text": text}]
        for c in ("left", "right"):
            if c in imgs:
                content += [{"type": "text", "text": f"{c} camera:"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_b64(imgs[c], 256)}}]
        try:
            reply = parse_json(self.chat([{"role": "user", "content": content}])) or {}
        except Exception as e:                       # endpoint down: fall back to the scripted default
            print(f"agent call failed: {e}", flush=True)
            reply = {}
        a = reply.get("action", "")
        return a if a in ("retry_here", "retry_home", "retry_backoff", "stop") else "retry_home"


def loop(args) -> None:
    import os
    import torch
    from policy.run_skill import _runner as rs_runner, run_skill
    from policy.eval import COLS
    dev = args.device or "cpu"
    runner = rs_runner(args.ckpt, dev)                     # the instance run_skill will use
    members = [_runner(c, dev) for c in args.members]
    thr = load_rules(args.rules, args.signal) if args.condition != "fixed" else {}
    agent_dir = Path(args.out).with_suffix("") if args.condition == "agent" else None
    ck = Path(args.ckpt)
    step, run_id = int(ck.stem.split("_")[-1]), ck.parent.name
    commit = os.environ.get("UNSURE_COMMIT") or paths.code_commit()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    f = open(out, "a", newline="")
    done = {(r["task"], r["seed"]) for r in csv.DictReader(open(out))} if out.exists() and out.stat().st_size else set()
    extra = ["condition", "signal", "threshold", "handbacks", "handback_steps", "recover_steps", "success_try",
             "model_seconds", "members", "samples", "agent_actions", "llm_seconds"]
    w = csv.DictWriter(f, fieldnames=COLS + extra, extrasaction="ignore")
    if new:
        w.writeheader()
    for task in args.tasks:
        ds = paths.task_dir(task)
        H = args.horizon or paths.horizon(task)
        env = sim.make_env(ds, cams=sorted(set(runner.cams) | {"left", "right"}), size=256)
        for i in range(args.shard, args.episodes, args.nshards):
            seed = args.seed0 + i
            if (task, str(seed)) in done:                    # resume
                continue
            torch.manual_seed(seed)
            env.rng = np.random.default_rng(seed)
            obs = env.reset()
            instr = env.get_ep_meta().get("lang", "")
            cmd = runner.set_task(task, instr, env=env, cmd_opts={}, rng=np.random.default_rng(seed + 7))
            command = dict(runner.cmd) if runner.cmd else None
            home = sim.state16(obs)[7:14].copy()
            sig = Signals(runner, args.execute, members, args.samples)
            sig.reset(task, instr, env, {}, seed)
            t, success, hbs, rec_steps, tries, t0, model_s = 0, False, [], 0, 0, time.time(), 0.0
            th = thr.get(task, thr.get("pooled")) if thr else None
            agent = AgentCaller(agent_dir / f"{task}_{seed}_calls.jsonl") if agent_dir else None
            if agent_dir:
                agent_dir.mkdir(parents=True, exist_ok=True)
            acts = []
            while t < H and not success:
                tries += 1
                check = None
                if args.condition != "fixed" and len(hbs) < args.max_handbacks:
                    check = HandBack(sig, args.signal, th, args.t_min)
                r = run_skill(env, instr, max_seconds=1e9, checkpoint=args.ckpt, task=task, command=command,
                              max_steps=H - t, execute=args.execute, device=dev, obs=obs, stop_check=check)
                t += r["steps"]
                obs = r["obs"]
                model_s += r["model_seconds"]
                success = r["grading_only"]["success"]
                if success or r["reason"] not in ("stuck", "unsure", "time"):
                    break
                hbs.append(f"{r['reason']}@{t}")
                # the caller's move: scripted recovery (or the agent's choice), then the same command again
                move = args.condition
                if move == "stop":                     # the caller gives up at the first hand-back (saves time)
                    break
                if agent is not None:
                    p = np.array([x["eef"] for x in check.recs])
                    moved = 100 * float(np.linalg.norm(p[-1] - p[max(0, len(p) - 6)]))
                    why = {"stuck": "the hand has barely moved for 2 s",
                           "time": "its time slice for this call ran out"}.get(r["reason"],
                                                                               "its action plans disagree")
                    grip = f"finger opening {100 * check.recs[-1]['grip']:.1f} cm (about 8 cm is fully open)"
                    a = agent(cmd["text"], r["reason"], why, t / 20, H / 20, moved, grip, "; ".join(acts), r["images"])
                    acts.append(a)
                    if a == "stop":
                        break
                    move = {"retry_here": "here", "retry_home": "home", "retry_backoff": "lift"}[a]
                goal = home.copy()
                if move == "lift":                     # back off: up 8 cm and toward the robot 5 cm, same rotation
                    goal = sim.state16(obs)[7:14].copy()
                    goal[0:3] += np.array([-0.05, 0.0, 0.08])
                if move in ("home", "lift"):
                    obs, k, success = recover(env, obs, goal, min(args.recover_budget, H - t))
                    t += k
                    rec_steps += k
            ch = agent.chat if agent else None
            row = dict(task=task, episode=i, seed=seed, success=int(success), seconds=round(time.time() - t0, 2),
                       llm_calls=ch.n if ch else 0, input_tokens=ch.prompt_tokens if ch else 0,
                       output_tokens=ch.completion_tokens if ch else 0, cost_usd=0, code_commit=commit,
                       checkpoint_step=step, format=runner.format, run_id=run_id, steps=t, instruction=cmd["text"],
                       condition=args.condition, agent_actions=" ".join(acts), llm_seconds=round(ch.seconds, 1) if ch else 0, signal=args.signal if thr else "", threshold=th if thr else "",
                       handbacks=len(hbs), handback_steps=" ".join(hbs), recover_steps=rec_steps,
                       success_try=tries if success else "", model_seconds=round(model_s, 2),
                       members=" ".join(Path(c).parent.name for c in args.members), samples=args.samples)
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row[k] for k in ("task", "seed", "condition", "success", "steps", "handback_steps")}),
                  flush=True)
        env.close()
    f.close()


def summary(args) -> None:
    """Loop CSVs -> per (checkpoint, condition, task): success, robot time, successes per robot minute,
    hand-backs, LLM calls and seconds."""
    rows = []
    for fn in args.csvs:
        rows += list(csv.DictReader(open(fn)))
    rows = list({(r["run_id"], r.get("condition", "log"), r.get("signal", ""), r["task"], r["seed"]): r
                 for r in rows}.values())
    keys = sorted({(r["run_id"], r.get("condition", "log"), r.get("signal", "")) for r in rows})
    print("| checkpoint | condition | signal | task | success | robot s / episode | successes per robot min "
          "| hand-backs / ep | LLM calls / ep | LLM s / ep |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        g = [r for r in rows if (r["run_id"], r.get("condition", "log"), r.get("signal", "")) == k]
        for task in sorted({r["task"] for r in g}) + ["all"]:
            h = [r for r in g if task in ("all", r["task"])]
            n, ok = len(h), sum(int(r["success"]) for r in h)
            sec = sum(int(r["steps"]) for r in h) / 20
            hb = np.mean([int(r.get("handbacks") or 0) for r in h])
            lc = np.mean([int(r.get("llm_calls") or 0) for r in h])
            ls = np.mean([float(r.get("llm_seconds") or 0) for r in h])
            print(f"| {k[0]} | {k[1]} | {k[2]} | {task} | {ok}/{n} | {sec / n:.1f} | {60 * ok / max(sec, 1e-9):.2f} "
                  f"| {hb:.2f} | {lc:.2f} | {ls:.1f} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    lg = sub.add_parser("log")
    lg.add_argument("--ckpt", required=True)
    lg.add_argument("--members", nargs="*", default=[], help="other checkpoints for ensemble disagreement")
    lg.add_argument("--samples", type=int, default=0, help="extra noise draws per chunk (MeanFlow / FM only)")
    lg.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    lg.add_argument("--episodes", type=int, default=50)
    lg.add_argument("--seed0", type=int, default=1000)
    lg.add_argument("--execute", type=int, default=8)
    lg.add_argument("--horizon", type=int, default=0)
    lg.add_argument("--shard", type=int, default=0)
    lg.add_argument("--nshards", type=int, default=1)
    lg.add_argument("--device", default=None)
    lg.add_argument("--out", required=True)
    lg.add_argument("--outdir", required=True)
    an = sub.add_parser("analyze")
    an.add_argument("dirs", nargs="+")
    an.add_argument("--times", default="48,96,144,200,248,296,352,400")
    an.add_argument("--t-min", type=int, default=48)
    an.add_argument("--max-false", type=float, default=0.1)
    an.add_argument("--json", default="")
    lp = sub.add_parser("loop")
    lp.add_argument("--ckpt", required=True)
    lp.add_argument("--condition", default="fixed", choices=["fixed", "stop", "here", "home", "lift", "agent"],
                    help="fixed: one call for the whole horizon (baseline); here/home/lift: hand back on the "
                         "signal, then re-command from where the hand is / after driving home / after backing off; "
                         "agent: Flash-Next via ycrc-llm (OPENAI_BASE_URL, OPENAI_API_KEY) picks the move")
    lp.add_argument("--signal", default="stall40")
    lp.add_argument("--rules", default="", help="analyze --json output: per-task thresholds")
    lp.add_argument("--t-min", type=int, default=48)
    lp.add_argument("--max-handbacks", type=int, default=2)
    lp.add_argument("--recover-budget", type=int, default=100)
    lp.add_argument("--members", nargs="*", default=[])
    lp.add_argument("--samples", type=int, default=0)
    lp.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    lp.add_argument("--episodes", type=int, default=50)
    lp.add_argument("--seed0", type=int, default=1050)
    lp.add_argument("--execute", type=int, default=8)
    lp.add_argument("--horizon", type=int, default=0)
    lp.add_argument("--shard", type=int, default=0)
    lp.add_argument("--nshards", type=int, default=1)
    lp.add_argument("--device", default=None)
    lp.add_argument("--out", required=True)
    sm = sub.add_parser("summary")
    sm.add_argument("csvs", nargs="+")
    args = ap.parse_args()
    {"log": log, "analyze": analyze, "loop": loop, "summary": summary}[args.mode](args)


if __name__ == "__main__":
    main()
