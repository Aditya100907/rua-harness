"""Pre-call search: before handing the task to the policy, try a few candidate starts and keep the one the seed
ensemble agrees on most (STANDING_ORDERS, Nov 29 "the agent brings the world into the policy's training zone",
test 1). No retraining.

Candidates (all from the robot's own view: images, proprioception and the task sentence; no simulator state):
  base    K base poses around the start, in the robot's start frame: the start, 10 cm left, 10 cm right, 10 cm
          back, yaw +8 deg, yaw -8 deg. The base is driven to each one (policy/nav_controller.base_command, own
          odometry), the ensemble scores the observation there, then the base is driven to the chosen pose.
  arm     K gripper poses: where it is at reset, the task's demo home pose (policy/homing.py), and home moved
          5 cm up, 4 cm left, 4 cm right (base frame). The arm is driven to each (homing.drive_home).
  phrase  K phrasings of the task sentence: the sentence plus K-1 drawn (per-episode seed) from the paraphrase
          templates and name swaps (policy/paraphrase.sentence_variants) and the canonicalizer's training
          sentence (policy/hexashell_tool/canon.TRAINING_SENTENCE). Scored on the start observation, no motion.
  combo   phrase, then base (with the chosen phrase), then arm (at the chosen base).
  plain   no search (the ensemble disagreement at the start is still logged, for the AUROC).
Before a motion tour (base, arm, combo) the robot holds still for PRE_OPEN steps with the gripper commanded open,
and the start is scored there: every motion step commands the gripper open, and the reset finger opening (about
4 cm) cannot be returned to, so the start must be scored in the same gripper state as the other candidates
(a smoke run scored the untouched start 0.10 and the same base pose after a tour 0.33). These steps count too.
Pick: `min` takes the lowest disagreement; `rand` takes a random candidate from the same tour (per-episode
seed), after the same physical tour, so the two differ only in the choice. Every step spent touring and moving
counts against the task's horizon (the policy gets horizon minus search steps).

Disagreement: policy.ladder.ens_disagreement (mean pairwise RMS of the three seeds' 16-step chunks in the acting
checkpoint's normalized action units, constant dimensions dropped). The acting policy is seed 0.

    python -m policy.presearch --ckpt CK0 --ens CK1 CK2 --mode base --pick min --tasks OpenDrawer \
        --episodes 50 --seed0 1000 --out x.csv           # RUA_SCENES=all_new for unseen kitchens
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np

from policy import homing, paths, sim

BASE_OFFSETS = [(0.0, 0.0, 0.0), (0.0, 0.10, 0.0), (0.0, -0.10, 0.0), (-0.10, 0.0, 0.0),
                (0.0, 0.0, np.radians(8)), (0.0, 0.0, -np.radians(8))]        # (forward m, left m, yaw rad)
ARM_OFFSETS = [None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.05), (0.0, 0.04, 0.0), (0.0, -0.04, 0.0)]   # None = as at reset
K_PHRASE = 5
LEG_MAX, ARM_MAX, SETTLE = 80, 60, 3
PRE_OPEN = 15     # steps with the gripper commanded open before a motion tour (see below)
# the sentence's object / target in the training vocabulary, for name swaps (words only, never sim state)
TASK_NAMES = {"OpenDrawer": ("drawer", None), "TurnOnMicrowave": ("microwave start button", None),
              "PickPlaceCounterToCabinet": (None, "cabinet")}


def yaw_of(q) -> float:
    x, y, z, w = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class Searcher:
    """Acting runner + member runners. Steps the env itself and counts every step."""

    def __init__(self, env, runner, members, task: str):
        self.env, self.runner, self.members, self.task = env, runner, list(members), task
        self.steps, self.success = 0, False
        self._sent = None

    # ---------------------------------------------------------------- ensemble
    def set_sentence(self, s: str):
        if s != self._sent:
            for r in [self.runner] + self.members:
                r.set_task(self.task, s)
            self._sent = s

    def disagreement(self, obs: dict, sentence: str) -> float:
        from policy.ladder import ens_disagreement
        self.set_sentence(sentence)
        qa = self.runner.quant[1]
        ch = np.stack([qa.normalize(np.asarray(r.act(obs))) for r in [self.runner] + self.members])
        return round(ens_disagreement(ch[:, :, qa.valid]), 4)

    # ---------------------------------------------------------------- motion (each step counted)
    def step(self, a12) -> dict:
        obs, _, _, _ = self.env.step(sim.lerobot_to_env_action(np.asarray(a12)))
        self.steps += 1
        if self.env._check_success():          # grading only: a search move that solves the task ends it
            self.success = True
        self.obs = obs
        return obs

    def settle(self, obs, grip=-1.0) -> dict:
        for _ in range(SETTLE):
            a = np.zeros(12)
            a[4], a[11] = homing.ARM_MODE, grip
            obs = self.step(a)
        return obs

    def drive_base(self, obs, goal) -> dict:
        from policy.nav_controller import base_command
        from policy.variants import goal_features
        for _ in range(LEG_MAX):
            st = sim.state16(obs)
            f = goal_features(st[0:2], yaw_of(st[3:7]), goal[:2], float(goal[2]))
            if f[4] < 0.01 and abs(np.arctan2(f[2], f[3])) < 0.02:
                break
            obs = self.step(base_command(st, goal, gripper=-1.0, vmin=0.4, tol=0.01))
        return self.settle(obs)

    def drive_arm(self, obs, pose) -> dict:
        self.obs = obs
        homing.drive_home(lambda a: self.step(a) is not None, lambda: sim.state16(self.obs), pose, grip="open",
                          max_steps=ARM_MAX, settle=SETTLE)
        return self.obs


def base_goals(st0) -> list[np.ndarray]:
    y0 = yaw_of(st0[3:7])
    c, s = np.cos(y0), np.sin(y0)
    return [np.array([st0[0] + c * dx - s * dy, st0[1] + s * dx + c * dy, y0 + dyaw]) for dx, dy, dyaw in BASE_OFFSETS]


def arm_poses(task: str, st0) -> list[dict]:
    home = homing.home_pose(task)
    out = []
    for off in ARM_OFFSETS:
        if off is None:
            out.append({"pos": np.asarray(st0[7:10]).tolist(), "quat": np.asarray(st0[10:14]).tolist(), "task": "reset"})
        else:
            out.append({"pos": (np.asarray(home["pos"]) + np.asarray(off)).tolist(), "quat": home["quat"],
                        "task": home["task"]})
    return out


def phrasings(task: str, lang: str, rng: np.random.Generator, k: int = K_PHRASE) -> list[str]:
    from policy.paraphrase import sentence_variants
    from policy.hexashell_tool.canon import TRAINING_SENTENCE
    on, tn = TASK_NAMES.get(task, (None, None))
    lb = {"lang": lang, "command": {"object": {"name": on} if on else {}, "target": {"name": tn} if tn else {}}}
    pool = [v for v in dict.fromkeys(sentence_variants(lb) + [TRAINING_SENTENCE.get(task, "")]) if v and v != lang]
    pick = [pool[i] for i in sorted(rng.permutation(len(pool))[:k - 1])] if pool else []
    return [lang] + pick


def choose(scores: list[float], pick: str, rng: np.random.Generator) -> int:
    if pick == "min":
        return int(np.nanargmin(scores))
    return int(rng.integers(len(scores)))


def search(S: Searcher, obs, task: str, lang: str, mode: str, pick: str, seed: int) -> tuple[dict, str, dict]:
    """Returns (obs at hand-off, sentence, log)."""
    rng = np.random.default_rng(seed + 4242)          # random pick: same draws for every mode's stages
    log = {"dis0": S.disagreement(obs, lang)}
    sentence = lang
    stages = ["phrase", "base", "arm"] if mode == "combo" else [mode] if mode != "plain" else []
    for stage in stages:
        if stage in ("base", "arm") and "dis_open" not in log:
            for _ in range(PRE_OPEN):
                a = np.zeros(12)
                a[4], a[11] = homing.ARM_MODE, -1.0
                obs = S.step(a)
            log["dis_open"] = S.disagreement(obs, sentence)
        if stage == "phrase":
            cands = phrasings(task, lang, np.random.default_rng(seed + 17))
            sc = [S.disagreement(obs, c) for c in cands]
            k = choose(sc, pick, rng)
            sentence = cands[k]
        elif stage == "base":
            goals = base_goals(sim.state16(obs))
            sc = []
            for g_i, g in enumerate(goals):
                if g_i > 0:
                    obs = S.drive_base(obs, g)
                sc.append(S.disagreement(obs, sentence))
            k = choose(sc, pick, rng)
            if k != len(goals) - 1:
                obs = S.drive_base(obs, goals[k])
        else:
            poses = arm_poses(task, sim.state16(obs))
            sc = []
            for p_i, p in enumerate(poses):
                if p_i > 0:
                    obs = S.drive_arm(obs, p)
                sc.append(S.disagreement(obs, sentence))
            k = choose(sc, pick, rng)
            if k != len(poses) - 1:
                obs = S.drive_arm(obs, poses[k])
        log[f"{stage}_scores"] = json.dumps(sc)
        log[f"{stage}_k"] = k
        log[f"{stage}_min_k"] = int(np.nanargmin(sc))
    log["dis_handoff"] = S.disagreement(obs, sentence) if stages else log["dis0"]
    log["search_steps"] = S.steps
    S.set_sentence(sentence)
    return obs, sentence, log


COLS = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
        "code_commit", "checkpoint_step", "format", "run_id", "steps", "instruction", "mode", "pick", "scenes",
        "layout_id", "style_id", "lang", "dis0", "dis_open", "dis_handoff", "search_steps", "policy_steps", "horizon",
        "search_success", "phrase_scores", "phrase_k", "phrase_min_k", "base_scores", "base_k", "base_min_k",
        "arm_scores", "arm_k", "arm_min_k", "members"]


def main() -> None:
    from policy.eval import PolicyRunner, run_episode
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ens", nargs="+", required=True, help="member checkpoints (other training seeds)")
    ap.add_argument("--mode", required=True, choices=["plain", "base", "arm", "phrase", "combo"])
    ap.add_argument("--pick", default="min", choices=["min", "rand"])
    ap.add_argument("--tasks", nargs="+", default=paths.SMOKE_TASKS)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    runner = PolicyRunner(a.ckpt, device=a.device)
    members = [PolicyRunner(c, device=a.device) for c in a.ens]
    ck = Path(a.ckpt)
    step = int(ck.stem.split("_")[-1]) if ck.stem.startswith("ckpt_") else ""
    commit = paths.code_commit()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
    if new:
        w.writeheader()
    for task in a.tasks:
        H = paths.horizon(task)
        env = sim.make_env(paths.task_dir(task), cams=sorted(set(runner.cams) | {"left", "right"}), size=256)
        for i in range(a.shard, a.episodes, a.nshards):
            seed = a.seed0 + i
            t0 = time.time()
            torch.manual_seed(seed)
            env.rng = np.random.default_rng(seed)
            obs0 = env.reset()
            lang = env.get_ep_meta().get("lang", "")
            runner.set_task(task, lang, env=env)
            S = Searcher(env, runner, members, task)
            S._sent = lang
            for m in members:
                m.set_task(task, lang)
            obs, sentence, log = search(S, obs0, task, lang, a.mode, a.pick, seed)
            if S.success:
                r = {"success": 1, "steps": 0}
            else:
                r = run_episode(env, task, seed, lambda o, t: runner.act(o), max(0, H - S.steps), reset_obs=obs)
            row = dict(task=task, episode=i, seed=seed, success=r["success"], seconds=round(time.time() - t0, 1),
                       llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0, code_commit=commit,
                       checkpoint_step=step, format=runner.format, run_id=ck.parent.name,
                       steps=S.steps + r["steps"], instruction=sentence, mode=a.mode, pick=a.pick,
                       scenes=os.environ.get("RUA_SCENES") or os.environ.get("RUA_SPLIT") or "target",
                       layout_id=int(getattr(env, "layout_id", -1)), style_id=int(getattr(env, "style_id", -1)),
                       lang=lang, policy_steps=r["steps"], horizon=H, search_success=int(S.success),
                       members=" ".join(Path(c).parent.name for c in a.ens), **log)
            w.writerow(row)
            f.flush()
            print(json.dumps({k: row.get(k) for k in ("task", "episode", "success", "search_steps", "dis0",
                                                       "dis_handoff", "instruction")}), flush=True)
        env.close()
    f.close()


if __name__ == "__main__":
    main()
