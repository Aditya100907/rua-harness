"""Part Q: run composite tasks by chaining atomic commands from ground truth.

The target composite datasets ship per-frame subtask labels (`annotation.human.subtask`
-> instruction, `annotation.human.subtask_name`, `subtask_idx`). For a demo we take its
subtask sequence, reset to the demo's scene, and hand each subtask's instruction to the
policy in turn with `run_skill` (time budget: 1.5 x the demo's segment length). The
composite task succeeds if `env._check_success()` turns true at any step.

Where chains break: after each segment we evaluate RoboCasa's own subtask labeler
(`robocasa.utils.subtask_labeling`, privileged state, grading only) on the current state
and record which stage the scene has reached.

Normalization: the policy was trained on atomic tasks with per-task statistics, so each
subtask borrows the statistics of the atomic task its name maps to (`ATOMIC_FOR`). If the checkpoint has
per-subtask composite statistics (trained with --composite-seg-stats), or `--seg-stats` / RUA_SEG_STATS
supplies them, each subtask uses those keyed by its demo subtask name (the same key training used).

    python -m policy.composite --ckpt CKPT --tasks PrepareCoffee --episodes 10
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np

from policy import paths, sim

# subtask name keywords -> the atomic task whose normalization statistics to borrow
ATOMIC_FOR = [
    (r"drawer.*open|open.*drawer", "OpenDrawer"), (r"open.*(cab|door)|(cab|door).*open", "OpenCabinet"),
    (r"close.*fridge|fridge.*close", "CloseFridge"), (r"close.*(toaster|oven)", "CloseToasterOvenDoor"),
    (r"microwave|press|button", "TurnOnMicrowave"), (r"stove|burner|knob", "TurnOffStove"),
    (r"faucet|water|sink.*(on|off)", "TurnOnSinkFaucet"), (r"kettle", "TurnOnElectricKettle"),
    (r"mug|coffee", "CoffeeSetupMug"), (r"rack|dishwasher", "SlideDishwasherRack"),
    (r"blender|lid", "CloseBlenderLid"), (r"mixer", "OpenStandMixerHead"), (r"navigate|go to", "NavigateKitchen"),
    (r"toaster", "PickPlaceToasterToCounter"), (r"sink", "PickPlaceSinkToCounter"), (r"stove|pan|pot", "PickPlaceCounterToStove"),
    (r"drawer", "PickPlaceDrawerToCounter"), (r".*", "PickPlaceCounterToCabinet"),
]


# composite subtask names that are not one of the 18 atomic tasks but have a close one (checked before ATOMIC_FOR).
# Added Nov 29 03:55; before that the regexes alone sent e.g. PickPlaceCounterToStove to TurnOffStove ("stove")
# and "sink ... sponge" to TurnOnSinkFaucet ("sink.*on"). PrepareCoffee's mapping is unchanged.
NAME_MAP = {"TurnOnStove": "TurnOffStove", "PickPlaceCounterToSink": "PickPlaceSinkToCounter",
            "PickPlaceCabinetToStove": "PickPlaceCounterToStove", "PickPlaceCounterToCounter": "PickPlaceCounterToCabinet",
            "PickPlaceFridgeToCounter": "PickPlaceCounterToCabinet", "PickPlaceCounterToFridge": "PickPlaceCounterToCabinet",
            "PickPlaceCounterToMicrowave": "PickPlaceCounterToCabinet", "PickPlaceCounterToDishwasher": "PickPlaceCounterToCabinet",
            "CloseMicrowave": "CloseToasterOvenDoor", "CloseDishwasher": "CloseToasterOvenDoor"}


def atomic_for(name: str, lang: str) -> str:
    from robocasa.utils.dataset_registry import TARGET_TASKS
    if name in TARGET_TASKS["atomic_seen"]:
        return name
    if name in NAME_MAP:
        return NAME_MAP[name]
    s = f"{name} {lang}".lower()
    for pat, task in ATOMIC_FOR:
        if re.search(pat, s):
            return task
    return "PickPlaceCounterToCabinet"


def composite_dir(task: str) -> Path:
    base = paths.data_base()
    hits = sorted((base / "v1.0" / "target" / "composite" / task).glob("*/lerobot"))
    if not hits:
        raise FileNotFoundError(f"no target composite demos for {task} under {base}")
    return hits[-1]


def subtask_segments(ds: Path, ep: int) -> list[dict]:
    import pandas as pd
    with open(ds / "meta" / "tasks.jsonl") as f:
        strings = {d["task_index"]: d["task"] for d in map(json.loads, filter(str.strip, f))}
    df = pd.read_parquet(next(ds.glob(f"data/*/episode_{ep:06d}.parquet")))
    if "annotation.human.subtask" not in df.columns:
        raise KeyError(f"{ds}: no per-frame subtask labels (annotation.human.subtask)")
    from policy.data import label_runs     # shared with the composite training segments
    lang = df["annotation.human.subtask"].to_numpy()
    name = df["annotation.human.subtask_name"].to_numpy() if "annotation.human.subtask_name" in df else lang
    return label_runs(lang, name, strings)


def labeler_stage(labeler, env, t: int, hist: list) -> str:
    try:
        hist.append(labeler.per_step(env, t))
        res = labeler.resolve(hist)
        idx = getattr(res, "subtask_idx", None)
        return str(int(np.asarray(idx)[-1])) if idx is not None and len(np.asarray(idx)) else ""
    except Exception as e:  # labelers expect a full replay; report rather than fail
        return f"labeler_error:{type(e).__name__}"


def coffee_progress(labeler, hist: list) -> str:
    """PrepareCoffee progress from the labeler's own per-step signals (grading only). The labeler's resolve()
    marks event times in successful demos and fills the rest with the last segment, so it cannot score a
    failed rollout; these checks use its thresholds instead: lifted = mug moved > DEPART_TOL from its start,
    placed = mug xy within RECEPT_TOL of the dispenser, pressed = gripper touched the start button or came
    within PRESS_NEAR of it."""
    if not hist:
        return ""
    obj = np.asarray([h["obj"] for h in hist])
    lifted = bool((np.linalg.norm(obj - obj[0], axis=1) > labeler.DEPART_TOL).any())
    placed = bool(np.linalg.norm(obj[-1][:2] - labeler.receptacle_xy) < labeler.RECEPT_TOL)
    pressed = any(h["contact"] or h["button_dist"] < labeler.PRESS_NEAR for h in hist)
    return f"lifted={int(lifted)} placed={int(placed)} pressed={int(pressed)}"


def _moved(arr, tol) -> int:
    a = np.asarray(arr)
    return int(bool((np.linalg.norm(a - a[0], axis=1) > tol).any()))


def stack_bowls_progress(labeler, hist: list, env) -> str:
    """StackBowlsCabinet: each bowl moved > DEPART_TOL from its start (labeler signal), each bowl inside the
    cabinet now, and the bowls nested now (the env's own predicates, grading only). bowl1 is the smaller bowl."""
    from robocasa.utils import object_utils as OU
    out = {}
    for k in ("bowl1", "bowl2"):
        out[f"{labeler.SIZE[k]}_lifted"] = _moved([h["bowls"][k] for h in hist], labeler.DEPART_TOL)
    for k in ("bowl1", "bowl2"):
        out[f"{labeler.SIZE[k]}_in_cab"] = int(bool(OU.obj_inside_of(env, k, env.cabinet)))
    out["stacked"] = int(bool(OU.check_obj_in_receptacle(env, "bowl2", "bowl1")
                              or OU.check_obj_in_receptacle(env, "bowl1", "bowl2")))
    return " ".join(f"{k}={v}" for k, v in out.items())


def kettle_progress(labeler, hist: list, env) -> str:
    """KettleBoiling: lifted = kettle moved > DEPART_TOL; on_burner = kettle touches the stove and its xy is within
    0.15 m of a burner site now (the env's success test); burner_on = some knob past KNOB_ON at any step."""
    from robocasa.utils import object_utils as OU
    from robocasa.utils.subtask_labeling.brewing.kettle_boiling import KNOB_ON
    xy = np.asarray(env.sim.data.body_xpos[env.obj_body_id["obj"]])[:2]
    near = any(np.linalg.norm(np.asarray(v) - xy) < 0.15 for v in labeler.burner_xy.values())
    on_burner = int(bool(OU.check_obj_fixture_contact(env, "obj", env.stove)) and near)
    on = int(any(h["knob"] >= KNOB_ON for h in hist))
    return f"lifted={_moved([h['obj'] for h in hist], labeler.DEPART_TOL)} on_burner={on_burner} burner_on={on}"


def lettuce_progress(labeler, hist: list, env) -> str:
    """WashLettuce: water_on at any step (sink handle state), lifted = lettuce moved > DEPART_TOL, under_water at
    any step, washed = the env's own counter of steps under water reached 25 (its success test)."""
    water = int(any(h["water_on"] for h in hist))
    under = int(any(h["under_water"] for h in hist))
    washed = int(getattr(env, "washed_time", 0) >= 25)
    return f"water_on={water} lifted={_moved([h['lettuce'] for h in hist], labeler.DEPART_TOL)} under_water={under} washed={washed}"


def straw_progress(labeler, hist: list, env) -> str:
    """DeliverStraw: drawer_open = drawer joint below -0.15 at some step (the demos open it to about -0.45; the
    labeler counts < -0.05 as moving); lifted = straw moved > MOVE_TH; in_cup = the env's straw-in-cup test now."""
    from robocasa.utils import object_utils as OU
    opened = int(min(h["drawer"] for h in hist) < -0.15)
    in_cup = int(bool(OU.check_obj_in_receptacle(env, "straw", "glass_cup", th=0.5)))
    return f"drawer_open={opened} lifted={_moved([h['pos'] for h in hist], labeler.MOVE_TH)} in_cup={in_cup}"


def progress(labeler, hist: list, env) -> str:
    """Progress-check string for a composite rollout (grading only), or '' for tasks without one."""
    if labeler is None or not hist:
        return ""
    name = type(labeler).__name__
    if name == "PrepareCoffeeLabeler":
        return coffee_progress(labeler, hist)
    fn = {"StackBowlsCabinetLabeler": stack_bowls_progress, "KettleBoilingLabeler": kettle_progress,
          "WashLettuceLabeler": lettuce_progress, "DeliverStrawLabeler": straw_progress}.get(name)
    return fn(labeler, hist, env) if fn else ""


def stages_done(stage: str) -> tuple[int, int]:
    """'a=1 b=0 c=1' -> (2, 3)."""
    vals = [kv.split("=")[1] for kv in stage.split() if "=" in kv]
    return sum(v == "1" for v in vals), len(vals)


def get_labeler_for(env):
    try:
        from robocasa.utils.subtask_labeling import get_labeler
        lab = get_labeler(type(env).__name__)
        if lab is not None:
            lab.setup(env, env.get_ep_meta())
        return lab
    except Exception:
        return None


def reset_composite(env, ds: Path, ep: int) -> dict:
    obs = sim.reset_to_episode(env, ds, ep)
    if hasattr(env, "washed_time"):      # WashLettuce counts steps under water; start from 0 at the demo's state
        env.washed_time = 0
    return obs


def composite_horizon(task: str) -> int:
    from robocasa.utils.dataset_registry import COMPOSITE_TASK_DATASETS
    return int(COMPOSITE_TASK_DATASETS[task]["horizon"])


def run_chain(env, ds: Path, ep: int, ckpt: str, slack: float = 1.5, budget: str = "demo", trace=None) -> dict:
    """`trace` (optional, diagnosis only): called as trace(env, global_step, k) after every simulator step, after
    the labeler hook; it must not change the simulation (scripts/composite_failure_trace.py)."""
    from policy.run_skill import run_skill
    obs = reset_composite(env, ds, ep)
    segs = subtask_segments(ds, ep)
    labeler = get_labeler_for(env)
    steps, hist, rows, success = 0, [], [], False
    # the demos end with a "task complete" label segment: not a command (before Nov 28 16:50 it was run as one)
    segs = [g for g in segs if not re.search(r"task complete", g["lang"], re.I)]
    # budget "demo": each segment gets slack x its demo length; "horizon": the composite horizon split in
    # proportion to the demo's segment lengths (the same total robot time as the agent gets)
    total = sum(g["len"] for g in segs)
    hz = composite_horizon(type(env).__name__) if budget == "horizon" else None
    for k, sgm in enumerate(segs):
        at = atomic_for(sgm["name"], sgm["lang"])
        base = steps
        # the labeler needs every step (before Nov 28 16:50 it saw one step per segment, so stages were not valid)
        hook = (lambda e, t, b=base: hist.append(labeler.per_step(e, b + t))) if labeler else None
        if trace is not None:
            def hook(e, t, b=base, k=k, inner=hook):
                if inner is not None:
                    inner(e, t)
                trace(e, b + t, k)
        sec = slack * sgm["len"] / 20 if hz is None else hz * sgm["len"] / total / 20
        r = run_skill(env, sgm["lang"], max_seconds=sec, checkpoint=ckpt, task=at, obs=obs, on_step=hook,
                      stats_subtask=sgm["name"])
        obs, steps = r["obs"], steps + r["steps"]
        success = success or r["grading_only"]["success"]
        stage = progress(labeler, hist, env) or (labeler_stage(labeler, env, steps, hist) if labeler else "")
        rows.append({"k": k, "subtask": sgm["lang"], "name": sgm["name"], "atomic_stats": at, "stats": r.get("stats", ""), "steps": r["steps"],
                     "stage_after": stage, "composite_success_so_far": success})
        if success:
            break
    final = rows[-1]["stage_after"] if rows else ""
    return {"success": int(success), "steps": steps, "n_subtasks": len(segs), "segments_run": len(rows),
            "progress": final, "stages_done": stages_done(final)[0], "n_stages": stages_done(final)[1],
            "chain": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--note", default="composite_chain")
    ap.add_argument("--budget", default="demo", choices=["demo", "horizon"],
                    help="robot time per segment: 1.5 x the demo segment, or the composite horizon split by segment")
    ap.add_argument("--seg-stats", default="",
                    help="JSON with per-subtask composite statistics to use when the checkpoint has none "
                         "(scripts/composite_seg_stats.py --write); same as RUA_SEG_STATS. Diagnostic only: on a checkpoint "
                         "not trained with them, a dim that was constant in the atomic task (output -1) unnormalizes "
                         "to the segment minimum, often a full-speed base command")
    args = ap.parse_args()
    from policy.run_skill import _runner, default_device
    runner = _runner(args.ckpt, default_device())       # policy before env (render corruption on the Mac)
    if args.seg_stats:
        print("segment stats added:", runner.add_segment_stats(args.seg_stats), flush=True)
    out = paths.REPO / "results" / f"{dt.date.today()}_policy_only_{args.note}.csv"
    cols = ["task", "episode", "seed", "success", "seconds", "llm_calls", "input_tokens", "output_tokens", "cost_usd",
            "code_commit", "checkpoint_step", "format", "run_id", "steps", "n_subtasks", "segments_run", "progress",
            "stages_done", "n_stages", "budget", "robot_seconds", "chain"]
    new = not out.exists()
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()
    import time
    for task in args.tasks:
        ds = composite_dir(task)
        import json
        cfg_p = Path(args.ckpt).parent / "config.json"     # the run's config holds its cameras (as PolicyRunner reads it)
        ck_cams = json.loads(cfg_p.read_text()).get("cams", ["left", "right"]) if cfg_p.exists() else ["left", "right"]
        env = sim.make_env(ds, cams=list(dict.fromkeys(list(ck_cams) + ["left", "right"])))  # the checkpoint's cameras
        for ep in range(args.start, args.start + args.episodes):
            t0 = time.time()
            r = run_chain(env, ds, ep, args.ckpt, budget=args.budget)
            w.writerow(dict(task=task, episode=ep, seed=-1, success=r["success"], seconds=round(time.time() - t0, 1),
                            llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=0, code_commit=paths.code_commit(),
                            checkpoint_step=Path(args.ckpt).stem.split("_")[-1], format="sentence",
                            run_id=Path(args.ckpt).parent.name, steps=r["steps"], n_subtasks=r["n_subtasks"],
                            segments_run=r["segments_run"], progress=r["progress"], stages_done=r["stages_done"],
                            n_stages=r["n_stages"], budget=args.budget, robot_seconds=r["steps"] / 20,
                            chain=json.dumps(r["chain"])))
            f.flush()
            print(task, ep, r["success"], r["segments_run"], "/", r["n_subtasks"], r["progress"], flush=True)
        env.close()
    f.close()


if __name__ == "__main__":
    main()
