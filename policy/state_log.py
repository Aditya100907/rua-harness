"""D82 (Adi, Dec 8): failure labels from simulator state, not from watching. GRADING ONLY: the policy never sees this.

Per step: distance from the gripper's grip site to the target (the task object's geoms, or the target fixture part:
handle, knob, button, rack), gripper command, gripper-target contact, object height, the largest contact normal
force between the robot and anything that is not the target, and the target fixture's joint positions.

Distance = grip site to the nearest target geom's bounding box (MuJoCo geom_aabb, in the geom frame). It is never
more than the true surface distance (the box contains the geom), so "never reached" (> 5 cm) is conservative. The
same measure runs in RoboCasa (MuJoCo 3.3.1) and LIBERO (2.3.7, which has no mj_geomDistance). For a target that
is a site (no geoms), the site point is used.

Stage label (stage_label): one per failed episode.
  never_reached        min distance > 5 cm
  reached_no_grasp     within 5 cm, the object never rose 3 cm above its start while touched (lift3)
  grasped_lost         lifted, then dropped: later back within 1 cm of its start height with no gripper contact
  grasped_not_placed   lifted and not dropped back (still held, or set down somewhere else) at the end
  reached_fixture_not_moved / reached_fixture_moved_partly   fixture tasks: largest joint change < / >= MOVE_EPS
Secondary tags (tags): wrong_object (nearest scene object to the grip site at the first close is not the target),
collision (robot contact force on a non-target body > FORCE_N), timeout (episode used its full horizon).
"""
from __future__ import annotations

import numpy as np

REACH_M, LIFT_M, DROP_M = 0.05, 0.03, 0.01
MOVE_EPS = 0.02        # fixture joint change (rad or m) counted as "moved"
FORCE_N = 50.0         # contact normal force counted as a collision (stated before any result)


def _rm(m):
    """raw MjModel under a robosuite wrapper"""
    return getattr(m, "_model", m)


def _rd(d):
    """raw MjData under a robosuite wrapper (its wrapper also holds a _model, so look for _data only)"""
    return getattr(d, "_data", d)


def box_dist(m, d, gids, p) -> float:
    if not len(gids):
        return float("inf")
    g = np.asarray(gids)
    R = np.asarray(d.geom_xmat)[g].reshape(-1, 3, 3)
    aabb = np.asarray(m.geom_aabb)[g]
    c = np.asarray(d.geom_xpos)[g] + np.einsum("nij,nj->ni", R, aabb[:, :3])
    loc = np.einsum("nji,nj->ni", R, np.asarray(p)[None] - c)        # R^T (p - c)
    q = np.maximum(np.abs(loc) - aabb[:, 3:], 0.0)
    return float(np.linalg.norm(q, axis=1).min())


class StateLog:
    """Generic core. Subclasses set: m, d (model, data with geom_* arrays), site (grip site id), robot (geom ids),
    target (geom ids), points (fallback site ids), obj_body (body id or None), joints (qpos addresses),
    others {name: body id} for the wrong-object tag."""

    def _init_common(self):
        self.z0 = None if self.obj_body is None else float(self.d.xpos[self.obj_body][2])
        self.q0 = np.array([self.d.qpos[a] for a in self.joints]) if self.joints else np.zeros(0)
        self.rec = {k: [] for k in ("dist", "grip", "touch", "obj_dz", "force", "jmove")}
        self.close_nearest = None
        self._tset, self._rset = set(self.target), set(self.robot)
        nm = getattr(self, "_names", None)
        self._gset = {g for g in self.robot if nm is None or nm[g].startswith("gripper0_")}      # touch: gripper only

    def grip_pos(self):
        return np.asarray(self.d.site_xpos[self.site])

    def step(self, grip_cmd: float) -> None:
        p = self.grip_pos()
        dist = box_dist(self.m, self.d, self.target, p)
        if self.points:
            dist = min(dist, min(float(np.linalg.norm(np.asarray(self.d.site_xpos[s]) - p)) for s in self.points))
        touch, fmax = 0, 0.0
        f6 = np.zeros(6)
        import mujoco
        for j in range(self.d.ncon):
            c = self.d.contact[j]
            g1, g2 = int(c.geom1), int(c.geom2)
            r1, r2 = g1 in self._rset, g2 in self._rset
            if not (r1 or r2):
                continue
            other = g2 if r1 else g1
            if other in self._tset:
                if (g1 if r1 else g2) in self._gset:
                    touch = 1
            elif other not in self._rset:
                mujoco.mj_contactForce(self.m, self.d, j, f6)
                fmax = max(fmax, abs(float(f6[0])))
        closed = grip_cmd > 0
        if closed and self.close_nearest is None and self.others:
            self.close_nearest = min(self.others, key=lambda n: np.linalg.norm(
                np.asarray(self.d.xpos[self.others[n]]) - p))
        r = self.rec
        r["dist"].append(dist); r["grip"].append(float(grip_cmd)); r["touch"].append(touch); r["force"].append(fmax)
        r["obj_dz"].append(np.nan if self.obj_body is None else float(self.d.xpos[self.obj_body][2]) - self.z0)
        r["jmove"].append(float(np.abs(np.array([self.d.qpos[a] for a in self.joints]) - self.q0).max())
                          if self.joints else 0.0)

    def arrays(self) -> dict:
        return {k: np.asarray(v, np.float64) for k, v in self.rec.items()}

    def label(self, horizon: int, steps: int, success: bool, target_name: str = "obj") -> dict:
        a = self.arrays()
        n = len(a["dist"])
        out = {"min_dist_cm": round(100 * float(a["dist"].min()), 1) if n else "",
               "first_close_step": int(np.flatnonzero(a["grip"] > 0)[0]) if n and (a["grip"] > 0).any() else -1,
               "max_lift_cm": "" if self.obj_body is None or not n else round(100 * float(np.nanmax(a["obj_dz"])), 1),
               "max_joint_move": round(float(a["jmove"].max()), 3) if n and self.joints else "",
               "max_force_n": round(float(a["force"].max()), 1) if n else "",
               "close_nearest": self.close_nearest or ""}
        tags = []
        if self.close_nearest is not None and self.obj_body is not None and self.close_nearest != target_name:
            tags.append("wrong_object")
        if n and a["force"].max() > FORCE_N:
            tags.append("collision")
        if steps >= horizon:
            tags.append("timeout")
        if success:
            stage = "success"
        elif not n or a["dist"].min() > REACH_M:
            stage = "never_reached"
        elif self.obj_body is None:
            stage = "reached_fixture_moved_partly" if self.joints and a["jmove"].max() >= MOVE_EPS \
                else "reached_fixture_not_moved"
        else:
            lifted = np.flatnonzero((a["obj_dz"] >= LIFT_M) & (a["touch"] > 0))
            if not len(lifted):
                stage = "reached_no_grasp"
            else:
                after = slice(int(lifted[0]), None)
                dropped = ((a["obj_dz"][after] < DROP_M) & (a["touch"][after] == 0)).any()
                stage = "grasped_lost" if dropped else "grasped_not_placed"
        out.update(stage_label=stage, tags=" ".join(tags))
        return out


class RoboCasaStateLog(StateLog):
    def __init__(self, env, task: str):
        from policy.paths import source_task
        from simlib.truth import body_geom_ids, object_geom_ids, target_part
        task = source_task(task)
        m = env.sim.model                       # robosuite wrapper: name lookups
        self.m, self.d = _rm(env.sim.model), _rd(env.sim.data)       # raw MuJoCo: per-step arrays
        part = target_part(env, task)
        self.site = next(i for i in range(m.nsite) if (m.site_id2name(i) or "").endswith("grip_site")
                         and (m.site_id2name(i) or "").startswith("gripper0"))
        self.robot = [g for g in range(m.ngeom) if (m.body_id2name(int(m.geom_bodyid[g])) or "").startswith(
            ("robot0_", "gripper0_", "mobilebase0_"))]
        self._names = {g: m.body_id2name(int(m.geom_bodyid[g])) or "" for g in self.robot}
        self.points, self.joints, self.obj_body = [], [], None
        obj_ids = getattr(env, "obj_body_id", {})
        if part.object and part.object in obj_ids:
            self.target = object_geom_ids(env, part.object)
            self.obj_body = obj_ids[part.object]
        elif part.element == "geom":
            self.target = [m.geom_name2id(nm) for nm in part.names]
        elif part.element == "body":
            self.target = sorted({g for nm in part.names for g in body_geom_ids(env, nm)})
        elif part.element == "site":
            self.target, self.points = [], [m.site_name2id(nm) for nm in part.names]
        else:
            self.target = []
        if self.obj_body is None and part.fixture:      # fixture joints: the target fixture's own joints
            self.joints = [int(m.jnt_qposadr[j]) for j in range(m.njnt)
                           if (m.joint_id2name(j) or "").startswith(part.fixture + "_")]
        self.others = {k: v for k, v in obj_ids.items()}
        self._init_common()


class LiberoStateLog(StateLog):
    """LIBERO (robosuite 1.4): target = the task's main object bodies (policy.libero.prims target_bodies)."""

    def __init__(self, env):
        from policy.libero import prims as P
        e = env.env
        m = e.sim.model
        self.m, self.d = _rm(e.sim.model), _rd(e.sim.data)
        spec = P.goal_spec(env)
        tgt, main = P.target_bodies(env, spec)
        self.site = m.site_name2id("gripper0_grip_site")
        self.robot = [g for g in range(m.ngeom) if (m.body_id2name(int(m.geom_bodyid[g])) or "").startswith(
            ("robot0_", "gripper0_", "mount0_"))]
        self.target = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in set(tgt)]
        self._names = {g: m.body_id2name(int(m.geom_bodyid[g])) or "" for g in self.robot}
        self.points, self.joints, self.obj_body = [], [], main
        objs = getattr(e, "obj_body_id", {}) or {}
        self.others = dict(objs)
        self._main_name = next((k for k, v in objs.items() if v == main), "")
        self._init_common()

    def label(self, horizon: int, steps: int, success: bool, target_name: str = "") -> dict:
        return super().label(horizon, steps, success, target_name or self._main_name)
