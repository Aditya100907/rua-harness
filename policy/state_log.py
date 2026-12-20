"""D82 (Adi, Dec 8): failure labels from simulator state, not from watching. GRADING ONLY: the policy never sees this.

Per step: distance from the gripper's grip site to the target (the task object's geoms, or the target fixture part:
handle, knob, button, rack), gripper command, gripper-target contact, object height, the largest contact normal
force between the robot and anything that is not the target, and the target fixture's joint positions.

Distance (dist_kind): RoboCasa (MuJoCo 3.3.1) = true distance between the gripper's and the target's collision geoms
(mj_geomDistance, capped at 20 cm). LIBERO (MuJoCo 2.3.7, no mj_geomDistance) = grip site to the nearest target geom's
bounding box: a lower bound, loosest on long, thin or rotated geoms; LIBERO rows carry the caption "box distance (lower
bound)" and, for borderline cases, center_dist_at_min_cm (grip site to the object's body origin). The box distance is
logged in both (min_dist_box_cm). For a target that is a site (no geoms), the site point is used.

Stage label (stage_label): one per failed episode.
  never_reached        min distance > 5 cm
  reached_no_grasp     within 5 cm, the object never rose 3 cm above its start while touched (lift3)
  grasped_lost         lifted, then gripper-target contact lost while the gripper is still commanded closed (slip or
                       drop, at any height)
  grasped_not_placed   lifted, then released (contact lost after the gripper was commanded open) or still held
  stage_height_rule    the first drop rule, for comparison: lost = back within 1 cm of the start height, no contact
  reached_fixture_not_moved / reached_fixture_moved_partly   fixture tasks: largest joint change < / >= MOVE_EPS
Secondary tags (tags): wrong_object (nearest scene object to the grip site at the first close is not the target),
collision (robot contact force on a non-target body > FORCE_N), timeout (episode used its full horizon).
"""
from __future__ import annotations

import numpy as np

REACH_M, LIFT_M, DROP_M = 0.05, 0.03, 0.01
HOVER_WINDOW, HOVER_CMS = 50, 1.0      # D83: last 50 control steps before the first close; under 1.0 cm/s = hovering
LABEL_COLS = ["stage_label", "stage_height_rule", "tags", "dist_kind", "min_dist_cm", "min_dist_box_cm",
              "center_dist_at_min_cm", "first_close_step", "max_lift_cm", "max_joint_move", "max_force_n", "close_nearest",
              "approach_class", "approach_speed_cms", "close_err_target_cm", "close_err_policy_cm",
              "close_err_go_body_cm", "close_err_go_surf_cm"]
MOVE_EPS = 0.02        # fixture joint change (rad or m) counted as "moved"
# D85 (Adi, Dec 8: FINAL label set; thresholds fixed before results, research agent's picks where Adi gave none)
AIM_M, SLIP_CMS, COLL_M, COLL_FIX, TILT_DEG = 0.02, 1.0, 0.03, 0.02, 20.0
CLOSE_WIN = 10         # aim miss: nearest target distance over the first 10 steps of a close (fingers closing)
D85_COLS = ["d85_label", "d85_tags", "d85_event_step", "d85_steps", "aim_dist_cm", "aim_err_target_cm",
            "aim_err_policy_cm", "aim_err_go_cm", "hover_speed_cms", "slip_lift_cm", "collateral_obj",
            "collateral_cm", "collateral_fixture_move", "handover", "aim_site_dist_cm", "aim_two_finger",
            "d85_label_touch_rule", "grasp_budget_no_close", "d85_unlabelled_sub", "d85_label_rule_a",
            "d85_label_rule_c", "aim_pad_local_cm", "aim_opening_cm", "d85_label_b1"]
LABEL_COLS = LABEL_COLS + D85_COLS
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
        self.rec = {k: [] for k in ("dist", "dist_box", "dist_center", "grip", "touch", "obj_dz", "force", "jmove",
                                    "gpos", "tpos", "two", "coll", "cfix", "tilt", "sdist", "inpad",
                                    "padout", "opening", "padax", "opos")}
        self.closes = []            # D85: every close onset: step, G, T, O, O_surf, nearest other object (name, cm)
        self.T = None               # D83: the target point given to the policy (world), set by the caller; None = none
        self.close_info = None      # D83: G, T, O (body / interaction point and nearest surface point) at the first close
        if not hasattr(self, "rate"):
            self.rate = 20.0
        self.close_nearest = None
        self._tset, self._rset = set(self.target), set(self.robot)
        nm = getattr(self, "_names", None)
        self._gset = {g for g in self.robot if nm is None or nm[g].startswith("gripper0_")}      # touch: gripper only
        # true geom distance (MuJoCo >= 3: mj_geomDistance): gripper collision geoms x target collision geoms
        import mujoco
        self.exact = hasattr(mujoco, "mj_geomDistance")
        coll = lambda g: int(self.m.geom_contype[g]) or int(self.m.geom_conaffinity[g])     # noqa: E731
        self._gcoll = [g for g in sorted(self._gset) if coll(g)] or sorted(self._gset)
        self._tcoll = [g for g in self.target if coll(g)] or list(self.target)
        # D85: finger sides (two-finger contact), other objects (collateral), other fixtures' joints (collateral-fixture),
        # the object's start orientation (tilt)
        import mujoco as mj
        bn = lambda b: mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_BODY, int(b)) or ""    # noqa: E731
        side = {g: bn(self.m.geom_bodyid[g]) for g in self._gset}
        self._lf = {g for g, n in side.items() if "leftfinger" in n or "joint1_tip" in n or "left_inner" in n}
        self._rf = {g for g, n in side.items() if "rightfinger" in n or "joint2_tip" in n or "right_inner" in n}
        self._oth = {k: v for k, v in (self.others or {}).items() if v != self.obj_body}
        self._oth0 = {k: np.asarray(self.d.xpos[v], float).copy() for k, v in self._oth.items()}
        robot_pre = ("robot0_", "gripper0_", "mobilebase0_", "mount0_")
        own = set(self.joints)
        self.cjoints = [int(self.m.jnt_qposadr[j]) for j in range(self.m.njnt)
                        if int(self.m.jnt_type[j]) in (2, 3) and int(self.m.jnt_qposadr[j]) not in own
                        and not bn(self.m.jnt_bodyid[j]).startswith(robot_pre)
                        # timer knobs turn by themselves (oven_*_knob_time_joint crossed 0.02 at step 280 with zero
                        # action, robot 5 m away; step-280 check, Dec 8): not collateral
                        and "_time_joint" not in (mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_JOINT, j) or "")]
        gn = lambda g: mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_GEOM, int(g)) or ""      # noqa: E731
        pads = [g for g in self._gset if "pad" in gn(g)]
        self._padL = [g for g in pads if g in self._lf or "finger1" in gn(g)]
        self._padR = [g for g in pads if g in self._rf or "finger2" in gn(g)]
        if not (self._padL and self._padR):           # no pad geoms: the finger geoms stand in
            self._padL, self._padR = sorted(self._lf), sorted(self._rf)
        self.cq0 = np.array([self.d.qpos[a] for a in self.cjoints]) if self.cjoints else np.zeros(0)
        # RUA_CFIX_JOINTS=1 (4a, Dec 8, step-280 check): also log each fixture joint's change, with joint names
        import os
        self.cjoint_names = [mj.mj_id2name(self.m, mj.mjtObj.mjOBJ_JOINT, j) or str(j) for j in range(self.m.njnt)
                             if int(self.m.jnt_qposadr[j]) in set(self.cjoints)] if os.environ.get("RUA_CFIX_JOINTS") \
            else None
        self._cbodies = [int(self.m.jnt_bodyid[j]) for j in range(self.m.njnt)
                         if int(self.m.jnt_qposadr[j]) in set(self.cjoints)]
        self.R0 = None if self.obj_body is None else np.asarray(self.d.xmat[self.obj_body], float).reshape(3, 3).copy()

    def true_dist(self, want_point: bool = False):
        """min distance between gripper and target collision geoms (capped at 0.2 m); with want_point also the target-
        side nearest point (searched up to 2 m)."""
        import mujoco
        cap = 2.0 if want_point else 0.2
        best, ft, pt = cap, np.zeros(6), None
        for g1 in self._gcoll:
            for g2 in self._tcoll:
                v = float(mujoco.mj_geomDistance(self.m, self.d, g1, g2, best, ft))
                if v < best:
                    # fromto can come back in either order (MuJoCo orders the pair by geom type): keep the end that
                    # lies on the target geom
                    a_, b_ = ft[0:3].copy(), ft[3:6].copy()
                    best = v
                    pt = b_ if box_dist(self.m, self.d, [g2], b_) <= box_dist(self.m, self.d, [g2], a_) else a_
        best = max(best, 0.0)
        return (best, pt if pt is not None else self.obj_point()) if want_point else best

    def obj_point(self) -> np.ndarray:
        """O: the object's body position; fixture: the mean of the interaction geoms (or sites)."""
        if self.obj_body is not None:
            return np.asarray(self.d.xpos[self.obj_body], float).copy()
        if len(self.target):
            return np.asarray(self.d.geom_xpos[np.asarray(self.target)], float).mean(0)
        if self.points:
            return np.mean([np.asarray(self.d.site_xpos[s]) for s in self.points], 0)
        return np.full(3, np.nan)

    def surface_point(self, p) -> np.ndarray:
        """Nearest point of the target to the grip site: geom distance (MuJoCo 3) or the nearest box point."""
        if self.exact and self._tcoll:
            return self.true_dist(want_point=True)[1]
        if not len(self.target):
            return self.obj_point()
        g = np.asarray(self.target)
        R = np.asarray(self.d.geom_xmat)[g].reshape(-1, 3, 3)
        aabb = np.asarray(self.m.geom_aabb)[g]
        c = np.asarray(self.d.geom_xpos)[g] + np.einsum("nij,nj->ni", R, aabb[:, :3])
        loc = np.einsum("nji,nj->ni", R, np.asarray(p)[None] - c)
        q = np.clip(loc, -aabb[:, 3:], aabb[:, 3:])
        w = c + np.einsum("nij,nj->ni", R, q)
        return w[int(np.argmin(np.linalg.norm(w - p, axis=1)))]

    def site_dist(self, p) -> float:
        """Grip site to the target's nearest point (D85 aim test): mesh geoms = nearest mesh vertex (an upper bound,
        tight on dense meshes), other geoms = oriented box (exact for boxes, a lower bound for round ones)."""
        best = float("inf")
        p = np.asarray(p, float)
        for g in self.target:
            if int(self.m.geom_type[g]) == 7 and int(self.m.geom_dataid[g]) >= 0:
                mid = int(self.m.geom_dataid[g])
                a0, n = int(self.m.mesh_vertadr[mid]), int(self.m.mesh_vertnum[mid])
                v = np.asarray(self.m.mesh_vert[a0:a0 + n], float)
                R = np.asarray(self.d.geom_xmat[g], float).reshape(3, 3)
                w = np.asarray(self.d.geom_xpos[g], float) + v @ R.T
                best = min(best, float(np.linalg.norm(w - p, axis=1).min()))
            else:
                best = min(best, box_dist(self.m, self.d, [g], p))
        for sid in self.points:
            best = min(best, float(np.linalg.norm(np.asarray(self.d.site_xpos[sid]) - p)))
        return best

    def target_points(self, c=None) -> np.ndarray:
        """World points standing for the target: mesh vertices, and for other geoms the 8 box corners plus the box
        point nearest c."""
        out = []
        for g in self.target:
            R = np.asarray(self.d.geom_xmat[g], float).reshape(3, 3)
            x = np.asarray(self.d.geom_xpos[g], float)
            if int(self.m.geom_type[g]) == 7 and int(self.m.geom_dataid[g]) >= 0:
                mid = int(self.m.geom_dataid[g])
                a0, n = int(self.m.mesh_vertadr[mid]), int(self.m.mesh_vertnum[mid])
                out.append(x + np.asarray(self.m.mesh_vert[a0:a0 + n], float) @ R.T)
            else:
                aabb = np.asarray(self.m.geom_aabb[g], float)
                cen, h = x + R @ aabb[:3], aabb[3:]
                corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
                pts = [cen + corners @ R.T]
                if c is not None:
                    pts.append((cen + R @ np.clip(R.T @ (np.asarray(c) - cen), -h, h))[None])
                out.append(np.vstack(pts))
        for sid in self.points:
            out.append(np.asarray(self.d.site_xpos[sid], float)[None])
        return np.vstack(out) if out else np.zeros((0, 3))

    def pad_region(self):
        """D85 rule (b): the box swept by the closing pads. Centre = midpoint of the pad centres; axis 0 = pad to pad
        (half size = half the opening), axis 1 = approach (grip site z, made normal to axis 0), axis 2 = their cross
        product; half sizes on axes 1-2 = the left pad box's extent along them."""
        if not (self._padL and self._padR):
            return None
        L = np.asarray(self.d.geom_xpos[self._padL], float).mean(0)
        Rr = np.asarray(self.d.geom_xpos[self._padR], float).mean(0)
        u = Rr - L
        op = float(np.linalg.norm(u))
        if op < 1e-6:
            return None
        u /= op
        g = self._padL[0]
        Rp = np.asarray(self.d.geom_xmat[g], float).reshape(3, 3)
        hs = np.asarray(self.m.geom_aabb[g], float)[3:]
        z = np.asarray(self.d.site_xmat[self.site], float).reshape(3, 3)[:, 2]     # grip site z = approach
        a1 = z - (z @ u) * u
        a1 /= np.linalg.norm(a1)
        a2 = np.cross(u, a1)
        sup = lambda ax: float(np.abs(Rp.T @ ax) @ hs)       # noqa: E731  (the pad box's half extent along ax)
        return (L + Rr) / 2, np.stack([u, a1, a2], 1), np.array([op / 2, sup(a1), sup(a2)]), op

    def in_pad(self, margin: float = AIM_M):
        """(target inside the pad region grown by margin, the target point nearest the region centre in the region's
        frame (cm), opening (cm))"""
        reg = self.pad_region()
        if reg is None:
            return 0, None, None
        c, R, h, op = reg
        pts = self.target_points(c)
        if not len(pts):
            return 0, None, round(100 * op, 1)
        loc = (pts - c) @ R
        ins = bool((np.abs(loc) <= h + margin).all(1).any())
        near = loc[int(np.argmin(np.linalg.norm(np.maximum(np.abs(loc) - h, 0), axis=1)))]
        out_ = np.maximum(np.abs(loc) - h, 0)
        j_ = int(np.argmin(np.linalg.norm(out_, axis=1)))
        self._last_out = float(np.linalg.norm(out_[j_]))             # m outside the region
        self._last_ax = out_[j_].copy()                              # per axis (pad-pad, pad axis 1, pad axis 2)
        return int(ins), np.round(100 * near, 1), round(100 * op, 1)

    def grip_pos(self):
        return np.asarray(self.d.site_xpos[self.site])

    def step(self, grip_cmd: float) -> None:
        p = self.grip_pos()
        dbox = box_dist(self.m, self.d, self.target, p)
        dist = self.true_dist() if (self.exact and self._tcoll) else dbox      # MuJoCo 2.3.7 (LIBERO): box only
        if self.points:
            dp = min(float(np.linalg.norm(np.asarray(self.d.site_xpos[s]) - p)) for s in self.points)
            dist, dbox = min(dist, dp), min(dbox, dp)
        dcen = float("nan") if self.obj_body is None else float(np.linalg.norm(np.asarray(self.d.xpos[self.obj_body]) - p))
        touch, fmax, tl, tr = 0, 0.0, 0, 0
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
                rg = g1 if r1 else g2
                if rg in self._gset:
                    touch = 1
                tl, tr = tl or rg in self._lf, tr or rg in self._rf
            elif other not in self._rset:
                mujoco.mj_contactForce(self.m, self.d, j, f6)
                fmax = max(fmax, abs(float(f6[0])))
        closed = grip_cmd > 0
        if closed and self.close_info is None:
            self.close_info = {"step": len(self.rec["dist"]), "G": p.copy(), "O": self.obj_point(),
                               "O_surf": self.surface_point(p),
                               "T": None if self.T is None else np.asarray(self.T, float).copy()}
        prev_open = not self.rec["grip"] or self.rec["grip"][-1] <= 0
        if closed and prev_open:
            near = min(((k, float(np.linalg.norm(np.asarray(self.d.xpos[v]) - p))) for k, v in self._oth.items()),
                       key=lambda x: x[1], default=("", np.inf))
            self.closes.append({"step": len(self.rec["dist"]), "G": p.copy(), "O": self.obj_point(),
                                "O_surf": self.surface_point(p), "near": near,
                                "T": None if self.T is None else np.asarray(self.T, float).copy()})
        if self.closes and len(self.rec["dist"]) - self.closes[-1]["step"] < CLOSE_WIN:
            c_ = self.closes[-1]
            c_.setdefault("sd", []).append(self.site_dist(p))
            ip, loc, op = self.in_pad()
            c_.setdefault("ip", []).append(ip)
            c_.setdefault("loc", []).append(loc)
            c_.setdefault("op", []).append(op)
            if getattr(self, "frame_fn", None) is not None:
                self.frame_fn(c_["step"], len(self.rec["dist"]) - c_["step"], loc, op)
        if closed and self.close_nearest is None and self.others:
            self.close_nearest = min(self.others, key=lambda n: np.linalg.norm(
                np.asarray(self.d.xpos[self.others[n]]) - p))
        r = self.rec
        r["dist"].append(dist); r["dist_box"].append(dbox); r["dist_center"].append(dcen); r["grip"].append(float(grip_cmd)); r["touch"].append(touch); r["force"].append(fmax)
        r["obj_dz"].append(np.nan if self.obj_body is None else float(self.d.xpos[self.obj_body][2]) - self.z0)
        r["gpos"].append(p.copy())
        r["sdist"].append(self.site_dist(p))      # grip site to target (vertex / box); inside box <=> dist_box == 0
        if closed:
            self._last_out, self._last_ax = np.nan, np.full(3, np.nan)
            ip_, _, op_ = self.in_pad()
            r["inpad"].append(ip_); r["padout"].append(self._last_out); r["opening"].append(np.nan if op_ is None else op_)
            r["padax"].append(self._last_ax)
        else:
            r["inpad"].append(0); r["padout"].append(np.nan); r["opening"].append(np.nan)
            r["padax"].append(np.full(3, np.nan))
        r["opos"].append(self.obj_point())
        r["two"].append(int(bool(tl and tr)) if (self._lf and self._rf) else touch)
        r.setdefault("touch_l", []).append(int(bool(tl)))      # contact per finger (orders addendum rule 19)
        r.setdefault("touch_r", []).append(int(bool(tr)))
        r["coll"].append(max((float(np.linalg.norm(np.asarray(self.d.xpos[v]) - self._oth0[k])) for k, v in
                              self._oth.items()), default=0.0))
        r["cfix"].append(float(np.abs(np.array([self.d.qpos[a] for a in self.cjoints]) - self.cq0).max())
                         if self.cjoints else 0.0)
        if getattr(self, "cjoint_names", None):
            r.setdefault("cfix_j", []).append(np.array([self.d.qpos[a] for a in self.cjoints]) - self.cq0)
            r.setdefault("cfix_gd", []).append(np.array([np.linalg.norm(np.asarray(self.d.xpos[b]) - r["gpos"][-1])
                                                         for b in self._cbodies]))
        if self.R0 is not None:
            R = np.asarray(self.d.xmat[self.obj_body], float).reshape(3, 3)
            c = np.clip((np.trace(self.R0.T @ R) - 1) / 2, -1, 1)
            r["tilt"].append(float(np.degrees(np.arccos(c))))
        else:
            r["tilt"].append(np.nan)
        r["tpos"].append(np.full(3, np.nan) if self.T is None else np.asarray(self.T, float))
        r["jmove"].append(float(np.abs(np.array([self.d.qpos[a] for a in self.joints]) - self.q0).max())
                          if self.joints else 0.0)

    def approach(self, a: dict) -> dict:
        """D83: hover or commit, from the gripper-site speed over the last HOVER_WINDOW control steps before the
        first close (or the end); and at the close, target error |T-O|, policy error |G-T|, and |G-O|."""
        n = len(a["dist"])
        ci = self.close_info
        end = ci["step"] if ci is not None else n
        g = a["gpos"][max(0, end - HOVER_WINDOW):end + (1 if ci is not None and end < n else 0)]
        sp = float(np.linalg.norm(np.diff(g, axis=0), axis=1).mean() * self.rate * 100) if len(g) > 1 else 0.0
        out = {"approach_speed_cms": round(sp, 2)}
        if ci is None:
            out["approach_class"] = "hovering" if sp < HOVER_CMS else "moving_no_close"
            return out
        k = ci["step"]
        reopen = np.flatnonzero(a["grip"][k:] <= 0)
        spell = slice(k, k + (int(reopen[0]) if len(reopen) else n - k))
        on_target = bool((a["touch"][spell] > 0).any())
        out["approach_class"] = "closed_on_target" if on_target else "committed_miss"
        cm = lambda u, v: round(100 * float(np.linalg.norm(np.asarray(u) - np.asarray(v))), 1)    # noqa: E731
        G, O, Os, T = ci["G"], ci["O"], ci["O_surf"], ci["T"]
        out.update(close_err_go_body_cm=cm(G, O), close_err_go_surf_cm=cm(G, Os),
                   close_err_target_cm="" if T is None else cm(T, O),
                   close_err_policy_cm="" if T is None else cm(G, T))
        return out

    def coll_name(self) -> str:
        if not self._oth:
            return ""
        return max(self._oth, key=lambda k: float(np.linalg.norm(np.asarray(self.d.xpos[self._oth[k]]) - self._oth0[k])))

    def d85(self, a: dict, handover: dict | None = None, rule: str = "b") -> dict:
        """D85 primary label = the earliest event: bad_handover (step start), aim_miss (close onset), slip (contact lost),
        collateral (first crossing), hovering (end); none = unlabelled (collateral_fixture is a tag only since Dec 8). Tags: collateral,
        collateral_fixture, bad_handover wherever they occur; wrong_object on an aim miss closing nearer another object."""
        n = len(a["dist"])
        out = {c: "" for c in D85_COLS}
        out["d85_steps"] = n
        if not n:
            out.update(d85_label="unlabelled", d85_event_step=-1)
            return out
        g = a["gpos"]
        sp = np.r_[0.0, np.linalg.norm(np.diff(g, axis=0), axis=1)] * self.rate * 100          # cm/s per step
        sp5 = np.convolve(sp, np.ones(5) / 5, mode="full")[:n]                                  # trailing 5-step mean
        ev, tags = [], []
        if handover and handover.get("bad"):
            ev.append((-1, "bad_handover")); tags.append("bad_handover")
            out["handover"] = handover.get("why", "")
        for c in self.closes:                                    # aim miss: first close that never gets within 2 cm
            k = c["step"]
            if k >= n:
                continue
            e = k
            while e < min(n, k + CLOSE_WIN) and a["grip"][e] > 0:
                e += 1
            w = slice(k, max(e, k + 1))
            dmin = float(a["dist"][w].min())
            if rule == "touch":      # first D85 version: any gripper-target contact or gripper geoms within 2 cm exempts
                miss = dmin > AIM_M and not bool((a["touch"][w] > 0).any())
            else:
                # rule b (4a, Dec 8, final): exempt = two-finger contact, or the target inside the pad region grown by
                # 2 cm; rule a = two-finger contact only; rule c = two-finger contact or grip site within 2 cm
                sd = c.get("sd") or [float("inf")]
                ip = c.get("ip") or [0]
                two = bool((a["two"][w] > 0).any())
                m_ = max(e - k, 1)
                if rule == "a":
                    miss = not two
                elif rule == "c":
                    miss = min(sd[:m_]) > AIM_M and not two
                else:
                    miss = not any(ip[:m_]) and not two
                loc = next((x for x in (c.get("loc") or []) if x is not None), None)
                out.update(aim_site_dist_cm=round(100 * min(sd), 1) if np.isfinite(min(sd)) else "",
                           aim_two_finger=int(two), aim_pad_local_cm="" if loc is None else " ".join(map(str, loc)),
                           aim_opening_cm=next((x for x in (c.get("op") or []) if x is not None), ""))
            if miss:
                ev.append((k, "aim_miss"))
                cm = lambda u, v: round(100 * float(np.linalg.norm(np.asarray(u) - np.asarray(v))), 1)   # noqa: E731
                G, O, Os, T = c["G"], c["O"], c["O_surf"], c["T"]
                out.update(aim_dist_cm=round(100 * dmin, 1), aim_err_go_cm=cm(G, Os),
                           aim_err_target_cm="" if T is None else cm(T, O),
                           aim_err_policy_cm="" if T is None else cm(G, T))
                if c["near"][0] and c["near"][1] < float(np.linalg.norm(np.asarray(Os) - np.asarray(G))):
                    tags.append("wrong_object")
                break
        if self.obj_body is not None:                                       # slip: objects
            held = np.flatnonzero((a["obj_dz"] >= LIFT_M) & (a["two"] > 0))
        else:                                                               # fixtures: handle / knob held closed
            held = np.flatnonzero((a["touch"] > 0) & (a["grip"] > 0))
        if len(held):
            L = int(held[0])
            lost = np.flatnonzero((a["touch"][L:] == 0) & (a["grip"][L:] > 0) & (sp5[L:] >= SLIP_CMS))
            if len(lost):
                ev.append((L + int(lost[0]), "slip"))
                out["slip_lift_cm"] = "" if self.obj_body is None else round(100 * float(np.nanmax(a["obj_dz"][L:])), 1)
        cc = np.flatnonzero(a["coll"] > COLL_M)
        if len(cc):
            ev.append((int(cc[0]), "collateral")); tags.append("collateral")
            out.update(collateral_obj=self.coll_name(), collateral_cm=round(100 * float(a["coll"].max()), 1))
        cf = np.flatnonzero(a["cfix"] >= COLL_FIX)
        if len(cf):
            tags.append("collateral_fixture")      # tag only (4a, Dec 8): it mostly measured a timed effect
            out["collateral_fixture_move"] = round(float(a["cfix"].max()), 3)
        closed_on = bool(((a["grip"] > 0) & (a["touch"] > 0)).any())
        hs = float(sp[max(1, n - HOVER_WINDOW):].mean()) if n > 1 else 0.0
        out["hover_speed_cms"] = round(hs, 2)
        if hs < HOVER_CMS and not closed_on:
            ev.append((n - 1, "hovering"))
        if ev:
            t, lab = min(ev, key=lambda x: x[0])
            out.update(d85_label=lab, d85_event_step=t)
        else:
            out.update(d85_label="unlabelled", d85_event_step=-1)
            # 4a, Dec 8: a named sub-count, not a label: still in a grasp at the end, gripper never opened after it
            held = (a["two"][-1] > 0) if self._lf and self._rf else (a["touch"][-1] > 0)
            if held and a["grip"][-1] > 0:
                out["d85_unlabelled_sub"] = "never_released"
        out["d85_tags"] = " ".join(dict.fromkeys(tags))
        return out

    def arrays(self) -> dict:
        out = {k: np.asarray(v, np.float64) for k, v in self.rec.items()}
        if getattr(self, "cjoint_names", None):
            out["cfix_names"] = np.array(self.cjoint_names)
        return out

    def label(self, horizon: int, steps: int, success: bool, target_name: str = "obj",
              handover: dict | None = None) -> dict:
        a = self.arrays()
        n = len(a["dist"])
        out = {"min_dist_cm": round(100 * float(a["dist"].min()), 1) if n else "",
               "dist_kind": "geom" if self.exact and self._tcoll else "box_lower_bound",
               "min_dist_box_cm": round(100 * float(a["dist_box"].min()), 1) if n else "",
               "center_dist_at_min_cm": "" if not n or self.obj_body is None
               else round(100 * float(a["dist_center"][int(np.argmin(a["dist"]))]), 1),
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
        height_stage = None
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
                # gripper-state rule (4a, Dec 8): after the lift, the first loss of gripper-target contact; gripper
                # still commanded closed = slip or drop at any height; commanded open = released (no success, so
                # placed wrong); never lost = still held
                L = int(lifted[0])
                lost = np.flatnonzero(a["touch"][L:] == 0)
                if not len(lost):
                    stage = "grasped_not_placed"
                else:
                    k = L + int(lost[0])
                    stage = "grasped_lost" if a["grip"][k] > 0 else "grasped_not_placed"
                # start-height rule (first version), kept for comparison
                after = slice(L, None)
                dropped = ((a["obj_dz"][after] < DROP_M) & (a["touch"][after] == 0)).any()
                height_stage = "grasped_lost" if dropped else "grasped_not_placed"
        out.update(stage_label=stage, tags=" ".join(tags), stage_height_rule=height_stage or stage)
        out.update(self.approach(a))
        out.update(self.d85(a, handover))
        out["d85_label_touch_rule"] = self.d85(a, handover, rule="touch")["d85_label"]
        out["d85_label_rule_a"] = self.d85(a, handover, rule="a")["d85_label"]
        out["d85_label_rule_c"] = self.d85(a, handover, rule="c")["d85_label"]
        b1 = d85_offline(a, "b1", self.rate, self.obj_body is not None, bool(handover and handover.get("bad")),
                         bool(self._lf and self._rf))
        out["d85_label_b1"] = b1["label"]
        out["grasp_budget_no_close"] = getattr(self, "budget_no_close", "")
        if success:
            for k_ in ("d85_label", "d85_label_touch_rule", "d85_label_rule_a", "d85_label_rule_c", "d85_label_b1"):
                out[k_] = "success"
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
        self.rate = float(getattr(env, "control_freq", 20))
        self._init_common()
        import os
        fd = os.environ.get("RUA_CLOSE_FRAMES")      # diagnosis: frames of the first 10 steps of each close
        if fd:
            from pathlib import Path
            self._fd, self._env = Path(fd), env
            self._fd.mkdir(parents=True, exist_ok=True)
            self._tag = f"{task}_{id(self) % 10000:04d}"
            self.frame_fn = self._save_frame

    def _save_frame(self, close_step: int, j: int, loc, op) -> None:
        import imageio
        cams = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
        ims = [self._env.sim.render(width=320, height=320, camera_name=c)[::-1] for c in cams]
        loc_s = "na" if loc is None else "_".join(f"{v:+.1f}" for v in loc)
        imageio.imwrite(self._fd / f"{self._tag}_close{close_step:04d}_k{j:02d}_padloc{loc_s}_open{op}.png",
                        np.concatenate(ims, 1))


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
        self.rate = float(getattr(e, "control_freq", 20))
        self._init_common()

    def label(self, horizon: int, steps: int, success: bool, target_name: str = "", handover=None) -> dict:
        return super().label(horizon, steps, success, target_name or self._main_name, handover)


# ------------------------------------------------------------------------------------------------ D85, offline
RULES = ("b1", "b", "b2", "b3", "a", "c", "touch")
STOP_M = 0.001          # b1: the fingers have stopped when the opening changes by under 1 mm in a step


def d85_offline(a: dict, rule: str = "b1", rate: float = 20.0, has_obj: bool = True, bad_handover: bool = False,
                fingers: bool = True) -> dict:
    """D85 primary label from the saved per-step arrays alone (state npz), for any aim rule:
      b1  (primary, 4a Dec 8) judged at the step the fingers stop (opening change < 1 mm) or the window end: exempt if
          two-finger contact by then, or the target inside the pad region grown by 2 cm at that step
      b   exempt if inside the grown region at any step of the window, or two-finger contact
      b2  as b, but no margin along the approach axis (2 cm on the other two)
      b3  as b, and also a miss when the fingers close to under 1 cm with no two-finger contact
      a   exempt only on two-finger contact;  c  two-finger contact or grip site within 2 cm;  touch  any contact or
          gripper geoms within 2 cm (the first D85 version)
    Aim-miss errors at the judged close: |G-T|, |G-O| (O = object body / fixture part centre) split into world z and
    horizontal, and |T-O|."""
    n = len(a["dist"])
    out = {"label": "unlabelled", "event_step": -1, "aim_step": "", "t_source": "", "g_t_cm": "", "g_t_z_cm": "", "g_t_xy_cm": "",
           "g_o_cm": "", "g_o_z_cm": "", "g_o_xy_cm": "", "t_o_cm": "", "aim_opening_cm": "", "aim_padout_cm": "",
           "sub": ""}
    if not n:
        return out
    g = a["gpos"]
    sp = np.r_[0.0, np.linalg.norm(np.diff(g, axis=0), axis=1)] * rate * 100
    sp5 = np.convolve(sp, np.ones(5) / 5, mode="full")[:n]
    grip, touch, two = a["grip"], a["touch"], a["two"] if fingers else a["touch"]
    ev = [(-1, "bad_handover")] if bad_handover else []
    onsets = [k for k in range(n) if grip[k] > 0 and (k == 0 or grip[k - 1] <= 0)]
    for k in onsets:
        e = k
        while e < min(n, k + CLOSE_WIN) and grip[e] > 0:
            e += 1
        w = np.arange(k, max(e, k + 1))
        tw = bool((two[w] > 0).any())
        po, op, ax = a["padout"][w], a["opening"][w], a["padax"][w]
        if rule == "touch":
            miss = float(a["dist"][w].min()) > AIM_M and not bool((touch[w] > 0).any())
        elif rule == "a":
            miss = not tw
        elif rule == "c":
            miss = float(a["sdist"][w].min()) > AIM_M and not tw
        elif rule == "b1":
            j = len(w) - 1
            for i in range(1, len(w)):
                if np.isfinite(op[i]) and np.isfinite(op[i - 1]) and abs(op[i] - op[i - 1]) < 100 * STOP_M:
                    j = i
                    break
            miss = not (bool((two[w[:j + 1]] > 0).any()) or (np.isfinite(po[j]) and po[j] <= AIM_M))
        else:
            if rule == "b2":
                ins = np.isfinite(ax).all(1) & (ax[:, 1] <= 0) & (np.linalg.norm(ax[:, [0, 2]], axis=1) <= AIM_M)
            else:
                ins = np.isfinite(po) & (po <= AIM_M)
            miss = not (bool(ins.any()) or tw)
            if rule == "b3" and not miss:
                miss = bool(np.nanmin(op) < 1.0) if np.isfinite(op).any() else False
                miss = miss and not tw
        if miss:
            ev.append((k, "aim_miss"))
            G, T, O = g[k], a["tpos"][k], a["opos"][k] if "opos" in a else np.full(3, np.nan)
            out["t_source"] = "command"
            if not np.isfinite(T).all() and "opos" in a:
                # no commanded point logged (D81 RoboCasa runs, oracle commands): proxy = the target point at the
                # step start (object body / fixture part centre); |T-O| then = how far the target moved by the close
                T = a["opos"][0]
                out["t_source"] = "proxy_target_at_start"
            f = lambda v: round(100 * float(v), 1) if np.isfinite(v) else ""                   # noqa: E731
            out.update(aim_step=k, g_t_cm=f(np.linalg.norm(G - T)), g_t_z_cm=f(G[2] - T[2]),
                       g_t_xy_cm=f(np.linalg.norm((G - T)[:2])), g_o_cm=f(np.linalg.norm(G - O)),
                       g_o_z_cm=f(G[2] - O[2]), g_o_xy_cm=f(np.linalg.norm((G - O)[:2])),
                       t_o_cm=f(np.linalg.norm(T - O)), aim_opening_cm=round(float(np.nanmin(op)), 1)
                       if np.isfinite(op).any() else "", aim_padout_cm=round(100 * float(np.nanmin(po)), 1)
                       if np.isfinite(po).any() else "")
            break
    if has_obj:
        held = np.flatnonzero((a["obj_dz"] >= LIFT_M) & (two > 0))
    else:
        held = np.flatnonzero((touch > 0) & (grip > 0))
    if len(held):
        L = int(held[0])
        lost = np.flatnonzero((touch[L:] == 0) & (grip[L:] > 0) & (sp5[L:] >= SLIP_CMS))
        if len(lost):
            ev.append((L + int(lost[0]), "slip"))
    cc = np.flatnonzero(a["coll"] > COLL_M)
    if len(cc):
        ev.append((int(cc[0]), "collateral"))
    cf = np.flatnonzero(a["cfix"] >= COLL_FIX)
    # collateral_fixture: a tag only (4a, Dec 8), not a primary event
    hs = float(sp[max(1, n - HOVER_WINDOW):].mean()) if n > 1 else 0.0
    if hs < HOVER_CMS and not bool(((grip > 0) & (touch > 0)).any()):
        ev.append((n - 1, "hovering"))
    if ev:
        out["event_step"], out["label"] = min(ev, key=lambda x: x[0])
    elif two[-1] > 0 and grip[-1] > 0:
        out["sub"] = "never_released"
    elif (has_obj and not (two > 0).any() and float(np.nanmax(a["obj_dz"])) < LIFT_M
          and any(bool(((a["padout"][k:k + CLOSE_WIN] <= AIM_M) & (touch[k:k + CLOSE_WIN] > 0)).any()) for k in onsets)):
        out["sub"] = "one_pad_close_no_lift"      # 4a, Dec 8 (pending Adi): closed on it with one pad, no lift
    elif float(a["dist"].min()) > REACH_M and hs >= HOVER_CMS:
        out["sub"] = "never_reached_moving"       # 4a, Dec 8 (pending Adi): never within 5 cm, still moving
    elif not has_obj and float(a["dist"].min()) <= REACH_M and float(np.nanmax(a["jmove"])) >= MOVE_EPS:
        out["sub"] = "fixture_moved_partly"       # 4a, Dec 8: reached, target joint moved >= 0.02, no success
    elif has_obj and bool(((a["obj_dz"] >= LIFT_M) & (touch > 0)).any()):
        out["sub"] = "grasped_not_placed"         # 4a, Dec 8: lifted in contact, no success, no event
    out["tags"] = " ".join(t for t, c in (("collateral", len(cc)), ("collateral_fixture", len(cf)),
                                          ("bad_handover", bad_handover)) if c)
    return out
