"""Identify the servos from motions made for it: plan them, then fit a recording of them.

    ./robot sysid-record [--payload G] [--sim mujoco]     plan() here, then scripts/robot/sysid_record.py on the arm
    ./robot real2sim mujoco sysid-fit --rec A.npz[,B.npz] [--write]    -> config/<ds>.servo.json

servo_fit identified the servos from 46 s of teleoperation. This follows newton-calibration's
SO-101 recipe instead (docs/calibration/recipes/actuator.md): one motion per unknown, and a
score on motions the fit never saw.

    steps       +-8 deg jumps, joint by joint              dead time
    slow        +-8 deg at 4 deg/s                         dry friction (the lag flips with the direction)
    holds       five poses, each reached from both sides   kp: sag = gravity torque / kp; friction under load
    chirp       0.25 -> 3 Hz, joint by joint               damping, armature
    multisine   all arm joints at once
    gripper     free opening and closing                   the gripper's own speed (fit_jaw)
    waypoints   HELD OUT: random poses
    loaded      HELD OUT: holds with a weighed object in the jaws (--payload)
    teleop      episodes 0-1 of the calibration dataset: the speed (60-100 deg/s) the motions above
                stay under; episode 2 HELD OUT

SAFETY. plan() plays every motion in the twin first and raises unless each one stays
CLEAR_M away from the table, from the arm's own base and from the wall behind it (WALL_Y),
and LIMIT_DEG inside the joint limits. The way from the home pose and back is only held to
the home pose's own clearance.
The recorder refuses anything but a plan file, and stops when the arm leaves the twin's
prediction.

WHAT IS FITTED. One servo for the five arm joints (they are the same STS3215): kp, damping,
armature, the dry friction and how it grows with the load (servo.py), the dead time; and the
extra delay between a teleop recording's state and its action, which is the recorder's, not
the servo's. Not fitted: kd, because below the torque clamp only kd + damping shows; the
clamp, because no safe motion reaches it (full_duty_torque measures it from the load register
instead). The Jaw is the same servo at half the torque limit, fitted by itself (fit_jaw): kd,
damping and armature, so how fast it closes. Its kp, clamp, friction and flex stay grip_hold's
and servo_fit's: they come from real squeezes, and free motion cannot tell them apart. The arm's fit
runs from several starts, and a number the starts disagree on is not identified: it keeps its old value
and the rest is fitted again.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np

from .. import kinematics, paths
from ..scene import load as load_scene
from ..units import LEROBOT_JOINTS, URDF_JOINTS
from . import servo_fit as F
from .servo import GoalStream, ServoModel

FPS = 30
BASE = np.array([0.0, -30.0, 0.0, 0.0, -88.0, 20.0])  # lerobot units (deg, gripper %)
V_MAX = math.degrees(1.2)  # deg/s of every goal but the 8 deg steps
CLEAR_M = 0.04
WALL_Y = 0.105  # m behind the base's origin: measured, the wrist camera touched the wall there on 2026-12-30
HAND = ("wrist", "gripper", "jaw", "klip_support", "kwc500")
LIMIT_DEG = 5.0
HELD_OUT = ("waypoints", "loaded", "teleop ep2")
HOLDS = ((-30, 0, 0), (0, 0, 0), (25, -30, 0), (-50, 0, 0), (-30, 30, 30))  # lift, elbow, wrist flex
SUBSTEPS = 15  # dt 1/450 s: arm only, no contacts; the same scores as at 1/900


# --- the motions (lerobot units, 30 Hz goals) ---------------------------------------------

def _hold(q, s: float) -> np.ndarray:
    return np.repeat(np.asarray(q, float)[None], max(round(s * FPS), 1), 0)


def _move(a, b, v: float = 40.0) -> np.ndarray:
    """Minimum jerk from a to b, peaking at v deg/s."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(math.ceil(1.875 * np.abs(b - a).max() / v * FPS), 1)
    x = np.arange(1, n + 1)[:, None] / n
    return a + (b - a) * (10 * x**3 - 15 * x**4 + 6 * x**5)


def _path(*parts) -> np.ndarray:
    return np.concatenate([_hold(BASE, 0.5), *parts, _hold(BASE, 0.5)])


def _with(j: int, x) -> np.ndarray:
    """BASE with joint j moved by the series x."""
    g = np.repeat(BASE[None], len(x), 0)
    g[:, j] += x
    return g


def _chirp(s: float = 9.0, f0: float = 0.25, f1: float = 3.0, amp: float = 8.0) -> np.ndarray:
    t = np.arange(round(s * FPS)) / FPS
    f = f0 * (f1 / f0) ** (t / s)
    phase = 2 * np.pi * f0 * s / math.log(f1 / f0) * ((f1 / f0) ** (t / s) - 1)
    return np.minimum(amp, V_MAX / (2 * np.pi * f)) * np.sin(phase) * np.clip((s - t) / 0.3, 0, 1)


def _holds(jaw: float, poses=HOLDS) -> list:
    """Each pose reached from above and from below, and held."""
    out, at = [], np.r_[BASE[:5], jaw]
    for lift, elbow, wrist in poses:
        q = np.array([0.0, lift, elbow, wrist, BASE[4], jaw])
        for side in (6.0, -6.0):
            off = q + side * np.array([0, 1, 1, 1, 0, 0])
            out += [_move(at, off), _hold(off, 0.3), _move(off, q, 15.0), _hold(q, 1.2)]
            at = q
    return out + [_move(at, np.r_[BASE[:5], jaw])]


def motions(payload: bool = False) -> dict:
    """{name: (T, 6)}, each from BASE back to BASE."""
    if payload:
        return {"loaded": np.concatenate([_hold(np.r_[BASE[:5], 2.0], 0.5), *_holds(2.0, (*HOLDS[:2], HOLDS[3]))])}
    rng = np.random.default_rng(0)
    eight = round(0.8 * FPS)
    step = np.repeat([8.0, 0.0, -8.0, 0.0], eight)
    slow = np.interp(np.arange(8 * FPS) / FPS, [0, 2, 6, 8], [0.0, 8.0, -8.0, 0.0])
    t = np.arange(15 * FPS) / FPS
    freq = np.array([0.2, 0.5, 0.9, 1.4, 2.1, 2.9])
    multi = np.repeat(BASE[None], len(t), 0)
    for j in range(5):
        multi[:, j] += (3.0 / (1 + freq) * np.sin(2 * np.pi * freq * t[:, None] + rng.uniform(0, 6.28, 6))).sum(1)
    multi = BASE + (multi - BASE) * np.clip(np.minimum(t, t[-1] - t) / 0.5, 0, 1)[:, None]
    way, at = [], BASE
    for _ in range(9):
        q = np.array([*rng.uniform([-30, -45, -20, -30, -128], [30, 5, 25, 40, -48]), rng.uniform(5, 60)])
        way += [_move(at, q, 55.0), _hold(q, 0.4)]
        at = q
    jaw = [np.repeat([40.0, 0.0, -15.0, 0.0], eight), 2.0 * slow, 1.5 * _chirp(6.0)]
    return {
        "steps": _path(*(_with(j, step) for j in range(5))),
        "slow": _path(*(_with(j, slow) for j in range(5))),
        "holds": _path(*_holds(BASE[5])),
        "chirp": _path(*(_with(j, _chirp()) for j in range(5))),
        "multisine": _path(multi),
        "gripper": _path(*(_with(5, x) for x in jaw)),
        "waypoints": _path(*way, _move(at, BASE)),
    }


# --- the arm-only simulation, many servos at once --------------------------------------------

class Sim:
    """servo_fit's arm-only model under mujoco.rollout: one thread per candidate servo."""

    def __init__(self, scene, payload: float = 0.0):
        def hold_object(spec, _scene):
            if payload:
                spec.body("gripper").add_body(name="payload", pos=kinematics.GRASP_SITE_POS, mass=payload,
                                              inertia=[1e-5] * 3, explicitinertial=True)

        self.scene = scene
        self.arm = F.ArmSim(scene, SUBSTEPS, spec_hook=hold_object)
        self.dt = self.arm.m.opt.timestep
        self.models: list = []  # one per candidate, kept: a copy carries every mesh (12 ms)

    def stream(self, t_goal, goal, t0: float, t1: float, vmax) -> np.ndarray:
        """The firmware's slewed target from t0 to t1, one row per step, with no dead time
        (a dead time only shifts it). The goals land when they were really sent."""
        n = math.ceil((t1 - t0) / self.dt)
        k = np.clip(np.searchsorted(t_goal, t0 + np.arange(n) * self.dt + 1e-9, side="right") - 1, 0, None)
        s = GoalStream(goal[k], 1 / self.dt, 0.0, vmax, self.arm.limits, q0=goal[k[0]])
        return np.array([s.at(i * self.dt) for i in range(n)])

    def load(self, state: np.ndarray) -> np.ndarray:
        """(6,) qfrc_bias of a full-physics state (time, qpos, qvel, ...): the gravity torques."""
        import mujoco

        m, d = self.arm.m, self.arm.d
        d.qpos[:], d.qvel[:] = state[1:1 + m.nq], state[1 + m.nq:1 + m.nq + m.nv]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        out = np.empty(m.nv)
        mujoco.mj_rne(m, d, 0, out)
        return out[self.arm.b.dadr]

    def run(self, servos: list, u0: np.ndarray, q0, t: np.ndarray) -> np.ndarray:
        """(servos, len(t), 6) joint angles at the times t (s after the start)."""
        import mujoco
        from mujoco import rollout

        a, b = self.arm, self.arm.b
        n = len(u0)
        ctrl = np.zeros((len(servos), n, a.m.nu))
        self.models += [copy.copy(a.m) for _ in range(len(servos) - len(self.models))]
        models = self.models[: len(servos)]
        for i, sv in enumerate(servos):
            a.set_servo(sv, models[i])
            x = np.clip(np.arange(n) - sv.dead_time / self.dt, 0, n - 1)
            lo = x.astype(int)
            w = (x - lo)[:, None]
            ctrl[i][:, b.act] = u0[lo] * (1 - w) + u0[np.minimum(lo + 1, n - 1)] * w
        mujoco.mj_resetData(a.m, a.d)
        F.mdl.set_arm_state(b, a.d, q0)
        full = mujoco.mjtState.mjSTATE_FULLPHYSICS
        x0 = np.empty(mujoco.mj_stateSize(a.m, full))
        mujoco.mj_getState(a.m, a.d, x0, full)
        data = [mujoco.MjData(a.m) for _ in range(min(len(servos), os.cpu_count() or 1))]
        state = np.tile(x0, (len(servos), 1))
        q = [np.tile(np.asarray(q0, float), (len(servos), 1, 1))]
        with rollout.Rollout(nthread=len(data)) as pool:
            for k in range(0, n, SUBSTEPS):  # a frame at a time: the friction follows the load
                for sv, m, x in zip(servos, models, state):
                    m.dof_frictionloss[b.dadr] = sv.friction(self.load(x))
                out, _ = pool.rollout(models, data, state, ctrl[:, k:k + SUBSTEPS])
                state = out[:, -1].copy()
                q.append(out[:, :, 1 + np.asarray(b.qadr)])
        q = np.concatenate(q, 1)
        x = np.clip(np.asarray(t) / self.dt, 0, n - 1e-6)
        lo = x.astype(int)
        w = (x - lo)[None, :, None]
        return q[:, lo] * (1 - w) + q[:, lo + 1] * w


# --- the plan, checked in the twin ---------------------------------------------------------

def _clearance(sim: Sim, q: np.ndarray) -> tuple:
    """(to the table, to the arm's own base, to the wall), m. The parts' bounding boxes over the
    table and before the wall; the hand's mesh points to the bounding boxes of the base and shoulder. Not
    mj_geomDistance: it returned 0 for the wrist servo's mesh 25 cm above the table."""
    import mujoco

    m, d = sim.arm.m, sim.arm.d
    F.mdl.set_arm_state(sim.arm.b, d, q)
    mujoco.mj_kinematics(m, d)
    corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
    low, hand, base, back = [], [], [], []
    for g in np.flatnonzero(m.geom_group == 2):
        body, R, p = m.body(m.geom_bodyid[g]).name, d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        mid, half = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        box = p + (mid + corners * half) @ R.T
        if body not in ("world", "base", "shoulder"):
            back.append(box[:, 1].max())
        if body in ("base", "shoulder"):
            base.append((R, p, mid, half))
        elif body in ("lower_arm", *HAND):
            low.append((box[:, 2] - F.mdl.table_top(sim.scene, box[:, 0], box[:, 1])).min())
        if body in HAND:
            k = m.geom_dataid[g]
            hand.append(box if k < 0 else p + m.mesh_vert[m.mesh_vertadr[k]:][: m.mesh_vertnum[k]][::9] @ R.T)
    P = np.concatenate(hand)
    out = [np.linalg.norm(np.maximum(np.abs((P - p) @ R - mid) - half, 0), axis=1).min() for R, p, mid, half in base]
    return min(low), min(out), WALL_Y - max(back)


def plan(ds: str | None = None, payload_g: float = 0.0, home=None) -> dict:
    """The goals to play, the twin's prediction of the arm, and the clearances. Raises if
    any motion comes too close to anything."""
    sc = load_scene(ds)
    u, sim, servo = sc.units(), Sim(sc), ServoModel.from_scene(sc)

    def play(sim, goal):
        t, g = np.arange(len(goal)) / FPS, u.to_urdf(goal)
        return sim.run([servo], sim.stream(t, g, 0.0, t[-1] + 1 / FPS, servo.max_velocity), g[0], t)[0]

    if home is None:
        pose = json.loads((paths.REPO / "config" / "home_pose.json").read_text())
        home = np.array([pose[j] for j in LEROBOT_JOINTS])
    sag = home - u.to_lerobot(play(sim, _hold(home, 2.0))[-1])
    rest = home + np.r_[sag[:5], 0.0]  # the goal that holds the arm at home, not a sag below it
    up = np.r_[rest[:2], 70.0, rest[3:]]  # the elbow first: the hand rises at once
    end = np.r_[rest[:2], rest[2] - 3.0, rest[3:]]  # stop 3 deg above home, off the table
    parts = {"approach": np.concatenate([_hold(rest, 0.5), _move(rest, up), _move(up, BASE), _hold(BASE, 1.0)])}
    if payload_g:  # the jaws open and wait for the object, then close on it
        wide, shut = np.r_[BASE[:5], 60.0], np.r_[BASE[:5], 2.0]
        parts["open"] = np.concatenate([_move(BASE, wide), _hold(wide, 0.3)])
        parts["close"] = np.concatenate([_move(wide, shut), _hold(shut, 1.0)])
        parts |= motions(True)
        parts["release"] = np.concatenate([_move(shut, wide), _hold(wide, 1.0), _move(wide, BASE)])
    else:
        parts |= motions()
    parts["return"] = np.concatenate([_move(BASE, up), _move(up, end), _hold(end, 0.5)])
    goal = np.concatenate(list(parts.values()))
    label = np.concatenate([np.full(len(x), i) for i, x in enumerate(parts.values())])
    names = list(parts)

    q = play(sim, goal)
    if payload_g:
        held = label == names.index("loaded")
        q[held] = play(Sim(sc, payload_g / 1000), goal)[held]
    at_home = _clearance(sim, u.to_urdf(home))
    lim, inside = np.degrees(sim.arm.limits), np.degrees(u.to_urdf(goal))
    report, bad = {}, []
    for i, name in enumerate(names):
        k = np.flatnonzero(label == i)
        gaps = np.array([_clearance(sim, q[j]) for j in k[::2]]).min(0)
        speed = np.degrees(np.abs(np.gradient(q[k], axis=0) * FPS)).max() if len(k) > 1 else 0.0
        report[name] = {"seconds": round(len(k) / FPS, 1), "table_mm": round(gaps[0] * 1000), "base_mm": round(gaps[1] * 1000),
                        "wall_mm": round(gaps[2] * 1000), "peak_deg_s": round(float(speed))}
        by_home = name in ("approach", "return")
        need = np.minimum(np.array(at_home) - (0.002, 0.002, 0.005), CLEAR_M) if by_home else np.full(3, CLEAR_M)
        if (gaps < need).any():
            bad.append(f"{name}: {gaps[0] * 1000:.0f} mm from the table, {gaps[1] * 1000:.0f} mm from the base, "
                       f"{gaps[2] * 1000:.0f} mm from the wall")
        if not by_home and ((inside[k, :5] < lim[:5, 0] + LIMIT_DEG) | (inside[k, :5] > lim[:5, 1] - LIMIT_DEG)).any():
            bad.append(f"{name}: within {LIMIT_DEG} deg of a joint limit")
    if bad:
        raise ValueError("the twin refuses this plan:\n  " + "\n  ".join(bad))
    return {"goal": goal, "pred": u.to_lerobot(q), "label": label, "names": np.array(names), "report": report,
            "meta": {"ds": sc.ds, "scene_hash": sc.hash, "fps": FPS, "payload_g": payload_g}}


def write_plan(path: Path, p: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, goal=p["goal"], pred=p["pred"], label=p["label"], names=p["names"], meta=json.dumps(p["meta"]))


# --- a recording, cut into its motions --------------------------------------------------------

def segments(rec: dict, sims: dict, scene, vmax) -> list:
    """The recorded motions as fit data. `sims` caches one Sim per payload."""
    u, meta = scene.units(), json.loads(str(rec["meta"]))
    load = float(meta["payload_g"]) / 1000
    if load not in sims:
        sims[load] = Sim(scene, load)
    sim = sims[load]
    t_goal, t_read, goal, state = rec["t_goal"], rec["t_read"], u.to_urdf(rec["goal"]), u.to_urdf(rec["state"])
    out = []
    for i, name in enumerate(rec["names"].tolist()):
        if name in ("approach", "return", "open", "close", "release"):
            continue
        k = np.flatnonzero(rec["label"][: len(t_goal)] == i)
        if len(k) < FPS:
            continue
        t0, t1 = t_goal[k[0]], t_goal[k[-1]] + 1 / FPS
        r = np.flatnonzero((t_read >= t0) & (t_read < t1))
        r = r[::max(int(len(r) / (t1 - t0) / 100), 1)]  # 100 reads/s are plenty for 30 Hz goals
        out.append({"name": name, "sim": sim, "t": t_read[r] - t0, "q": state[r], "q0": np.median(state[r][:5], 0),
                    "u0": sim.stream(t_goal, goal, t0, t1, vmax), "jaw": name != "loaded"})
    return out


def teleop(scene, sim: Sim, episode: int, vmax) -> dict:
    """An episode of the calibration dataset as fit data. Its state was read a little before
    its action was sent, so it sees the servo's dead time plus a delay of its own."""
    d = F.episode_data(scene, episode)
    n = len(d["goal"])
    t = np.arange(n) / FPS
    return {"name": f"teleop ep{episode}", "sim": sim, "t": t, "q": d["state"], "q0": d["state"][0],
            "u0": sim.stream(t, d["goal"], 0.0, n / FPS, vmax), "jaw": False}


def errors_deg(servos: list, seg: dict, delays=None) -> np.ndarray:
    """(servos, reads, 6) sim minus real; the Jaw is 0 where an object blocks it.
    delays: the teleop recordings' own delay (s), per servo."""
    if delays is not None and seg["name"].startswith("teleop"):
        servos = [s.replace(dead_time=s.dead_time + x) for s, x in zip(servos, delays)]
    e = np.degrees(seg["sim"].run(servos, seg["u0"], seg["q0"], seg["t"]) - seg["q"])
    if not seg["jaw"]:
        e[..., 5] = 0.0
    return np.where(np.isfinite(e), e, 1e3)


def score(servo: ServoModel, segs: list, delay: float = 0.0) -> dict:
    return {s["name"]: np.sqrt((errors_deg([servo], s, [delay])[0] ** 2).mean(0)) for s in segs}


def full_duty_torque(recs: list, kp: float) -> float | None:
    """The clamp (N.m) at the recording's supply: kp over the duty the firmware spends per
    radian of error, on joints at rest. None for the simulated arm, which has no load register."""
    duty = []
    for r in recs:
        k = np.clip(np.searchsorted(r["t_goal"], r["t_read"], side="right") - 1, 9, len(r["t_goal"]) - 1)
        held = np.abs(r["goal"][k] - r["goal"][k - 9]).max(1) < 1e-6  # the goal stood still for 0.3 s
        err = np.radians(np.abs(r["goal"][k] - r["state"]))[:, :5]
        rest = held[:, None] & (r["speed"][:, :5] == 0) & (err > math.radians(1.5))
        duty.append(np.abs(r["load"][:, :5])[rest] / 1000 / err[rest])
    duty = np.concatenate(duty)
    return kp / float(np.median(duty)) if len(duty) else None


# --- the fit ------------------------------------------------------------------------------------

ARM = URDF_JOINTS[:5]
NAMES = ("kp", "damping", "armature", "friction", "load friction", "dead time", "teleop delay")
LO, HI = np.log(np.array([F.BOUNDS["kp"], F.BOUNDS["damping"], F.BOUNDS["armature"], F.BOUNDS["frictionloss"],
                          (0.01, 2.0), (0.002, 0.12), (0.001, 0.05)])).T


def to_x(s: ServoModel, delay: float = 0.005) -> np.ndarray:
    """log-parameters; the arm joints' own frictions, if they differ, as their geometric mean."""
    a = s.joint(ARM[0])
    dry = float(np.exp(np.mean([math.log(max(s.joint(n).frictionloss, 1e-3)) for n in ARM])))
    v = [a.kp, a.damping, a.armature, dry, max(a.load_friction, 1e-3), s.dead_time, delay]
    return np.clip(np.log(v), LO, HI)


def from_x(base: ServoModel, x: np.ndarray) -> ServoModel:
    v = [float(y) for y in np.exp(x)]
    js = {n: base.joint(n).replace(kp=v[0], damping=v[1], armature=v[2], frictionloss=v[3], load_friction=v[4]) for n in ARM}
    return base.replace(joints={**base.joints, **js}, dead_time=v[5])


def fit(base: ServoModel, segs: list, starts: int = 3, loose: float = 1.25, log=print) -> tuple:
    """(servo, teleop delay, {parameter: spread between the starts}, [parameters kept at base])."""
    from scipy.optimize import least_squares

    train = [s for s in segs if s["name"] not in (*HELD_OUT, "gripper")]
    every = np.arange(len(NAMES) if any(s["name"].startswith("teleop") for s in train) else len(NAMES) - 1)
    ref, step = to_x(base), 0.04

    def residuals(X: np.ndarray) -> np.ndarray:  # every motion counts the same, however long it is
        sv = [from_x(base, x) for x in X]
        return np.concatenate([errors_deg(sv, s, np.exp(X[:, 6]))[..., :5].reshape(len(X), -1) / math.sqrt(len(s["t"]))
                               for s in train], 1)

    def solve(x0: np.ndarray, free: np.ndarray):
        def full(z):
            x = np.repeat(ref[None], len(np.atleast_2d(z)), 0)
            x[:, free] = z
            return x

        def jac(z):  # every column in one batch; 4 % steps, because dry friction is not smooth
            r = residuals(full(np.concatenate([z[None], z + step * np.eye(len(free))])))
            return ((r[1:] - r[0]) / step).T

        return least_squares(lambda z: residuals(full(z))[0], np.clip(x0[free], LO[free] + 1e-3, HI[free] - 1e-3), jac,
                             bounds=(LO[free], HI[free]), loss="soft_l1", f_scale=0.02, xtol=1e-3, ftol=1e-3, max_nfev=25)

    rng, first = np.random.default_rng(0), ref.copy()
    first[4] = max(ref[4], math.log(0.3))  # from ~0 its log barely moves the residuals
    X0 = [first] + [first + rng.uniform(-0.6, 0.6, len(ref)) for _ in range(starts - 1)]
    sols = []
    for i, x0 in enumerate(X0):
        sols.append(solve(x0, every))
        log(f"  start {i}: cost {sols[-1].cost:.5f} after {sols[-1].nfev} tries")
    best = min(sols, key=lambda r: r.cost)
    good = [r.x for r in sols if r.cost < 1.05 * best.cost]
    if len(good) == 1 and starts > 1:
        log("  WARNING: every start ended somewhere else, so nothing says which numbers are identified")
    spread = dict(zip(NAMES, np.exp(np.ptp(good, axis=0)))) if len(good) > 1 else {}
    kept = [n for n in NAMES if spread.get(n, 1.0) > loose]
    x = x_all = ref.copy()
    x_all[every] = best.x
    if kept:
        log(f"  not identified, kept at the old value: {', '.join(kept)}")
        free = np.array([i for i in every if NAMES[i] not in kept])
        x = ref.copy()
        x[free] = solve(x_all, free).x
    return from_x(base, x), float(np.exp(x[6])), spread, kept


def fit_jaw(base: ServoModel, segs: list) -> ServoModel:
    """`base` with the gripper's kd, damping and armature fitted to the `gripper` motion."""
    from scipy.optimize import least_squares

    segs, names, step = [s for s in segs if s["name"] == "gripper"], ("kd", "damping", "armature"), 0.04
    if not segs:
        return base

    def servo(x):
        return base.with_joint("Jaw", **dict(zip(names, np.exp(x).tolist())))

    def residuals(X):
        return np.concatenate([errors_deg([servo(x) for x in X], s)[..., 5] for s in segs], 1)

    def jac(z):
        r = residuals(np.concatenate([z[None], z + step * np.eye(len(names))]))
        return ((r[1:] - r[0]) / step).T

    lo, hi = np.log([F.BOUNDS[n] for n in names]).T
    x0 = np.log([getattr(base.joint(ARM[0]), n) for n in names])  # the arm's: the same servo
    return servo(least_squares(lambda z: residuals(z[None])[0], np.clip(x0, lo + 1e-3, hi - 1e-3), jac, bounds=(lo, hi),
                               loss="soft_l1", f_scale=0.3, xtol=1e-3, ftol=1e-3, max_nfev=25).x)


def identify(recs: list, ds: str | None = None, starts: int = 3, log=print) -> dict:
    """Fit the recordings and score old against new on what was held out."""
    sc = load_scene(ds)
    old = ServoModel.from_scene(sc)
    volt = np.concatenate([r["volt"].ravel() for r in recs])
    volts = float(np.nanmedian(volt)) if np.isfinite(volt).any() else math.nan  # the simulated arm has none
    sims: dict = {0.0: Sim(sc)}
    segs = [s for r in recs for s in segments(r, sims, sc, old.max_velocity)]
    segs += [teleop(sc, sims[0.0], e, old.max_velocity) for e in (0, 1, 2)]
    new, delay, spread, kept = fit(old, segs, starts, log=log)
    new = fit_jaw(new, segs)
    stall = full_duty_torque(recs, new.joint(ARM[0]).kp)
    if stall:
        new = new.replace(joints={n: j.replace(effort=stall) if n in ARM else j for n, j in new.joints.items()})
    scores = {"old": score(old, segs), "new": score(new, segs, delay)}  # the old dead time was fitted on teleop: delay included
    arm = lambda tag, names: float(np.mean([scores[tag][n][:5].mean() for n in names]))  # noqa: E731
    held = [n for n in scores["new"] if n in ("waypoints", "loaded")]
    ok = bool(held) and arm("new", held) < arm("old", held) and arm("new", ["teleop ep2"]) <= arm("old", ["teleop ep2"]) + 0.05
    ok = ok and scores["new"].get("gripper", np.zeros(6))[5] <= scores["old"].get("gripper", np.zeros(6))[5]
    return {"old": old, "new": new, "delay": delay, "scores": scores, "spread": spread, "kept": kept, "volts": volts, "passes": ok}


def write_servo_json(res: dict, recs: list[str], ds: str | None = None) -> str:
    """The new servos over config/<ds>.servo.json; what described the old fit is dropped."""
    sc = load_scene(ds)
    cfg = json.loads(paths.config_path(sc.ds, "servo").read_text())
    rows = {n: {"source": f"measured: sysid.score, deg ({'held out' if n in HELD_OUT else 'fitted'})",
                "rmse_deg": v.round(3).tolist(), "before_deg": res["scores"]["old"][n].round(3).tolist()}
            for n, v in res["scores"]["new"].items()}
    src = (f"fitted: MUJOCO sysid.fit on {', '.join(recs)} and teleop episodes 0-1 (their own delay {res['delay'] * 1000:.0f} ms); "
           f"not identified, kept: {', '.join(res['kept']) or 'none'}; effort_limit measured: sysid.full_duty_torque at {res['volts']:.1f} V")
    jaw = (f"fitted: MUJOCO sysid.fit_jaw on the gripper motion of {', '.join(recs)}: kd, damping, armature; kept, from real "
           "squeezes and teleop: kp, effort_limit, frictionloss (grip_hold, servo_fit)")
    if "gripper" not in rows:
        jaw = sc.actuator()["joints"]["Jaw"]["source"]
    act = res["new"].to_config({**{n: src for n in ARM}, "Jaw": jaw}, source=src,
                               metrics={"source": "measured: sysid.score, sim minus real", "motions": rows})
    keep = {k: v for k, v in cfg["actuator"].items() if k not in ("per_joint_model", "kv_crosscheck")}
    return F.write_layer(sc.ds, {**cfg, "actuator": {**keep, **act}})
