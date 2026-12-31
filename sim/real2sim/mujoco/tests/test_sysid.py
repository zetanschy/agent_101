"""The identification: the motions are safe, and the fit finds a servo whose numbers are known."""
import json

import numpy as np
import pytest

from real2sim import units
from real2sim.mujoco import sysid as S
from real2sim.mujoco import servo_fit as F


@pytest.fixture(scope="module")
def plan():
    return S.plan()


def record(scene, servo, plan, only, hz=100):
    """What the recorder would save if the arm were `servo`: jittered times, whole encoder ticks."""
    rng, u, i = np.random.default_rng(0), scene.units(), [plan["names"].tolist().index(n) for n in only]
    keep = np.isin(plan["label"], i)
    goal, n = plan["goal"][keep], int(keep.sum())
    t_goal = np.arange(n) / S.FPS + rng.uniform(0, 0.004, n)
    t_read = np.arange(int(n / S.FPS * hz)) / hz + rng.uniform(0, 0.001, int(n / S.FPS * hz))
    sim, g = S.Sim(scene), u.to_urdf(goal)
    q = sim.run([servo], sim.stream(t_goal, g, 0, t_read[-1] + 0.05, servo.max_velocity), g[0], t_read)[0]
    state = units.ticks_to_lerobot(np.round(units.lerobot_to_ticks(u.to_lerobot(q))))
    return {"goal": goal, "label": plan["label"][keep], "names": plan["names"], "meta": json.dumps(plan["meta"]),
            "t_goal": t_goal, "t_read": t_read, "state": state, "volt": np.full((len(t_read), 6), 7.4)}


def test_the_motions_stay_clear_and_slow(plan):
    for name, r in plan["report"].items():
        if name not in ("approach", "return"):
            assert r["table_mm"] >= 40 and r["base_mm"] >= 40 and r["wall_mm"] >= 40, name
    arm = np.abs(np.diff(plan["goal"][:, :5], axis=0))
    smooth = plan["label"][1:] != plan["names"].tolist().index("steps")
    assert arm[smooth].max() * S.FPS <= S.V_MAX * 1.02 and arm.max() <= 8.0 + 1e-6


def test_a_motion_into_the_table_is_refused(monkeypatch):
    real = S.motions
    down = np.array([0.0, 40.0, 30.0, 30.0, -88.0, 20.0])
    monkeypatch.setattr(S, "motions", lambda p=False: {"down": np.concatenate([S._move(S.BASE, down), S._move(down, S.BASE)])})
    with pytest.raises(ValueError, match="down: .* from the table"):
        S.plan()
    assert real()


def test_the_pose_that_hit_the_wall_is_refused(monkeypatch):
    monkeypatch.setattr(S, "HOLDS", (*S.HOLDS[:3], (-60, -30, 0)))  # 2026-12-30: the wrist camera touched the wall
    with pytest.raises(ValueError, match="loaded: .* from the wall"):
        S.plan(payload_g=150.0)


def test_the_batch_simulation_is_servo_fits(scene, servo):
    servo = servo.replace(dead_time=6 / (S.FPS * S.SUBSTEPS))  # whole steps: ArmSim rounds up to one
    g = scene.units().to_urdf(np.concatenate([S._hold(S.BASE, 0.5), S._move(S.BASE, S.BASE + [0, 20, -20, 10, 30, 20])]))
    t = np.arange(len(g)) / S.FPS
    sim = S.Sim(scene)
    q = sim.run([servo, servo.replace(dead_time=0.1)], sim.stream(t, g, 0, t[-1] + 0.04, servo.max_velocity), g[0], t)
    ref = F.ArmSim(scene, S.SUBSTEPS).run(servo, {"goal": g, "state": g, "fps": S.FPS})
    assert np.degrees(np.abs(q[0] - ref)).max() < 0.05
    assert np.degrees(np.abs(q[1] - ref)).max() > 1.0  # the other candidate really is another servo


def test_the_fit_finds_a_known_servo(scene, servo, plan):
    true = servo.replace(dead_time=0.022, joints={n: j.replace(kp=j.kp * 0.85, damping=j.damping * 0.75, frictionloss=0.06, load_friction=0.45)
                                                  for n, j in servo.joints.items()})
    rec = record(scene, true, plan, ("steps", "holds"))
    segs = S.segments(rec, {}, scene, servo.max_velocity)
    assert [s["name"] for s in segs] == ["steps", "holds"]
    found, _, _, _ = S.fit(servo, segs, starts=1, log=lambda s: None)
    got, want = (dict(zip(S.NAMES, np.exp(S.to_x(s)))) for s in (found, true))
    for n in ("kp", "damping", "friction", "load friction", "dead time"):
        assert got[n] == pytest.approx(want[n], rel=0.05), n


def test_the_fit_finds_a_slow_gripper(scene, servo, plan):
    """2026-12-31: the twin's gripper closed 2.3x faster than the real one, and nothing refitted it."""
    true = servo.with_joint("Jaw", kd=0.2, damping=0.65, armature=0.026)
    fast = servo.with_joint("Jaw", kd=0.77, damping=0.06, armature=0.0065)
    segs = S.segments(record(scene, true, plan, ("gripper",)), {}, scene, servo.max_velocity)
    found = S.fit_jaw(fast, segs)
    assert S.score(fast, segs)["gripper"][5] > 2.0 and S.score(found, segs)["gripper"][5] < 0.15
    assert found.joint("Jaw").damping == pytest.approx(0.65, rel=0.1)
    assert found.joint("Pitch") == fast.joint("Pitch")
