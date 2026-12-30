#!/usr/bin/env python3
"""The recorder on a fake arm: it records what it plays, and stops holding still when it must.

    python3 scripts/robot/sysid_record_test.py        # numpy only, a few seconds
"""
import time

import numpy as np
from sysid_record import HOT, Stop, play

FPS, SECONDS = 30, 1.5


def plan(**kw) -> dict:
    n = int(FPS * SECONDS)
    goal = np.zeros((n, 6))
    goal[:, 1] = np.linspace(0, 20, n)
    return {"goal": goal, "pred": goal.copy(), "label": np.repeat([0, 1], [n // 2, n - n // 2]),
            "names": np.array(["approach", "steps"]), "fps": FPS, "payload_g": 0.0} | kw


class FakeArm:
    """Jumps to every goal, until something goes wrong at `at` s."""

    def __init__(self, fault=None, at=0.5, q0=0.0):
        self.fault, self.at, self.t0 = fault, at, time.perf_counter()
        self.q, self.sent, self.temp = np.full(6, q0, float), [], 30.0

    def read(self):
        time.sleep(0.003)
        late = time.perf_counter() - self.t0 > self.at
        if late and self.fault == "silent":
            return None
        q = self.q + (30.0 if late and self.fault == "pushed" else 0.0)
        return np.array([q, q * 0, q * 0, q * 0 + 7.5, np.full(6, HOT if late and self.fault == "hot" else 30.0)])

    def goal(self):
        return self.q.copy()

    def write(self, q):
        self.sent.append(np.array(q))
        self.q = np.array(q, float)


def stops(arm, word, **kw) -> None:
    try:
        play(arm, plan(**kw))
    except Stop as e:
        assert word in str(e), e
        return
    raise AssertionError(f"it did not stop: {word}")


def main() -> None:
    p = plan()
    arm = FakeArm(q0=2.0)
    rec = play(arm, p)
    assert np.allclose(rec["t_goal"], np.arange(len(p["goal"])) / FPS, atol=0.01), "goals went out late"
    assert len(rec["t_read"]) == len(rec["state"]) > 100 * SECONDS and (np.diff(rec["t_read"]) > 0).all()
    assert np.allclose(arm.sent[0], 2.0), "it must start from the goal the servos hold"
    assert np.allclose(arm.sent[-1], p["goal"][-1]), "and end on the plan's"
    assert np.allclose(rec["goal"], arm.sent), "the recording must carry the goals that were sent"

    pushed = FakeArm("pushed")
    stops(pushed, "from where the twin says")
    assert np.allclose(pushed.sent[-1] - pushed.sent[-2], 30.0, atol=1.0), "it must hold where the arm IS"
    assert time.perf_counter() - pushed.t0 < 1.0, "and stop within PATIENCE"
    stops(FakeArm("silent"), "stopped answering")
    stops(FakeArm("hot"), "cool down")
    away = FakeArm(q0=25.0)
    stops(away, "run ./robot home first")
    assert not away.sent, "it must not move an arm that is not at home"

    asked = []
    q = plan(payload_g=100.0, names=np.array(["close", "release"]))
    rec = play(FakeArm(), q, lambda text: (asked.append(text), time.sleep(0.5)))
    assert len(asked) == 2 and rec["t_goal"][-1] < SECONDS + 0.05, "the clock must stand still while it waits"
    print("sysid_record_test: all ok")


if __name__ == "__main__":
    main()
