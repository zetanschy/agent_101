#!/usr/bin/env python3
"""Play the identification motions on the follower and record how it moved.

    ./robot sysid-record                    # the arm: ~3.5 min of motion, stay at the power switch
    ./robot sysid-record --payload 150      # a second run holding an object of 150 g (~1 min)
    ./robot sysid-record --sim mujoco       # rehearse on the simulated arm

It plays a plan that real2sim.mujoco.sysid has already played in the twin, and nothing
else. Goals go out at 30 Hz; in between, position, speed, load, voltage and temperature are
read as fast as the bus allows, each with the time it was read.

IT STOPS, holding the arm where it is, when a joint is DEVIATION deg away from where the
twin says it should be for longer than PATIENCE s (it hit something, or a servo gave up),
when a servo reaches HOT deg C, when the bus stops answering, or on Ctrl-C. Torque stays on:
a limp arm falls. `./robot home` brings it back.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# 12 deg let the arm push on the wall for 5 s on 2026-12-30; free motion stayed under 5.4.
DEVIATION, PATIENCE, HOT, NEAR_HOME = 9.0, 0.3, 60, 9.0  # deg, s, deg C, deg


class Stop(Exception):
    """A reason to stop; the arm is left holding its position."""


class RealArm:
    BLOCK, FIELDS = (56, 8), {"Present_Position": (56, 2), "Present_Velocity": (58, 2), "Present_Load": (60, 2),
                              "Present_Voltage": (62, 1), "Present_Temperature": (63, 1)}  # one read for all five

    def __init__(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.robot = SO101Follower(SO101FollowerConfig(
            port=os.environ.get("ROBOT_PORT", "/dev/ttyACM1"), id=os.environ.get("ROBOT_ID", "zetans_follower"),
            cameras={}, use_degrees=True, disable_torque_on_disconnect=False))
        self.robot.connect()
        self.bus = self.robot.bus
        self.ids = [self.bus.motors[m].id for m in MOTORS]

    def read(self):
        """(position, speed, load, voltage, temperature), 6 each, or None when the bus missed one."""
        bus = self.bus
        _, comm = bus._sync_read(*self.BLOCK, self.ids, raise_on_error=False)
        if not bus._is_comm_success(comm):
            return None
        raw = {f: bus._decode_sign(f, {i: bus.sync_reader.getData(i, *at) for i in self.ids}) for f, at in self.FIELDS.items()}
        raw["Present_Position"] = bus._normalize(raw["Present_Position"])
        x = np.array([[raw[f][i] for i in self.ids] for f in self.FIELDS], float)
        x[3] /= 10.0  # 0.1 V per count
        return x

    def goal(self) -> np.ndarray:
        g = self.bus.sync_read("Goal_Position", num_retry=3)
        return np.array([g[m] for m in MOTORS], float)

    def write(self, q) -> None:
        self.bus.sync_write("Goal_Position", dict(zip(MOTORS, map(float, q))))

    def registers(self) -> dict:
        names = ("P_Coefficient", "I_Coefficient", "D_Coefficient", "Max_Torque_Limit", "Max_Voltage_Limit", "Acceleration")
        return {n: {m: int(self.bus.read(n, m, num_retry=3)) for m in MOTORS} for n in names}

    def close(self) -> None:
        self.robot.disconnect()


class SimArm:
    """The live sim behind the same five calls; it has no load, voltage or temperature."""

    def __init__(self):
        from real2sim.live import protocol

        self.call = protocol.call
        self.sock = protocol.connect(os.environ["ROBOT_PORT"], 30.0)
        self.call(self.sock, "hello", warp=False)

    def read(self):
        s = self.call(self.sock, "observe", images=[], units="degrees")["state"]
        time.sleep(0.003)  # about what the real bus takes
        x = np.full((5, 6), np.nan)
        x[0] = [s[m] for m in MOTORS]
        return x

    def goal(self) -> np.ndarray:
        return self.read()[0]

    def write(self, q) -> None:
        self.call(self.sock, "act", action=dict(zip(MOTORS, map(float, q))), units="degrees")

    def registers(self) -> dict:
        return {}

    def close(self) -> None:
        self.sock.close()


def play(arm, plan, ask=input) -> dict:
    """Play the plan and return the recording. Raises Stop, with the arm holding still."""
    goal, pred, label, fps = plan["goal"].copy(), plan["pred"], plan["label"], plan["fps"]
    names = plan["names"].tolist()
    payload = plan["payload_g"] > 0
    first = arm.read()
    if first is None:
        raise Stop("the bus did not answer the first read")
    far = np.abs(first[0] - pred[0])[:5]
    if far.max() > NEAR_HOME:
        raise Stop(f"{MOTORS[int(far.argmax())]} is {far.max():.0f} deg from the home pose: run ./robot home first")
    # Start from the goals the servos already hold and fade into the plan's over 1 s, so nothing jumps.
    fade = np.clip(1 - np.arange(len(goal)) / fps, 0, 1)[:, None]
    goal += fade * (arm.goal() - goal[0])

    t_goal, t_read, rows = np.zeros(len(goal)), [], []
    last, seen, bad_since, start = first[0], time.perf_counter(), None, time.perf_counter()

    def read_until(deadline: float, want) -> None:
        nonlocal last, seen, bad_since
        while True:
            t = time.perf_counter()
            if t >= deadline:
                return
            x = arm.read()
            now = time.perf_counter()
            if x is None:
                if now - seen > PATIENCE:
                    raise Stop("the bus stopped answering")
                continue
            last, seen = x[0], now
            t_read.append((t + now) / 2 - start)
            rows.append(x)
            if np.nanmax(x[4], initial=0) >= HOT:
                raise Stop(f"{MOTORS[int(np.nanargmax(x[4]))]} is at {np.nanmax(x[4]):.0f} deg C: let it cool down")
            off = np.abs(x[0] - want)[:5]  # not the gripper: an object blocks it, and its torque is limited
            if off.max() <= DEVIATION:
                bad_since = None
            elif bad_since is None:
                bad_since = now
            elif now - bad_since > PATIENCE:
                raise Stop(f"{MOTORS[int(off.argmax())]} is {off.max():.0f} deg from where the twin says it should be")

    try:
        for k in range(len(goal)):
            if k == 0 or label[k] != label[k - 1]:
                name = names[label[k]]
                print(f"  {name}", flush=True)
                if payload and name in ("close", "release"):
                    paused = time.perf_counter()
                    ask("    put the object between the fingers, then press ENTER: " if name == "close"
                        else "    hold the object, then press ENTER and the jaws open: ")
                    start += time.perf_counter() - paused  # the clock stands still while the arm waits
                    seen, bad_since = time.perf_counter(), None
            read_until(start + k / fps, pred[max(k - 1, 0)])
            arm.write(goal[k])
            t_goal[k] = time.perf_counter() - start
        read_until(start + len(goal) / fps, pred[-1])
    except (Stop, KeyboardInterrupt) as e:
        arm.write(last)  # hold here
        raise Stop(str(e) or "Ctrl-C") from None
    x = np.array(rows)
    return {"goal": goal, "label": label, "names": plan["names"], "t_goal": t_goal, "t_read": np.array(t_read), "state": x[:, 0],
            "speed": x[:, 1], "load": x[:, 2], "volt": x[:, 3], "temp": x[:, 4]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan", required=True, type=pathlib.Path, help="written by ./robot sysid-record")
    p.add_argument("--yes", action="store_true", help="do not wait for ENTER (rehearsals)")
    a = p.parse_args(argv)
    with np.load(a.plan) as z:
        plan = {k: z[k] for k in z.files}
    meta = json.loads(str(plan.pop("meta")))
    plan |= {"fps": meta["fps"], "payload_g": meta["payload_g"]}
    sim = os.environ.get("ROBOT_TYPE") == "real2sim"
    ask = (lambda text: print(text)) if a.yes else input
    print(f"{len(plan['goal']) / meta['fps'] / 60:.1f} min of motion on the {'SIMULATED' if sim else 'REAL'} arm.\n"
          "Clear the table: no cup, no caps, nothing within 45 cm of the base. Stay at the power switch.", flush=True)
    ask("Press ENTER to start, Ctrl-C to leave: ")
    arm = SimArm() if sim else RealArm()
    try:
        meta["registers"] = arm.registers()
        rec = play(arm, plan, ask)
    except Stop as e:
        print(f"\nSTOPPED: {e}.\nNothing was saved. The arm is holding its position with torque on; "
              "clear its way, then run ./robot home", flush=True)
        return 1
    finally:
        arm.close()
    meta["sim"] = sim
    kind = ("sim_" if sim else "") + (f"payload{meta['payload_g']:g}_" if meta["payload_g"] else "")
    out = a.plan.parent / f"rec_{kind}{time.strftime('%Y%m%d_%H%M%S')}.npz"
    np.savez_compressed(out, **rec, meta=json.dumps(meta))
    hz = len(rec["t_read"]) / rec["t_read"][-1]
    volt = "" if sim else f", supply {np.nanmedian(rec['volt']):.1f} V, hottest servo {np.nanmax(rec['temp']):.0f} deg C"
    print(f"saved {out}\n{hz:.0f} reads per second{volt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
