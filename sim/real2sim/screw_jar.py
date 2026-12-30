"""The cream jar and its screw lid: two procedural meshes that really screw together.

Reconstructed on 2026-12-30 from two phone videos (464x832; camera poses from the sofa
fabric, 0.5 px) and the operator's calipers. The calipers set the size; the video gives the
rest at about 0.17 mm per pixel. JAR and LID say where each number comes from.

FRAMES. Both parts have +z up when the jar stands closed on the table.
    jar   origin at the centre of the bottom.
    lid   origin at the centre of its MOUTH (as objects.cap_mesh), +z to the closed top.
The thread is right-handed and single-start: a crest climbs `pitch` per 360 deg of +angle.

    python -m real2sim.screw_jar [--out DIR]      # jar.obj/.stl, lid.obj/.stl, metres
"""

from __future__ import annotations

import numpy as np

PITCH = 0.00354  # video: 3.52-3.55 mm from two starts and from the even and the odd frames

JAR = {
    "diameter": 0.0425,  # calipers. The part next to the lid in one shot: lid/jar = 0.94, not 1.08
    "height": 0.0255,  # calipers
    "shoulder": 0.0141,  # video, 13.95-14.3: top of the wide body
    "neck": 0.0336,  # video, 33.6: the plain neck and rim. Calipers "around 34.5": between this
    "crest": 0.0352,  # and the crest (video, 35.2), as jaws on a crest facing a valley read
    "bore": 0.0304,  # video, 30.4 at the rim
    "floor": 0.003,  # video, weak: 2.3-3.3
    "edge": 0.0005,  # assumed: rounding of the outer edges, under the video's resolution
    # thread: crest height at angle 0 of the first pass, and the angles where it starts and ends
    "thread_z": 0.0179 - PITCH / 2, "start": 128.0, "end": 692.0, "notch": 446.0,  # video
    # shortcut: one ridge height all round. The video gives full height at 200-320 deg, about 75 %
    # at 330-35 deg on the lower pass, and cannot tell at 35-76 deg; vary it if screwing looks off.
    "ridge": 0.0025, "flank": 0.0008,  # video: base width, and the width of each sloped side
}
LID = {
    "diameter": 0.0395,  # calipers
    "height": 0.0135,  # calipers
    "top_diameter": 0.0388,  # video: the closed end is slightly narrower
    "bore": 0.0357,  # video, 35.6-35.7 at the mouth; also the valley of the thread
    "crest": 0.0342,  # video, weak: ridge 0.70 +- 0.03 mm high
    "liner": 0.0109,  # video, 10.3-11: depth of the white liner, which stops on the jar's rim
    "edge": 0.0005,  # assumed
    "thread_z": 0.0046, "start": -315.0, "end": 443.0,  # video; only half of the inside was filmed
    "ridge": 0.0024, "flank": 0.001,  # video
}


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _ridge(d: dict, theta, z):
    """0 in the valley .. 1 on the crest, at angle theta (rad) and height z."""
    deg = np.degrees(theta) % 360.0
    out = np.zeros(np.broadcast(theta, z).shape)
    for turn in range(-2, 3):
        t = deg + 360.0 * turn
        env = _smooth((t - d["start"]) / 22.0) * _smooth((d["end"] - t) / 22.0)
        if "notch" in d:  # the ridge is cut for ~12 deg there
            env = env * (1.0 - _smooth((9.0 - np.abs(t - d["notch"])) / 5.0))
        out = np.maximum(out, env * _smooth((d["ridge"] / 2 - np.abs(z - d["thread_z"] - PITCH * t / 360.0)) / d["flank"]))
    return out


def jar_radius(theta, z):
    """Outer radius of the neck."""
    return JAR["neck"] / 2 + (JAR["crest"] - JAR["neck"]) / 2 * _ridge(JAR, theta, z)


def lid_radius(theta, z):
    """Inner radius of the lid."""
    return LID["bore"] / 2 - (LID["bore"] - LID["crest"]) / 2 * _ridge(LID, theta, z)


def lid_on_jar(turns: float) -> tuple[float, float]:
    """(z, yaw) of the lid in the jar frame, `turns` open from the liner touching the rim,
    with the lid's ridge midway between the jar's."""
    z = JAR["height"] - LID["liner"]
    yaw = 2 * np.pi * ((z + LID["thread_z"] - JAR["thread_z"]) / PITCH - 0.5)
    return z + PITCH * turns, yaw + 2 * np.pi * turns


def _corner(r, z, e, dr, dz, n=5):
    """Quarter round of radius e at the corner (r, z), from (r + dr e, z) to (r, z + dz e)."""
    a = np.linspace(0, np.pi / 2, n)
    return [(r + dr * e * (1 - np.sin(t)), z + dz * e * (1 - np.cos(t))) for t in a]


def _lathe(before, wall_z, wall_r, after, sections: int):
    """Closed mesh from a profile that starts and ends on the axis; `wall_r(theta, z)` is the
    one stretch that depends on the angle."""
    import trimesh

    th = np.linspace(0, 2 * np.pi, sections, endpoint=False)[:, None]
    b, a = np.array(before, float), np.array(after, float)
    one = np.ones_like(th)
    r = np.hstack([one * b[:, 0], wall_r(th, wall_z[None]), one * a[:, 0]])
    z = np.hstack([one * b[:, 1], one * wall_z, one * a[:, 1]])
    V = np.stack([r * np.cos(th), r * np.sin(th), z], -1)
    n, m = r.shape
    i, j = np.meshgrid(np.arange(n), np.arange(m - 1), indexing="ij")
    p, q = (i * m + j).ravel(), ((i + 1) % n * m + j).ravel()
    F = np.vstack([np.c_[p, q, q + 1], np.c_[p, q + 1, p + 1]])
    mesh = trimesh.Trimesh(V.reshape(-1, 3), F, process=True)  # merges the poles
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def jar_mesh(sections: int = 360, dz: float = 1.5e-4):
    R, H, s, e, b, f = JAR["diameter"] / 2, JAR["height"], JAR["shoulder"], JAR["edge"], JAR["bore"] / 2, JAR["floor"]
    n = JAR["neck"] / 2
    z = np.linspace(s, H - e, int((H - e - s) / dz))
    return _lathe([(0, 0)] + _corner(R, 0, e, -1, 1) + _corner(R, s, e, -1, -1)[::-1], z, jar_radius,
                  _corner(n, H, e, -1, -1)[-2::-1] + _corner(b, H, e, 1, -1) + [(b, f), (0, f)], sections)


def lid_mesh(sections: int = 360, dz: float = 1.5e-4):
    R, H, e, t, d = LID["diameter"] / 2, LID["height"], LID["edge"], LID["top_diameter"] / 2, LID["liner"]
    z = np.linspace(0, d, int(d / dz))[::-1]
    return _lathe([(0, d)], z, lid_radius, _corner(R, 0, e, -1, 1) + _corner(t, H, e, -1, -1)[::-1] + [(0, H)], sections)


def main() -> None:
    import argparse
    from pathlib import Path

    from . import paths

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.OUTPUTS / "screw_jar")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, m in (("jar", jar_mesh()), ("lid", lid_mesh())):
        for ext in ("obj", "stl"):
            m.export(out / f"{name}.{ext}")
        print(f"{name}: {np.round(m.extents * 1e3, 2)} mm, {m.volume * 1e6:.2f} cm3, watertight {m.is_watertight} -> {out / name}.obj/.stl")


if __name__ == "__main__":
    main()
