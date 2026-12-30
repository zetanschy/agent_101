"""The red plastic party cup of the cap-to-cup task: a tapered cup, no handle.

Reconstructed on 2026-12-30 from one phone video (464x832, 55 camera poses from the table and
the room, outline fitted to 0.2 px) and the operator's measurements. The measurements set the
size; the video gives the proportions. CUP says where each number comes from.

The frame is the mug's (objects.py): origin at the centre of the bottom, +z up. In the sim it
IS the mug: body "mug", the same status and success test. dims() has the shape of the scene's
objects.mug, with "cup" in the place of "handle"; layouts.scene_with_layout swaps it in.

CONTACT is the mug's floor disk and ring of wall boxes, leaning with the taper
(mujoco/model.py _mug_collision). shortcut: the lip's 1.8 mm overhang and the rings are only
drawn; add them if a finger ever has to catch the lip.

    python -m real2sim.red_cup [--out DIR]      # cup.obj/.stl, metres
"""

from __future__ import annotations

import numpy as np

from .objects import _revolve

CUP = {
    "height": 0.0905,  # measured
    "lip_diameter": 0.0685,  # measured: outside of the white ring
    # The red wall right under the lip. Video: 0.949 of the lip, so 65.0. The measured 63 is
    # the wall 8 mm lower, where calipers reach past the lip; the video rules it out at the top.
    "top_diameter": 0.0650,
    "foot_diameter": 0.0420,  # measured: the bottom, on the table
    "foot_edge": (0.0434, 0.0015),  # video: (diameter, height) where the rounded foot meets the wall
    "lip_height": 0.0015,  # video, 1.3-1.5
    "wall": 0.001,  # the operator's guess, not measured
    "floor": 0.001,  # as the wall. Video: the inside floor is at the table's level within 3 mm
    # seven thin rings around the wall, seen outside and inside: lowest, spacing, height, half width
    "rings": (0.0373, 0.0042, 7), "ring_height": 0.00045, "ring_half_width": 0.0008,  # video; width assumed
    "mass": 0.005,  # ASSUMED: a thin polystyrene cup of this size. It decides how easily it tips: weigh it
}
RED, WHITE = (0.64, 0.13, 0.09, 1.0), (0.90, 0.90, 0.90, 1.0)  # red from the frames; white assumed


def dims() -> dict:
    """The cup as the scene's objects.mug. outer_diameter is the wall's under the lip, so
    that minus the wall is the opening, as for the mug."""
    return {"source": "measured + video (real2sim/red_cup.py); mass and wall assumed", "outer_diameter": CUP["top_diameter"],
            "height": CUP["height"], "wall": CUP["wall"], "floor": CUP["floor"], "mass": CUP["mass"], "cup": dict(CUP)}


def outer_radius(z):
    """Outside radius of the red wall at height z (m), rings included, lip not."""
    c = CUP
    z = np.asarray(z, dtype=float)
    zt = c["height"] - c["lip_height"]
    r = np.interp(z, [0.0, c["foot_edge"][1], zt], [c["foot_diameter"] / 2, c["foot_edge"][0] / 2, c["top_diameter"] / 2])
    z0, dz, n = c["rings"]
    for k in range(n):
        u = np.clip(np.abs(z - z0 - k * dz) / c["ring_half_width"], 0.0, 1.0)
        r = r + c["ring_height"] * 0.5 * (1.0 + np.cos(np.pi * u))
    return r


def _profiles():
    """(outer wall, lip, inner wall) as (r, z) points: from the bottom's edge, up, over and down to the floor."""
    H, w, f, rl, lh = CUP["height"], CUP["wall"], CUP["floor"], CUP["lip_diameter"] / 2, CUP["lip_height"]
    zt, e = H - lh, 0.0004
    z0, dz, n = CUP["rings"]  # the wall is straight between the rings: only they need more rows
    rings = (z0 + dz * np.arange(n)[:, None] + CUP["ring_half_width"] * np.linspace(-1, 1, 9)).ravel()
    zo, zi = np.r_[0.0, CUP["foot_edge"][1], rings, zt], np.r_[f, CUP["foot_edge"][1], rings, zt][::-1]
    ri = outer_radius(zi) - w
    lip = [(rl - e, zt), (rl, zt + e), (rl, H - e), (rl - e, H), (ri[0] + e, H), (ri[0], H - e)]
    return list(zip(outer_radius(zo), zo)), lip, list(zip(ri, zi))


def cup_parts(sections: int = 180) -> dict:
    """{'body': the red outside, 'liner': the white inside and lip}: two closed shells that meet
    in the middle of the wall, for renderers with one colour per mesh."""
    out, lip, inn = _profiles()
    w, f = CUP["wall"], CUP["floor"]
    mid = [(r + w / 2, z) for r, z in inn[:-1]] + [(inn[-1][0] + w / 2, f / 2), (0, f / 2)]  # down the middle
    return {"body": _revolve([(0, 0), *out, *mid, (0, 0)], sections),
            "liner": _revolve([*mid[::-1], *lip, *inn, (0, f), (0, f / 2)], sections)}


def cup_mesh(sections: int = 180):
    """One closed mesh; faces are red outside and white inside and on the lip."""
    out, lip, inn = _profiles()
    w, f, zt = CUP["wall"], CUP["floor"], CUP["height"] - CUP["lip_height"]
    m = _revolve([(0, 0), *out, *lip, *inn, (0, f), (0, 0)], sections)
    c = m.triangles_center
    red = (c[:, 2] < zt - 1e-6) & (np.hypot(c[:, 0], c[:, 1]) > outer_radius(c[:, 2]) - w / 2) | (c[:, 2] < f / 2)
    m.visual.face_colors = (np.where(red[:, None], RED, WHITE) * 255).astype(np.uint8)
    return m


def main() -> None:
    import argparse
    from pathlib import Path

    from . import paths

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=paths.OUTPUTS / "red_cup")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    m = cup_mesh()
    for ext in ("obj", "stl"):
        m.export(out / f"cup.{ext}")
    print(f"cup: {np.round(m.extents * 1e3, 2)} mm, {m.volume * 1e6:.2f} cm3, watertight {m.is_watertight} -> {out}/cup.obj/.stl")


if __name__ == "__main__":
    main()
