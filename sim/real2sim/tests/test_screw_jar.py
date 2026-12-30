"""The jar and its lid: caliper sizes, closed meshes, and a thread that works."""

import numpy as np

from real2sim import screw_jar as sj

TH = np.radians(np.arange(0, 360, 2.0))[:, None]


def gap(z_lid, yaw):
    """Smallest lid - neck radial clearance (m) with the lid's mouth at z_lid, turned by yaw."""
    z = np.arange(max(z_lid, sj.JAR["shoulder"]), min(z_lid + sj.LID["liner"], sj.JAR["height"]), 1e-4)[None]
    return float((sj.lid_radius(TH - yaw, z - z_lid) - sj.jar_radius(TH, z)).min()) if z.size else np.inf


def test_meshes_have_the_caliper_sizes():
    for m, d in ((sj.jar_mesh(), sj.JAR), (sj.lid_mesh(), sj.LID)):
        assert m.is_watertight and m.is_winding_consistent
        np.testing.assert_allclose(m.extents, [d["diameter"], d["diameter"], d["height"]], atol=2e-5)


def test_the_lid_screws_on_and_holds():
    closed, _ = sj.lid_on_jar(0.0)
    assert closed > sj.JAR["shoulder"]  # the liner reaches the rim before the skirt reaches the shoulder
    for turns in np.arange(0.0, 3.0, 0.05):
        assert gap(*sj.lid_on_jar(turns)) > 1e-4, turns
    z, yaw = sj.lid_on_jar(0.0)
    assert gap(z + sj.PITCH / 2, yaw) < -3e-4  # pulled straight up, the ridges block it
    assert gap(z + sj.PITCH / 4, yaw - np.pi / 2) < -3e-4  # so does lifting while turning the wrong way
