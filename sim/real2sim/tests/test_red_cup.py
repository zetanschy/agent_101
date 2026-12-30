"""The party cup: the measured sizes, a closed mesh, and an inside the cap fits in."""

import numpy as np

from real2sim import red_cup as rc


def test_the_mesh_has_the_measured_sizes():
    m = rc.cup_mesh()
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    np.testing.assert_allclose(m.extents, [0.0685, 0.0685, 0.0905], atol=3e-5)
    foot = m.vertices[m.vertices[:, 2] < 1e-9]
    assert abs(2 * np.hypot(foot[:, 0], foot[:, 1]).max() - 0.042) < 1e-5
    assert abs(2 * rc.outer_radius(0.0905 - 0.0015 - 0.008) - 0.063) < 2e-4  # the calipers' 63, 8 mm under the lip


def test_it_is_open_and_hollow():
    m = rc.cup_mesh()
    r = np.hypot(m.vertices[:, 0], m.vertices[:, 1])
    inside = m.vertices[(r < rc.CUP["foot_diameter"] / 2 - 2e-3)]
    assert inside[:, 2].max() <= rc.CUP["floor"] + 1e-9  # nothing above the floor near the axis: an open mouth
    wall = m.volume / (np.pi * 0.0535 * 0.0905 + np.pi * 0.021**2)  # over its middle surface and floor
    assert 0.9e-3 < wall < 1.2e-3
