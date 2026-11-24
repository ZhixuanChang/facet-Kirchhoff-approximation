"""Rational/chord lower orders with the independently anchored two-leg recurrence."""
import sys

import numpy as np

from bridge_common import case_pulse
from cyl_worker import finish
from tools.facet_v2_cylinder_side import alternate
from tools.facet_v2_ka_mesh import rotation
from tools.facet_v2_ka_mesh_clipped import resolved_response
from tools.facet_v2_validation.geometry import port_rule


def main(order):
    case, _, frequencies = case_pulse("cyl")
    world, aw = port_rule(case, (2, 2))
    ports = (world - [0., 0., .012]) @ rotation()
    parts = {n: np.zeros((32, 32, len(frequencies)), complex) for n in ("side", "cap")}
    for t, aperture in enumerate(ports):
        for name, nodes in alternate(case.radius, aperture, aw, order).items():
            parts[name][t] = resolved_response(nodes, ports, aw, frequencies)
    finish("cross", order, **parts)


if __name__ == "__main__":
    main(int(sys.argv[1]))
