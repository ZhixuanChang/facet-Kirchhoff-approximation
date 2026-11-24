"""Explicit finite-path three-dimensional scalar layered facet simulation.

The versioned relative-area model is not calibrated pressure and does not
qualify or enable the unavailable physical_rigid acoustic model.
"""
from ._layered_facet_scene import Layer, Interface, Medium, Ports, Target, Event, Path, Scene

from ._layered_facet_rays import trace_layered_paths

from ._layered_facet_plan import Record, Policy, Firing, prepare_layered_facet

from ._layered_facet_plan import estimate_layered_workspace
