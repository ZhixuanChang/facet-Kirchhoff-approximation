import unittest
import numpy as np
from rf_benchmark import reference

class CapHarmonicTests(unittest.TestCase):
    def test_harmonic_cap_matches_direct_cap_integral(self):
        from rf_benchmark.reference_cap import cap_harmonic_transfer
        nodes=np.array([[[-.001,0,0]],[[.001,0,0]]])
        c={'geometry':{'radius_m':.001,'center_m':[0,0,.01]},'medium':{'c0_m_s':1500.,'rho0_kg_m3':1000.},'tx_nodes_m':nodes.tolist(),'rx_nodes_m':nodes.tolist(),'aperture_weights':[1.], 'source_weights':[1.,.5], 'frequencies_hz':[750000.]}
        np.testing.assert_allclose(cap_harmonic_transfer(c,16),reference.cap_s_cross(c,16),rtol=1e-10)
