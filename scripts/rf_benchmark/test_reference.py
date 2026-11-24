import unittest
import numpy as np
from rf_benchmark import reference

class ReferenceTests(unittest.TestCase):
    def test_modal_matches_independent_point_legendre(self):
        nodes=np.array([[[-.001,0,0]],[[.001,0,0]]])
        c={'geometry':{'radius_m':.001,'center_m':[0,0,.01]},'medium':{'c0_m_s':1500.,'rho0_kg_m3':1000.},'tx_nodes_m':nodes.tolist(),'rx_nodes_m':nodes.tolist(),'aperture_weights':[1.], 'source_weights':[1.,.5], 'frequencies_hz':[750000.]}
        h=reference.modal_transfer(c)
        cross=reference.legendre_transfer(c)
        np.testing.assert_allclose(h,cross,rtol=1e-11,atol=1e-8)
    def test_s_reciprocal_matches_separate_oriented_integral(self):
        nodes=np.array([[[-.001,0,0]],[[.001,0,0]]])
        c={'geometry':{'radius_m':.001,'center_m':[0,0,.01]},'medium':{'c0_m_s':1500.,'rho0_kg_m3':1000.},'tx_nodes_m':nodes.tolist(),'rx_nodes_m':nodes.tolist(),'aperture_weights':[1.], 'source_weights':[1.,.5], 'frequencies_hz':[750000.]}
        a=reference.smooth_s_transfer(c,24)
        b=reference.oriented_s_cross(c,24)
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-8)

class VisibleCapTests(unittest.TestCase):
    def test_cap_integral_converges_without_global_illumination_mask(self):
        nodes=np.array([[[-.001,0,0]],[[.001,0,0]]])
        c={'geometry':{'radius_m':.001,'center_m':[0,0,.01]},'medium':{'c0_m_s':1500.,'rho0_kg_m3':1000.},'tx_nodes_m':nodes.tolist(),'rx_nodes_m':nodes.tolist(),'aperture_weights':[1.], 'source_weights':[1.,.5], 'frequencies_hz':[750000.]}
        cap=reference.cap_s_cross(c,16)
        np.testing.assert_allclose(cap,reference.cap_s_cross(c,24),rtol=1e-10)
        self.assertLess(reference.error_metrics(reference.smooth_s_transfer(c,128),cap)['max_channel_relative_l2'],.001)

class ProvenanceTests(unittest.TestCase):
    def test_run_archives_exact_source_before_numerics(self):
        import tempfile,hashlib,json
        from pathlib import Path
        from rf_benchmark.contract import build_contract
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'run'
            receipt=reference.run(build_contract(),output)
            self.assertTrue((output/'source.py').exists())
            self.assertEqual(receipt['source_sha256'],hashlib.sha256((output/'source.py').read_bytes()).hexdigest())

if __name__=='__main__': unittest.main()
