"""CPU adapter controls; production parity controls run in the muss environment."""
import importlib.util
from pathlib import Path
import sys
import unittest
import os
import tempfile
import numpy as np

RUNNER = Path(__file__).resolve().parents[1] / 'muss-benchmark/run_muss_sphere_rf.py'
spec = importlib.util.spec_from_file_location('ka_runner', RUNNER)
ka = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ka)


class KaObservationTests(unittest.TestCase):
    def test_unsupported_geometry_is_rejected_before_backend_import(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from rf_benchmark.contract import build_contract, contract_digest
        c = build_contract()
        c['geometry']['boundary'] = 'soft'
        c['case_sha256'] = contract_digest(c)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'rigid sphere'):
                ka.worker(0, Path(tmp), contract=c, settings={})

    def test_failure_receipt_preserves_exception(self):
        from unittest.mock import patch
        import json
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(ka, 'matched_worker', side_effect=RuntimeError('budget diagnostic')):
                with self.assertRaisesRegex(RuntimeError, 'budget diagnostic'):
                    ka.worker(0, Path(tmp), contract={'case_sha256': 'abc'}, settings={})
            result = json.loads((Path(tmp)/'result.json').read_text())
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['exception_type'], 'RuntimeError')
        self.assertIn('budget diagnostic', result['traceback'])

    @unittest.skipUnless(os.environ.get('KA_SMOKE_DIR'), 'archived numerical smoke required')
    def test_production_complex_phase_and_source_units(self):
        from unittest.mock import patch
        ka.muss_imports()
        from facet_v2_validation import reference
        from facet_v2_validation.contracts import qualification_case, Discretization
        from facet_v2_validation.geometry import target_mesh, triangle_rule
        case = qualification_case()
        vertices, faces = target_mesh(case, 0)
        raw = np.load(Path(os.environ['KA_SMOKE_DIR'])/'response.npz')
        indices = [0, 63, 148]
        frequencies = raw['frequencies'][indices]
        with patch.object(reference, 'surface_rule',
                lambda case, order: triangle_rule(vertices[faces], order)):
            _, expected = reference.coherent_ka_transfer(case,
                Discretization(surface_order=16, frequency_block=3), frequencies)
        actual = raw['H_sc'][:, indices]
        relative = np.linalg.norm(actual-expected)/np.linalg.norm(expected)
        print('literal mesh complex S normalization relative error:', relative)
        print('per-frequency error:', np.linalg.norm(actual-expected, axis=0)/np.linalg.norm(expected, axis=0))
        self.assertLess(relative, 1e-5)
        self.assertEqual(raw['H_sc'].shape, (32, 149))
        self.assertEqual(raw['D_sc'].shape, (32, 256))
        self.assertTrue(np.isfinite(raw['H_sc']).all())
        self.assertTrue(np.isfinite(raw['D_sc']).all())
        import json
        receipt = json.loads((Path(os.environ['KA_SMOKE_DIR'])/'result.json').read_text())
        stages = receipt['stages']
        self.assertAlmostEqual(receipt['rf_seconds'], sum(stages[key] for key in
            ('preparation_seconds', 'response_seconds', 'synthesis_seconds')), places=9)
        self.assertEqual(receipt['executed_components'], ['background', 'surface', 'fringe'])
        np.testing.assert_array_equal(raw['H_sc'], raw['mechanism_H'][1])

    @unittest.skipUnless(os.environ.get('MUSS_ROOT'), 'production muss environment required')
    def test_pinned_ports_and_pulse_parity(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        ka.muss_imports()
        from rf_benchmark.contract import build_contract
        from facet_v2_validation.contracts import qualification_case
        from facet_v2_validation.geometry import port_rule
        from facet_v2_validation.rf import make_pulse
        from muss.sim._layered_facet_integral import aperture_rule
        from muss.sim.layered_facet_v2 import Ports
        case = qualification_case()
        for order in ((2, 4), (4, 8)):
            c = build_contract(aperture_order=order)
            ka.validate_native_ports(c, *port_rule(case, order))
            ka.validate_native_ports(c, *aperture_rule(Ports(c['array']['centers_m'],
                c['array']['width_m'], c['array']['height_m']), order))
        pulse = make_pulse(case)
        np.testing.assert_allclose(c['pulse_spectrum_real'], pulse['spectrum'].real, rtol=0, atol=1e-13)
        np.testing.assert_allclose(c['pulse_spectrum_imag'], pulse['spectrum'].imag, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(c['frequencies_hz'], pulse['frequencies'][pulse['active_bins']])

    def test_surface_component_is_selected_by_label(self):
        data = np.stack([np.full((32, 3), v) for v in (7+3j, 2-5j, -4+9j)])
        np.testing.assert_array_equal(ka.surface_component(data, ('fringe', 'surface', 'background')), 2-5j)
        with self.assertRaises(ValueError):
            ka.surface_component(data, ('background', 'unknown', 'fringe'))

    def test_phase_normalization_matches_reference(self):
        response = np.zeros((3, 1, 2, 32, 3), complex)
        response[1, 0, 0] = 2+3j
        response[1, 0, 1] = -1+4j
        actual = ka.coherent_response(response, np.array([.25, .75]))
        np.testing.assert_array_equal(actual[1], .25*(2+3j)+.75*(-1+4j))

    def test_native_ports_match_contract(self):
        points = np.arange(24.).reshape(1, 8, 3)
        contract = dict(tx_nodes_m=points.tolist(), rx_nodes_m=points.tolist(), aperture_weights=[.125]*8)
        ka.validate_native_ports(contract, points, np.full(8, .125))
        with self.assertRaises(ValueError):
            ka.validate_native_ports(contract, points+.001, np.full(8, .125))


if __name__ == '__main__':
    unittest.main()
