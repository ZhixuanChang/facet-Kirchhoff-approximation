"""Breaks caught: amplitude/phase loss, wrong aperture, stale identity."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rf_benchmark import contract as api


class ContractTests(unittest.TestCase):
    def test_ports_match_pinned_rule(self):
        c = api.build_contract()
        nodes, weights = api.port_nodes(c)
        self.assertEqual(nodes.shape, (32, 8, 3))
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertAlmostEqual(nodes[0, 0, 0], -.0093-.0002/np.sqrt(3))
        np.testing.assert_allclose(np.einsum('eqd,q->ed', nodes, weights),
                                   c['array']['centers_m'], atol=1e-18)
        # Rectangular normalized second moments, exact under this Gauss rule.
        offsets = nodes[0] - c['array']['centers_m'][0]
        self.assertAlmostEqual(weights @ offsets[:, 0]**2, .0004**2/12)
        self.assertAlmostEqual(weights @ offsets[:, 1]**2, .0008**2/12)

    def test_uniform_receive_field_preserves_amplitude(self):
        c = api.build_contract()
        got = api.receive_average(np.full((32, 8, 3), 1+2j), c['aperture_weights'])
        np.testing.assert_allclose(got, np.full((32, 3), 1+2j))

    def test_fft_phase_and_shape(self):
        c = api.build_contract()
        c['pulse_spectrum_real'] = [0.]*257
        c['pulse_spectrum_imag'] = [0.]*257
        c['pulse_spectrum_real'][1] = 1.
        h = np.zeros((32, 149), complex)
        h[:, 0] = 1+2j
        got = api.synthesize_scattered(h, c)
        theta = 2*np.pi*np.arange(256)/512
        expected = (2/512)*(np.cos(theta)+2*np.sin(theta))
        self.assertEqual(got.shape, (32, 256))
        np.testing.assert_allclose(got, np.tile(expected, (32, 1)), atol=1e-17)

    def test_observation_changes_case_identity(self):
        a = api.build_contract()
        for b in [api.build_contract(aperture_order=(4, 8)),
                  api.build_contract({'ka': 2}),
                  api.build_contract({'center_m': [.001, 0, .012]})]:
            self.assertNotEqual(api.contract_digest(a), api.contract_digest(b))
        b = copy.deepcopy(a)
        b['source_normalization'] = 'exp(ikr)/r'
        self.assertNotEqual(api.contract_digest(a), api.contract_digest(b))
        self.assertNotEqual(api.settings_digest({'mesh_level': 1}),
                            api.settings_digest({'mesh_level': 2}))

    def test_contract_roundtrip_and_tamper_rejection(self):
        c = api.build_contract()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'case.json'
            p.write_text(json.dumps(c), encoding='utf-8')
            self.assertEqual(api.load_contract(p), c)
            c['tx_nodes_m'][0][0][0] += .0001
            p.write_text(json.dumps(c), encoding='utf-8')
            with self.assertRaises(ValueError):
                api.load_contract(p)

    def test_frozen_record_complete_and_radius(self):
        c = api.build_contract()
        np.testing.assert_array_equal(c['active_bins'], np.arange(1,150))
        self.assertAlmostEqual(c['geometry']['radius_m'], .001591549430918953)
        self.assertEqual(c['frequencies_hz'][-1], 1746093.75)
        self.assertEqual(len(c['time_s']), 256)
        api.validate_contract(c)

    def test_nonfinite_or_incomplete_responses_rejected(self):
        c = api.build_contract()
        for h in [np.zeros((32,148)), np.full((32,149), np.nan)]:
            with self.assertRaises(ValueError):
                api.synthesize_scattered(h,c)

    def test_invalid_geometry_and_unknown_options_rejected(self):
        for case in [{'ka': -1}, {'center_m': [0,0,0]}, {'mesh_level': 3}]:
            with self.assertRaises(ValueError):
                api.build_contract(case)


if __name__ == '__main__':
    unittest.main()
