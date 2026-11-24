import unittest
from rf_benchmark import reference_campaign as campaign

class QualificationTests(unittest.TestCase):
    def test_missing_check_cannot_qualify(self):
        with self.assertRaisesRegex(ValueError,'Missing'):
            campaign.qualify_checks('case',{},['tail','cross'])
    def test_mismatched_case_cannot_qualify(self):
        checks={'cross':{'case_sha256':'other','H':{'global_relative_l2':0.,'max_channel_relative_l2':0.},'D':{'global_relative_l2':0.,'max_channel_relative_l2':0.}}}
        with self.assertRaisesRegex(ValueError,'identity'):
            campaign.qualify_checks('case',checks,['cross'])
    def test_failed_budget_is_preserved(self):
        checks={'cross':{'case_sha256':'case','H':{'global_relative_l2':.0001,'max_channel_relative_l2':.0006},'D':{'global_relative_l2':0.,'max_channel_relative_l2':0.}}}
        result=campaign.qualify_checks('case',checks,['cross'])
        self.assertFalse(result['qualified'])
        self.assertEqual(result['uncertainty']['H'],.0006)
    def test_identity_hash_excludes_only_itself(self):
        checks={'cross':{'case_sha256':'case','H':{'global_relative_l2':.0001,'max_channel_relative_l2':.0002},'D':{'global_relative_l2':0.,'max_channel_relative_l2':0.}}}
        result=campaign.qualify_checks('case',checks,['cross'])
        self.assertTrue(result['qualified'])
        self.assertEqual(result['reference_sha256'],campaign.digest({k:v for k,v in result.items() if k!='reference_sha256'}))
        changed=dict(result,case_sha256='changed')
        self.assertNotEqual(changed['reference_sha256'],campaign.digest({k:v for k,v in changed.items() if k!='reference_sha256'}))

class ReplayIntegrityTests(unittest.TestCase):
    def test_plan_freezes_sources_and_rejects_removed_required_cross(self):
        import json,tempfile
        from pathlib import Path
        from rf_benchmark.contract import build_contract
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);contract=base/'case.json';contract.write_text(json.dumps(build_contract(aperture_order=(4,8))))
            recipe=campaign.prepare(contract,base/'replay')
            self.assertTrue((base/'replay/source/rf_benchmark/reference.py').exists())
            recipe['pairs']['S'].pop('independent_global128')
            with self.assertRaisesRegex(ValueError,'recipe'):
                campaign.qualify(base/'replay',recipe)
    def test_qualify_only_rejects_missing_numeric_artifact(self):
        import json,tempfile
        from pathlib import Path
        from rf_benchmark.contract import build_contract
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);contract=base/'case.json';contract.write_text(json.dumps(build_contract(aperture_order=(4,8))))
            recipe=campaign.prepare(contract,base/'replay')
            with self.assertRaisesRegex(ValueError,'Missing completed artifact'):
                campaign.qualify(base/'replay',json.loads(json.dumps(recipe)))

class CanonicalPortabilityTests(unittest.TestCase):
    def test_prepare_preserves_one_ulp_canonical_pulse_when_refining_only_aperture(self):
        import copy,json,tempfile
        from pathlib import Path
        import numpy as np
        from rf_benchmark.contract import build_contract,contract_digest,validate_contract
        canonical=build_contract(aperture_order=(4,8))
        canonical['pulse_spectrum_real'][64]=float(np.nextafter(canonical['pulse_spectrum_real'][64],np.inf))
        canonical['case_sha256']=contract_digest(canonical)
        validate_contract(canonical)
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary);source=base/'case.json';source.write_text(json.dumps(canonical))
            recipe=campaign.prepare(source,base/'replay')
            common=json.loads((base/'replay/contract-4x8.json').read_text())
            refined=json.loads((base/'replay/contract-8x16.json').read_text())
            self.assertEqual(common,canonical)
            self.assertEqual(recipe['case_sha256'],canonical['case_sha256'])
            self.assertEqual(refined['array']['aperture_order'],[8,16])
            self.assertEqual(np.asarray(refined['tx_nodes_m']).shape,(32,128,3))
            self.assertEqual(refined['rx_nodes_m'],refined['tx_nodes_m'])
            def unchanged_fields(value):
                result=copy.deepcopy(value)
                for field in ['tx_nodes_m','rx_nodes_m','aperture_weights','case_sha256']:result.pop(field)
                result['array'].pop('aperture_order')
                return result
            self.assertEqual(unchanged_fields(refined),unchanged_fields(canonical))
            self.assertEqual(refined['case_sha256'],contract_digest(refined))
