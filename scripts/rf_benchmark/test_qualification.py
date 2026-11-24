"""Admission failures must not be hidden by RF weighting or coarse meshes."""
import copy
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rf_benchmark import qualification as q


def reference():
    return dict(H_sc=np.ones((32,149),complex), D_sc=np.ones((32,256)),
                case_sha256='case', reference_sha256='ref', qualified=True,
                uncertainty={'H':0.,'D':0.})


def candidate():
    return dict(H_sc=np.ones((32,149),complex), D_sc=np.ones((32,256)),
                case_sha256='case',settings_sha256='settings',backend='dense64',
                numerical_control_qualified=True, rf_seconds=10.)


class QualificationTests(unittest.TestCase):
    def test_spectrum_failure_blocks_rf_only_pass(self):
        x=candidate(); x['H_sc']*=1.02
        self.assertFalse(q.grade(x,reference(),{'global':.01,'per_channel':.02})['common_qualified'])

    def test_all_channels_and_zero_reference(self):
        x,y=candidate(),reference()
        y['H_sc'][-1]*=1e-8; x['H_sc'][-1]=2e-8
        self.assertFalse(q.grade(x,y,{'global':.1,'per_channel':.2})['common_qualified'])
        y=reference(); x=candidate(); y['D_sc'][0]=0; x['D_sc'][0]=1e-9
        self.assertFalse(q.grade(x,y,{'global':.1,'per_channel':.2})['common_qualified'])
        self.assertTrue(q.grade(x,y,{'global':.1,'per_channel':.2,'zero_absolute_rms':1e-8})['common_qualified'])

    def test_bem_10_percent_candidate_is_eligible(self):
        x=candidate(); x['H_sc']*=1.03; x['D_sc']*=1.03
        x['H_sc'][-1]=1.06; x['D_sc'][-1]=1.06
        self.assertTrue(q.grade(x,reference(),{'global':.1,'per_channel':.2})['common_qualified'])

    def test_mesh_model_diagnostics_do_not_override_common_gate(self):
        x=candidate(); x.update(backend='cuda_cpp',same_operator_control_qualified=True)
        x['H_sc']*=1.09; x['D_sc']*=1.09
        s=reference(); s['H_sc']*=1.12; s['D_sc']*=1.12; s['reference_sha256']='S'
        result=q.grade(x,reference(),{'global':.1,'per_channel':.2},s)
        self.assertTrue(result['common_qualified'])
        self.assertFalse(result['same_operator_qualified'])
        self.assertFalse(result['paper_qualified'])

    def test_reference_uncertainty_defers_boundary_case(self):
        x,y=candidate(),reference(); x['H_sc']*=1.0995; y['uncertainty']['H']=.001
        result=q.grade(x,y,{'global':.1,'per_channel':.2})
        self.assertEqual(result['status'],'reference_refinement_required')

    def test_unqualified_reference_or_numerics_blocks_admission(self):
        x,y=candidate(),reference(); y['qualified']=False
        self.assertEqual(q.grade(x,y,{'global':.1,'per_channel':.2})['status'],'reference_unqualified')
        y['qualified']=True; x['numerical_control_qualified']=False
        self.assertEqual(q.grade(x,y,{'global':.1,'per_channel':.2})['status'],'numerical_unqualified')

    def test_case_mismatch_and_incomplete_shapes_rejected(self):
        x=candidate(); x['case_sha256']='other'
        with self.assertRaises(ValueError): q.grade(x,reference(),{'global':.1,'per_channel':.2})
        x=candidate(); x['H_sc']=np.zeros((32,148))
        with self.assertRaises(ValueError): q.grade(x,reference(),{'global':.1,'per_channel':.2})

    def test_selection_uses_frozen_policy_and_marks_subset(self):
        records=[dict(config_id='fast',backend='cuda_cpp',rf_seconds=1.,common_qualified=True,paper_qualified=False),
                 dict(config_id='paper',backend='cuda_cpp',rf_seconds=2.,common_qualified=True,paper_qualified=True),
                 dict(config_id='fail',backend='dense64',rf_seconds=.1,common_qualified=False,paper_qualified=False)]
        self.assertEqual(q.select_configurations(records,{'subset':'common'})[0]['config_id'],'fast')
        self.assertEqual(q.select_configurations(records,{'subset':'paper'})[0]['config_id'],'paper')


if __name__=='__main__': unittest.main()
