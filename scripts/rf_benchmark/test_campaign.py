import copy
import json
from pathlib import Path
import sys
import unittest
import tempfile
from unittest import mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rf_benchmark import campaign as c
from rf_benchmark.contract import settings_digest


class CampaignTests(unittest.TestCase):
    def selection(self):
        v=dict(case_sha256='case',reference_sha256='ref',target={'global':.1,'per_channel':.2},
               subset='common',configurations=[])
        for backend in ('cuda_cpp','dense64'):
            settings={'mesh_level':0,'backend':backend}
            identity={k:{'value':backend if k in ('source','build') else 'shared'}
                      for k in ('host','policy','source','build')}
            identity.update({k+'_sha256':settings_digest(identity[k]) for k in tuple(identity)})
            v['configurations'].append(dict(config_id=backend,backend=backend,settings=settings,
                settings_sha256=settings_digest(settings),common_qualified=True,paper_qualified=False,
                case_sha256='case',reference_sha256='ref',target=v['target'],execution_identity=identity))
        return c.seal_selection(v)

    def test_time_requires_frozen_qualified_selection(self):
        s=self.selection();self.assertIs(c.validate_selection(s,'case','ref'),s)
        s['configurations'][0]['common_qualified']=False
        s=c.seal_selection(s)
        with self.assertRaises(ValueError):c.validate_selection(s,'case','ref')

    def test_case_reference_hash_mismatch_blocks_timing(self):
        for case,ref in [('wrong','ref'),('case','wrong')]:
            with self.assertRaises(ValueError):c.validate_selection(self.selection(),case,ref)

    def test_mutated_settings_cannot_reuse_selection(self):
        s=self.selection();s['configurations'][0]['settings']['mesh_level']=2
        with self.assertRaises(ValueError):c.validate_selection(s,'case','ref')
        s=c.seal_selection(s)
        with self.assertRaises(ValueError):c.validate_selection(s,'case','ref')

    def test_same_geometry_control_rejects_mesh_change(self):
        a={'backend':'cuda_cpp','mesh_level':0,'triangle_order':12}
        b={'backend':'cuda_cpp','mesh_level':1,'triangle_order':24}
        with self.assertRaises(ValueError):c.check_control_settings(a,b)
        b['mesh_level']=0
        c.check_control_settings(a,b)

    def test_orphan_method_cannot_start_formal_timing(self):
        for backend in ('cuda_cpp','dense64'):
            s=self.selection();s['configurations']=[r for r in s['configurations'] if r['backend']==backend]
            with self.assertRaises(ValueError):c.validate_selection(c.seal_selection(s),'case','ref')

    def test_paper_subset_and_config_case_are_enforced(self):
        s=self.selection();s['subset']='paper'
        with self.assertRaises(ValueError):c.validate_selection(c.seal_selection(s),'case','ref')
        s=self.selection();s['configurations'][1]['case_sha256']='other'
        with self.assertRaises(ValueError):c.validate_selection(c.seal_selection(s),'case','ref')

    def test_selection_requires_shared_host_and_policy(self):
        for key in ('host','policy'):
            s=self.selection();identity=s['configurations'][1]['execution_identity']
            identity[key]={'value':'other'};identity[key+'_sha256']=settings_digest(identity[key])
            with self.assertRaises(ValueError):c.validate_selection(c.seal_selection(s),'case','ref')
        s=self.selection();s['configurations'][0].pop('execution_identity')
        with self.assertRaises(ValueError):c.validate_selection(c.seal_selection(s),'case','ref')

    def write_run(self,path,scale,*,control=False,reference=False,zero=False):
        from rf_benchmark.supervisor import file_sha
        path.mkdir();h=np.full((32,149),scale,complex);d=np.full((32,256),scale)
        if zero:h[0]=0;d[0]=0
        np.savez(path/'response.npz',H_sc=h,D_sc=d)
        settings=dict(backend='dense64',mesh_level=3,gmres_tol=1e-5 if control else 1e-4)
        result=dict(status='completed',case_sha256='case',response_sha256=file_sha(path/'response.npz'),
                    settings=settings,settings_sha256=settings_digest(settings),backend='dense64',rf_seconds=1.)
        (path/'result.json').write_text(json.dumps(result))
        if reference:
            q=dict(qualified=True,case_sha256='case',response_sha256=result['response_sha256'],
                   uncertainty={'H':0.,'D':0.})
            q['reference_sha256']=settings_digest(q)
            (path/'qualification.json').write_text(json.dumps(q))

    def test_control_change_reserves_actual_target_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.write_run(root/'candidate',1.099)
            self.write_run(root/'control',1.109,control=True)
            self.write_run(root/'reference',1.,reference=True)
            got=c.qualify_directory(root/'candidate',root/'reference',{'global':.1,'per_channel':.2},
                                    control_dir=root/'control')
            self.assertTrue(got['numerical_control_qualified'])
            self.assertFalse(got['common_qualified'])
            self.assertEqual(got['status'],'control_refinement_required')

    def test_stable_interior_and_explicit_zero_rule_remain_eligible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.write_run(root/'candidate',1.04,zero=True)
            self.write_run(root/'control',1.041,control=True,zero=True)
            self.write_run(root/'reference',1.,reference=True,zero=True)
            got=c.qualify_directory(root/'candidate',root/'reference',
                {'global':.1,'per_channel':.2,'zero_absolute_rms':1e-12},control_dir=root/'control')
            self.assertTrue(got['common_qualified'])

    def test_control_margin_protects_individual_weak_channel(self):
        ref=dict(H_sc=np.ones((32,149),complex),D_sc=np.ones((32,256)),uncertainty={})
        candidate=copy.deepcopy(ref);control=copy.deepcopy(ref)
        for kind in ('H','D'):
            ref[kind+'_sc'][0]*=1e-6
            candidate[kind+'_sc'][0]=1.199e-6
            control[kind+'_sc'][0]=1.209e-6
        self.assertFalse(c.control_margin(candidate,control,ref,{'global':.1,'per_channel':.2})['qualified'])

    def test_frozen_pilot_and_control_files_cannot_be_substituted(self):
        from rf_benchmark.supervisor import file_sha
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'candidate';ctrl=root/'control'
            self.write_run(p,1.04);self.write_run(ctrl,1.041,control=True)
            value=json.loads((p/'result.json').read_text())
            value['execution_identity']=self.selection()['configurations'][1]['execution_identity']
            (p/'result.json').write_text(json.dumps(value))
            config=dict(value,pilot_directory=str(p),result_sha256=file_sha(p/'result.json'),
                control_directory=str(ctrl),control_result_sha256=file_sha(ctrl/'result.json'),
                control_response_sha256=file_sha(ctrl/'response.npz'))
            self.assertEqual(c.validate_pilot(config)['response_sha256'],value['response_sha256'])
            config['response_sha256']='wrong'
            with self.assertRaises(ValueError):c.validate_pilot(config)
            config['response_sha256']=value['response_sha256']
            config['control_result_sha256']='wrong'
            with self.assertRaises(ValueError):c.validate_pilot(config)

    def test_formal_repeats_regrade_same_operator_and_bind_execution(self):
        from rf_benchmark.supervisor import file_sha
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ref=root/'reference';self.write_run(ref,1.,reference=True)
            configs=[];target={'global':.1,'per_channel':.2}
            for item in self.selection()['configurations']:
                backend=item['backend'];pilot=root/backend;ctrl=root/(backend+'-control')
                self.write_run(pilot,1.001);self.write_run(ctrl,1.0011,control=True)
                for path in (pilot,ctrl):
                    value=json.loads((path/'result.json').read_text())
                    value.update(backend=backend,execution_identity=item['execution_identity'])
                    value['settings']['backend']=backend
                    value['settings_sha256']=settings_digest(value['settings'])
                    value['stages']={'response_seconds':.9,'synthesis_seconds':.1}
                    (path/'result.json').write_text(json.dumps(value))
                configs.append(c.qualify_directory(pilot,ref,target,control_dir=ctrl,same_reference_dir=ref))
            selection=c.seal_selection(dict(case_sha256='case',reference_sha256=c.load_reference(ref)['reference_sha256'],
                target=target,subset='paper',configurations=configs))
            calls=[]
            def worker(argv,directory,**kwargs):
                import shutil
                config=next(x for x in configs if directory.name.startswith(x['config_id']))
                self.assertEqual(json.loads(Path(kwargs['env']['RF_BENCH_EXPECTED_IDENTITY']).read_text()),
                                 config['execution_identity'])
                directory.mkdir();calls.append(directory)
                for name in ('result.json','response.npz'):
                    shutil.copyfile(Path(config['pilot_directory'])/name,directory/name)
                return {'status':'completed'}
            with mock.patch.object(c,'load_contract',return_value={'case_sha256':'case'}),\
                 mock.patch.object(c,'run_worker',side_effect=worker):
                c.time_selection(selection,'case.json',ref,root/'timings',scripts_root=root)
            self.assertEqual(len(calls),6)
            for directory in calls:
                value=json.loads((directory/'grade.json').read_text())
                self.assertTrue(value['paper_qualified'])
                self.assertTrue(value['same_operator_qualified'])
                self.assertEqual(value['same_operator_status'],'pass')
                self.assertEqual(value['selection_sha256'],selection['selection_sha256'])

    def test_reference_qualification_tamper_is_rejected(self):
        from rf_benchmark.supervisor import file_sha
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            np.savez(p/'response.npz',H_sc=np.ones((32,149)),D_sc=np.ones((32,256)))
            sha=file_sha(p/'response.npz')
            (p/'result.json').write_text(json.dumps(dict(status='completed',case_sha256='case',response_sha256=sha)))
            q=dict(qualified=True,case_sha256='case',response_sha256=sha,uncertainty={'H':0.,'D':0.})
            q['reference_sha256']=settings_digest(q)
            (p/'qualification.json').write_text(json.dumps(q))
            self.assertTrue(c.load_reference(p)['qualified'])
            q['uncertainty']['H']=.1
            (p/'qualification.json').write_text(json.dumps(q))
            with self.assertRaises(ValueError):c.load_reference(p)


if __name__=='__main__':unittest.main()
