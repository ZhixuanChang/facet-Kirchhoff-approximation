from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rf_benchmark import report as r
from rf_benchmark.contract import settings_digest


def execution(backend,host='benchmark',policy='frozen'):
    result=dict(host={'node':host},policy={'cache':policy},source={'runner':backend},build={'native':backend})
    result.update({k+'_sha256':settings_digest(v) for k,v in list(result.items())})
    return result


def rows(backend,times):
    return [dict(backend=backend,case_sha256='case',reference_sha256='ref',settings_sha256=backend,
                 target={'global':.1,'per_channel':.2},common_qualified=True,paper_qualified=True,
                 status='completed',repeat=i+1,rf_seconds=t,
                 selection_sha256=settings_digest({'selection':'frozen'}), execution_identity=execution(backend),
                 stages={'preparation_seconds':1.,'response_seconds':t-2.,'synthesis_seconds':1.})
            for i,t in enumerate(times)]


class ReportTests(unittest.TestCase):
    def test_nonfinite_or_negative_costs_are_rejected(self):
        for value in (float('nan'),float('inf'),-1.,0.):
            with self.subTest(total=value):
                a=rows('cuda_cpp',[4.,5.,6.]);a[0]['rf_seconds']=value
                with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)
        for key,value in (('response_seconds',float('nan')),('response_seconds',float('inf')),
                          ('stats_seconds',float('nan')),('stats_seconds',-1.)):
            with self.subTest(stage=key,value=value):
                a=rows('cuda_cpp',[4.,5.,6.]);a[0]['stages'][key]=value
                with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)
        a=rows('cuda_cpp',[4.,5.,6.]);a[0]['stages'].update(preparation_seconds=-1.,response_seconds=4.)
        with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_missing_selection_host_or_policy_sha_blocks_ratio(self):
        for field in ('selection_sha256','host_sha256','policy_sha256'):
            with self.subTest(field=field):
                a=rows('cuda_cpp',[4.,5.,6.])
                if field=='selection_sha256':del a[0][field]
                else:del a[0]['execution_identity'][field]
                with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_mixed_selection_host_or_policy_sha_blocks_ratio(self):
        for field in ('selection_sha256','host','policy'):
            with self.subTest(field=field):
                a=rows('cuda_cpp',[4.,5.,6.])
                if field=='selection_sha256':a[1][field]=settings_digest({'selection':'other'})
                else:a[1]['execution_identity']=execution('cuda_cpp',**{field:'other'})
                with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_cross_method_selection_host_policy_must_match(self):
        for field in ('selection_sha256','host','policy'):
            with self.subTest(field=field):
                a=rows('cuda_cpp',[4.,5.,6.])
                for row in a:
                    if field=='selection_sha256':row[field]=settings_digest({'selection':'other'})
                    else:row['execution_identity']=execution('cuda_cpp',**{field:'other'})
                with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_same_backend_source_and_build_must_be_stable(self):
        for field in ('source','build'):
            a=rows('cuda_cpp',[4.,5.,6.]);identity=a[1]['execution_identity']
            identity[field]={'changed':'other'};identity[field+'_sha256']=settings_digest(identity[field])
            with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_tampered_identity_cannot_supply_ratio(self):
        a=rows('cuda_cpp',[4.,5.,6.]);a[0]['execution_identity']['source']['runner']='tampered'
        with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_medians_use_each_repeat_rf_total(self):
        result=r.matched_ratio(rows('dense64',[12.,10.,11.]),rows('cuda_cpp',[4.,6.,5.]))
        self.assertEqual(result['ratio'],2.2)
        self.assertEqual(result['bem']['range_seconds'],[10.,12.])

    def test_speedup_rejects_missing_repeat(self):
        with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.]),rows('cuda_cpp',[4.,5.,6.]))

    def test_speedup_rejects_model_limit(self):
        a=rows('cuda_cpp',[4.,5.,6.]);a[0]['common_qualified']=False
        with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_case_reference_and_settings_mismatch_rejected(self):
        for field in ['case_sha256','reference_sha256','settings_sha256']:
            a=rows('cuda_cpp',[4.,5.,6.]);a[1][field]='other'
            with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_paper_subset_rejects_common_only_candidate(self):
        a=rows('cuda_cpp',[4.,5.,6.]);a[0]['paper_qualified']=False
        with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a,subset='paper')
        self.assertEqual(r.matched_ratio(rows('dense64',[10.,11.,12.]),a)['ratio'],2.2)

    def test_omitted_synthesis_cannot_enter_cost(self):
        a=rows('cuda_cpp',[4.,5.,6.]);a[0]['rf_seconds']-=1
        with self.assertRaises(ValueError):r.matched_ratio(rows('dense64',[10.,11.,12.]),a)

    def test_conditional_model_bound_uses_surface_normalization(self):
        fw=dict(H_sc=np.ones((32,149),complex),D_sc=np.ones((32,256)),
                qualified=True,case_sha256='case',reference_sha256='fw')
        s=dict(fw,H_sc=1.12*fw['H_sc'],D_sc=1.12*fw['D_sc'],reference_sha256='S')
        got=r.model_limits(s,fw)
        self.assertAlmostEqual(got['H']['global_lower_bound'],.12-.01*1.12)
        self.assertAlmostEqual(got['D']['channel_lower_bounds'][0],.12-.02*1.12)
        s['qualified']=False
        with self.assertRaises(ValueError):r.model_limits(s,fw)


if __name__=='__main__':unittest.main()
