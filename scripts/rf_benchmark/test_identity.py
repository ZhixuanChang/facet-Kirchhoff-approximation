import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util
import types
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rf_benchmark import identity as identity


class IdentityTests(unittest.TestCase):
    def capture(self):
        with patch.object(identity, '_capture_host', return_value={'node':'test','gpu':[]}):
            return identity.capture_execution_identity({'runner':'abc'}, {'python':'test'})

    def test_four_contents_have_verified_hashes(self):
        captured = self.capture()
        self.assertEqual(identity.validate_execution_identity(captured), captured)
        for key in ('host','policy','source','build'):
            self.assertEqual(len(captured[key+'_sha256']), 64)
            bad = copy.deepcopy(captured)
            bad[key]['changed'] = True
            with self.assertRaisesRegex(ValueError, key):
                identity.validate_execution_identity(bad)

    def test_capture_owns_input_and_records_thread_cache_policy(self):
        source={'files':{'a':'hash'}}
        with patch.object(identity,'_capture_host',return_value={'node':'test','gpu':[]}), \
                patch.dict(os.environ, {'OMP_NUM_THREADS':'2','RF_BENCH_CACHE_POLICY':'frozen-warm'}):
            captured=identity.capture_execution_identity(source, {'python':'test'})
        source['files']['a']='changed'
        self.assertEqual(captured['source']['files']['a'],'hash')
        self.assertEqual(captured['policy']['thread_env']['OMP_NUM_THREADS'],'2')
        self.assertEqual(captured['policy']['cache_policy'],'frozen-warm')
        self.assertTrue(captured['policy']['fresh_process'])

    def test_expected_identity_rejects_preflight_change(self):
        actual=self.capture()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'expected.json'
            path.write_text(json.dumps(actual))
            with patch.dict(os.environ, {'RF_BENCH_EXPECTED_IDENTITY':str(path)}):
                identity.assert_expected_identity(actual)
                for kind in identity.KINDS:
                    changed=copy.deepcopy(actual)
                    changed[kind]={'different':True}
                    changed[kind+'_sha256']=identity.identity_digest(changed[kind])
                    with self.assertRaisesRegex(ValueError,kind):
                        identity.assert_expected_identity(changed)
            with patch.dict(os.environ, {}, clear=True):
                identity.assert_expected_identity(changed)

    def test_incomplete_or_nonfinite_identity_is_rejected(self):
        actual=self.capture()
        for key in ('host','policy','source','build'):
            bad=copy.deepcopy(actual);del bad[key+'_sha256']
            with self.assertRaises(ValueError):identity.validate_execution_identity(bad)
        with self.assertRaises(ValueError):
            identity.capture_execution_identity({'bad':float('nan')},{'python':'test'})

    def test_dependency_and_native_extension_content_changes_are_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'core.py').write_text('before');(root/'native.so').write_bytes(b'binary')
            distribution=SimpleNamespace(version='1',files=[Path('core.py'),Path('native.so')],
                                         locate_file=lambda item:root/item)
            with patch.object(identity.importlib.metadata,'distribution',return_value=distribution):
                first=identity.runtime_build_identity(['fixture'])
                (root/'core.py').write_text('after')
                second=identity.runtime_build_identity(['fixture'])
                self.assertNotEqual(identity.identity_digest(first),identity.identity_digest(second))
                (root/'native.so').write_bytes(b'changed binary')
                third=identity.runtime_build_identity(['fixture'])
                self.assertNotEqual(identity.identity_digest(second),identity.identity_digest(third))


class WorkerIdentityTests(unittest.TestCase):
    @staticmethod
    def runner(backend):
        folder,name=('muss-benchmark','run_muss_sphere_rf.py') if backend=='ka' else ('bempp-benchmark','run_bempp_benchmark.py')
        path=Path(__file__).resolve().parents[1]/folder/name
        spec=importlib.util.spec_from_file_location('identity_fixture_'+backend,path)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        return module

    def run_worker(self,backend,tmp,*,expected_failure=False,changed=False):
        from contextlib import ExitStack
        from rf_benchmark.contract import build_contract
        contract=build_contract();runner=self.runner(backend);events=[];modules={}
        def add(name,**values):
            for index in range(1,len(name.split('.'))+1):
                part='.'.join(name.split('.')[:index])
                if part not in modules:
                    modules[part]=types.ModuleType(part);modules[part].__path__=[]
                if '.' in part:
                    parent,child=part.rsplit('.',1);setattr(modules[parent],child,modules[part])
            modules[name].__dict__.update(values)
        class Op:
            def __add__(self,other):return self
            __radd__=__sub__=__rsub__=__mul__=__rmul__=__add__
        with ExitStack() as stack:
            stack.enter_context(patch.object(identity,'_capture_host',return_value={'node':'fixture','gpu':[]}))
            stack.enter_context(patch.dict(os.environ,{},clear=True))
            source,build={'runner':'fixed'},{'native':'fixed'}
            calls=[(source,build),(source if changed!='source' else {'runner':'changed'},
                                   build if changed!='build' else {'native':'changed'})]
            stack.enter_context(patch.object(runner,'matched_execution_inputs',side_effect=calls))
            if expected_failure:
                def rejected(actual):
                    events.append('preflight');raise ValueError('Expected execution identity changed')
                stack.enter_context(patch.object(identity,'assert_expected_identity',side_effect=rejected))
            if backend=='ka':
                stack.enter_context(patch.object(runner,'muss_imports',return_value=Path(tmp)))
                add('facet_v2_validation.geometry',target_mesh=lambda case,level:(np.zeros((3,3)),np.array([[0,1,2]])))
                add('muss.sim.layered_facet_v2',**{name:(lambda *a,**k:SimpleNamespace(**k)) for name in
                    ('BoundaryScene','BoundaryTarget','Event','Layer','Medium','Path','Ports','Record','V2Policy')})
                add('muss.sim._layered_facet_integral',aperture_rule=lambda *a:(np.asarray(contract['tx_nodes_m']),np.asarray(contract['aperture_weights'])))
                class Plan:
                    _prepared=SimpleNamespace(metadata={'mechanism_labels':['background','surface','fringe']})
                    def response_block(self,frequencies,batch):return np.ones((3,1,len(batch),32,len(frequencies)),complex)
                    def stats(self):return {}
                    def close(self):events.append('close')
                def prepare(*a,**k):events.append('prepare');return Plan()
                add('muss.sim.layered_facet_v2_cuda_cpp',prepare_layered_facet_v2_cuda_cpp=prepare)
                source_paths=['src/muss/sim/layered_facet_v2_cuda_cpp.py','src/muss/sim/_layered_facet_v2_cpp_inputs.py','src/muss/sim/_layered_facet_v2_cpp_prepare.py']
                for p in source_paths:
                    path=Path(tmp)/p;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('fixture')
                (Path(tmp)/'src/muss/sim/_sim_cuda_cpp_build.json').write_text('{}')
                invoke=lambda:runner.matched_worker(0,Path(tmp)/'output',contract,{'mesh_level':0})
            else:
                def operator(*a,**k):events.append('assemble');return Op()
                add('bempp_cl.api.operators.boundary.helmholtz',double_layer=operator,hypersingular=operator)
                add('bempp_cl.api.operators.boundary.sparse',identity=operator)
                add('bempp_cl.api.operators.potential.helmholtz',double_layer=lambda *a,**k:SimpleNamespace(evaluate=lambda solution:np.ones((1,256),complex)))
                add('bempp_cl.api.linalg',gmres=lambda *a,**k:(None,0,1))
                api=SimpleNamespace(function_space=lambda *a:SimpleNamespace(global_dof_count=3),
                    GLOBAL_PARAMETERS=SimpleNamespace(quadrature=SimpleNamespace()),
                    callable=lambda **kwargs:lambda fn:fn,GridFunction=lambda *a,**k:None)
                grid=SimpleNamespace(number_of_elements=1,number_of_vertices=3,bounding_box=np.zeros((3,2)))
                (Path(tmp)/'output').mkdir()
                invoke=lambda:runner.matched_rf_task(api,grid,'dense64','double',Path(tmp)/'output',contract,{})
            stack.enter_context(patch.dict(sys.modules,modules))
            if expected_failure or changed:
                with self.assertRaisesRegex(ValueError,'identity changed'):invoke()
            else:
                result=invoke();identity.validate_execution_identity(result['execution_identity'])
                self.assertEqual(result['execution_identity']['source'],source)
            if expected_failure:
                self.assertNotIn('prepare',events);self.assertNotIn('assemble',events)

    def test_both_workers_record_execution_identity(self):
        for backend in ('ka','bem'):
            with self.subTest(backend=backend),tempfile.TemporaryDirectory() as tmp:
                self.run_worker(backend,tmp)

    def test_both_workers_reject_expected_identity_before_computation(self):
        for backend in ('ka','bem'):
            with self.subTest(backend=backend),tempfile.TemporaryDirectory() as tmp:
                self.run_worker(backend,tmp,expected_failure=True)

    def test_both_workers_reject_source_change_after_computation(self):
        for backend in ('ka','bem'):
            for kind in ('source','build'):
                with self.subTest(backend=backend,kind=kind),tempfile.TemporaryDirectory() as tmp:
                    self.run_worker(backend,tmp,changed=kind)

    def test_bem_editable_source_tree_is_hashed(self):
        runner=self.runner('bem')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'__init__.py').write_text('');(root/'operator.py').write_text('before')
            module=types.ModuleType('bempp_cl');module.__file__=str(root/'__init__.py')
            with patch.dict(sys.modules,{'bempp_cl':module}),patch.object(identity,'runtime_build_identity',return_value={'fixture':'build'}):
                first=runner.matched_execution_inputs()[0]
                (root/'operator.py').write_text('changed')
                second=runner.matched_execution_inputs()[0]
            self.assertNotEqual(identity.identity_digest(first),identity.identity_digest(second))


if __name__=='__main__':unittest.main()
