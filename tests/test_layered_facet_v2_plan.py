"""Public V2 coherent mechanism, visibility and aperture contracts."""
from dataclasses import replace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from muss.sim.layered_facet_v2 import Layer,Interface,Medium,Ports,Event,Path,Record,BoundaryTarget,BoundaryScene


def scene(material='soft',reverse=False,extra=False):
    medium=Medium((Layer('a',2000.,1000.),Layer('b',2200.,1200.)),(Interface('top',0.,'a','b'),Interface('bottom',.03,'b',None,'soft')))
    ports=Ports(np.array([[-.002,-.0003,-.008],[.001,.0004,-.008]]),.0003,.0004)
    vertices=np.array([[.003,-.0008,.012],[.005,-.0008,.012],[.005,.0008,.012],[.003,.0008,.012]])
    triangles=vertices[[[0,1,2],[0,2,3]]]
    if reverse:triangles=triangles[:,[0,2,1]]
    target=BoundaryTarget('flaw','b',triangles,material)
    t,r,s=Event('transmit','top'),Event('reflect','bottom'),Event('scatter','flaw')
    paths=(Path('DD',(t,s,t)),Path('RD',(t,r,s,t)),Path('DR',(t,s,r,t)),Path('wall',(t,r,t)))
    targets=(target,)
    if extra:targets+=(BoundaryTarget('other','b',triangles+[0,0,-.005],material),)
    return BoundaryScene(medium,ports,targets,paths)


def record():return Record(20e6,2048,1e6)


def policy(**options):
    from muss.sim.layered_facet_v2 import V2Policy
    return V2Policy(triangle_order=5,aperture_order=(2,2),edge_order=8,**options)


def run(item=None,**options):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    with prepare_layered_facet_v2(scene() if item is None else item,record(),policy(**options)) as plan:
        return list(plan.iter_fmc([0,1]))


def test_background_surface_fringe_sum_and_asymmetric_inverse_paths():
    firings=run();mechanisms=np.stack([f.mechanism_rf for f in firings],axis=2)
    assert mechanisms.shape==(3,4,2,2,2048)
    for f in firings:
        assert_allclose(f.mechanism_rf.sum(axis=0),f.component_rf,rtol=1e-10,atol=1e-12)
        assert_allclose(f.component_rf.sum(axis=0),f.rf,rtol=1e-10,atol=1e-12)
        assert f.metadata['model']=='layered_facet_ka_fringe_v2'
        assert f.metadata['source_convention']=='scalar_green_unit_source'
        assert f.metadata['units']=='kg/m^4'
        assert_allclose(f.mechanism_rf[0,:3],0,atol=0)
        assert_allclose(f.mechanism_rf[1:,3],0,atol=0)
    assert_allclose(mechanisms[:,1],mechanisms[:,2].transpose(0,2,1,3),rtol=1e-9,atol=1e-10)
    assert np.linalg.norm(mechanisms[2,:3])>0


@pytest.mark.parametrize('material',['soft','rigid'])
def test_two_sided_screen_winding_invariance(material):
    a=run(scene(material));b=run(scene(material,reverse=True))
    for x,y in zip(a,b):assert_allclose(x.rf,y.rf,rtol=2e-6,atol=1e-9)


def test_no_intertarget_occlusion_or_coupling_and_unoccluded_background():
    a=run();b=run(scene(extra=True))
    for x,y in zip(a,b):assert_allclose(x.mechanism_rf,y.mechanism_rf,rtol=0,atol=0)


def test_blocking_and_optional_components_preserve_rf():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    a=run(frequency_block=7,tx_block=1)
    with prepare_layered_facet_v2(scene(),record(),policy(frequency_block=19,tx_block=2)) as plan:
        b=list(plan.iter_fmc([0,1],return_components=False,return_mechanisms=False))
    for x,y in zip(a,b):
        assert_allclose(x.rf,y.rf,rtol=1e-11,atol=1e-10)
        assert y.component_rf is None and y.mechanism_rf is None
    with pytest.raises(RuntimeError,match='closed'):next(plan.iter_fmc([0]))


def test_insufficient_budget_and_truncated_record_fail_explicitly():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    with pytest.raises(MemoryError):prepare_layered_facet_v2(scene(),record(),policy(workspace_mb=.0001))
    with pytest.raises(ValueError,match='record'):prepare_layered_facet_v2(scene(),replace(record(),nfft=32),policy())

def test_unexcited_response_matches_fmc_and_enforces_bounded_block():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    with prepare_layered_facet_v2(scene(),record(),policy()) as plan:
        firing=next(plan.iter_fmc([0]))
        index=len(plan.frequencies)//2;frequency=plan.frequencies[index:index+1]
        values=plan.response_block(frequency,[0])
        expected=values.sum(axis=(0,1))[0,:,0].conj()*plan.pulse[index]
        assert_allclose(firing.spectrum[:,plan.active[index]],expected,rtol=1e-12,atol=1e-12)
        with pytest.raises(ValueError,match='Frequencies'):plan.response_block([record().fs],[0])
        with pytest.raises(ValueError,match='TX'):plan.response_block(frequency,[0,0])

def test_dry_estimate_equals_prepared_budget_and_rejects_before_edge_nodes(monkeypatch):
    from muss.sim.layered_facet_v2 import estimate_layered_v2_workspace,prepare_layered_facet_v2
    import muss.sim._layered_facet_v2_plan as implementation
    estimate=estimate_layered_v2_workspace(scene(),record(),policy())
    with prepare_layered_facet_v2(scene(),record(),policy()) as plan:assert estimate==plan.estimated_bytes
    def forbidden(*args,**kwargs):raise AssertionError('large quadrature allocated before budget check')
    monkeypatch.setattr(implementation,'edge_nodes',forbidden)
    with pytest.raises(MemoryError):prepare_layered_facet_v2(scene(),record(),replace(policy(),workspace_mb=estimate/1024**2*.9))

def test_aperture_cancellation_keeps_independent_lit_derivative_fields():
    from muss.sim._layered_facet_v2_integral import SurfaceLeg,surface_response
    shape=(1,2,1);zero=np.zeros(shape);ones=np.ones(shape)
    leg=SurfaceLeg(np.array([0.,.5]).reshape(shape),ones.astype(complex),zero,np.array([1.,-1.]).reshape(shape).astype(complex),zero,zero,np.array([True,False]).reshape(shape),np.array([.5,.5]),{})
    fields=leg.fields(np.array([1.]))
    assert abs(fields[0][0,0,0])<1e-15
    assert_allclose(fields[1],1.,atol=1e-15);assert_allclose(fields[2],.5,atol=1e-15)
    result=surface_response(fields,fields,np.ones(1),1.,'rigid')
    assert_allclose(result,1.,atol=1e-15)


def test_physical_edge_subdivision_and_triangle_refinement_preserve_response():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    fields=[]
    for changed in (replace(policy(),triangle_order=8),replace(policy(),triangle_order=8,triangle_subdivisions=1,edge_subdivisions=5)):
        with prepare_layered_facet_v2(scene(),record(),changed) as plan:fields.append(plan.response_block([record().fc],[0]))
    assert_allclose(fields[0],fields[1],rtol=1e-8,atol=1e-10)

def test_stationary_edge_and_fresnel_diagnostics_use_actual_delay_curvature():
    from muss.sim._layered_facet_v2_integral import stationary_edge_diagnostics
    medium=Medium((Layer('a',2.,1.),),())
    ports=Ports([[0,0,1.]],.001,.001)
    triangles=np.array([[[-.5,-.5,0],[.5,-.5,0],[.5,.5,0]],[[-.5,-.5,0],[.5,.5,0],[-.5,.5,0]]])
    target=BoundaryTarget('screen','a',triangles)
    item=BoundaryScene(medium,ports,(target,),(Path('DD',(Event('scatter','screen'),)),))
    diagnostics=stationary_edge_diagnostics(item,target,(),(),3.,policy())
    for row in diagnostics.values():
        assert row['has_stationary_point'][0,0]
        assert_allclose(row['stationary_distance_m'],.5,atol=1e-12)
        assert_allclose(row['nearest_endpoint_m'],.5,atol=1e-12)
        assert_allclose(row['fresnel_halfwidth_m'],np.sqrt(2*np.sqrt(1.25)/6),rtol=1e-12)

def test_bounded_frequency_independent_edge_cache_preserves_mechanisms():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2,V2Policy
    values=[];estimates=[]
    for enabled in (False,True):
        with prepare_layered_facet_v2(scene(),record(),replace(policy(),cache_edge_pairs=enabled)) as plan:
            values.append(next(plan.iter_fmc([0])).mechanism_rf);estimates.append(plan.estimated_bytes)
    assert_allclose(values[0],values[1],rtol=0,atol=0)
    assert estimates[1]>estimates[0]

@pytest.mark.parametrize('material',['soft','rigid'])
def test_high_order_delay_spreading_matches_unapproximated_frequency_response(material):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    values=[]
    for order in (0,12,16):
        with prepare_layered_facet_v2(scene(material),record(),replace(policy(),temporal_spreading_order=order)) as plan:
            firing=next(plan.iter_fmc([0]));values.append(firing)
    for current in values[1:]:
        assert_allclose(current.spectrum,values[0].spectrum,rtol=1e-8,atol=1e-8)
        assert_allclose(current.mechanism_rf,values[0].mechanism_rf,rtol=1e-7,atol=1e-8)

def test_delay_spreading_refines_auxiliary_grid_at_minimum_record_sampling():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    values=[]
    for order in (0,12):
        with prepare_layered_facet_v2(scene(),replace(record(),fs=4e6),replace(policy(),temporal_spreading_order=order)) as plan:values.append(next(plan.iter_fmc([0])).spectrum)
    assert_allclose(values[0],values[1],rtol=1e-8,atol=1e-8)

def test_delay_spreading_preserves_complex_tir_and_attenuation_fallback():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    medium=Medium((Layer('fast',4.,1.),Layer('slow',2.,1.)),(Interface('top',0.,'fast','slow'),))
    ports=Ports([[-.5,0,.3],[.5,0,.3]],.001,.001)
    item=BoundaryScene(medium,ports,(),(Path('R',(Event('reflect','top'),)),))
    values=[]
    for order in (0,12):
        with prepare_layered_facet_v2(item,Record(40.,2048,2.),replace(policy(),temporal_spreading_order=order)) as plan:values.append(next(plan.iter_fmc([0])).spectrum)
    assert_allclose(values[0],values[1],rtol=1e-8,atol=1e-10)
    lossy=replace(scene().medium,layers=(replace(scene().medium.layers[0],attenuation=1.),scene().medium.layers[1]))
    values=[]
    for order in (0,12):
        with prepare_layered_facet_v2(replace(scene(),medium=lossy),record(),replace(policy(),temporal_spreading_order=order)) as plan:
            firing=next(plan.iter_fmc([0]));values.append(firing.spectrum);assert plan.metadata['temporal_backend']=='direct frequency sum'
    assert_allclose(values[0],values[1],rtol=0,atol=0)
def test_exact_response_budget_checked_before_direct_field_allocations(monkeypatch):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim._layered_facet_v2_integral import SurfaceLeg
    with prepare_layered_facet_v2(scene(),record(),replace(policy(frequency_block=256,tx_block=1,workspace_mb=64.),triangle_order=10)) as plan:
        def forbidden(*args):raise AssertionError('direct fields allocated before budget guard')
        monkeypatch.setattr(SurfaceLeg,'fields',forbidden)
        with pytest.raises(MemoryError,match='response'):
            plan.response_block(np.linspace(.5*record().fc,1.5*record().fc,256),[0])


def test_long_explicit_route_scratch_is_budgeted_before_ray_probes(monkeypatch):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2,estimate_layered_v2_workspace
    import muss.sim._layered_facet_v2_integral as integral
    medium=Medium((Layer('a',2000.,1000.),),(Interface('top',-.001,None,'a','rigid'),Interface('bottom',.001,'a',None,'rigid')))
    vertices=np.array([[.0049,-.0001,.0005],[.0051,-.0001,.0005],[.0051,.0001,.0005],[.0049,.0001,.0005]])
    target=BoundaryTarget('flaw','a',vertices[[[0,1,2],[0,2,3]]])
    def item(count):
        route=tuple(Event('reflect','top' if i%2==0 else 'bottom') for i in range(count))
        return BoundaryScene(medium,Ports([[0,0,0]],.00001,.00001),(target,),(Path('long',route+(Event('scatter','flaw'),)),))
    settings=replace(policy(tx_block=1,workspace_mb=4.,visibility=False),aperture_order=(1,1),edge_order=4)
    rec=Record(4e5,2048,1e5)
    def forbidden(*args,**kwargs):raise AssertionError('ray probe allocated before budget guard')
    monkeypatch.setattr(integral,'trace_boundary_leg',forbidden)
    estimate=estimate_layered_v2_workspace(item(1000),rec,settings)
    assert estimate>settings.workspace_mb*1024**2
    with pytest.raises(MemoryError):prepare_layered_facet_v2(item(1000),rec,settings)
