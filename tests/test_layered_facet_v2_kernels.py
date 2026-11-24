"""Same-operator matching, pole cancellation and independent Stokes controls."""
import numpy as np
import pytest
from numpy.testing import assert_allclose


def functions():
    from muss.sim._layered_facet_v2_kernels import EdgeFrame,ka_surface,canonical_edge,ka_overlap,fringe_edge
    return EdgeFrame,ka_surface,canonical_edge,ka_overlap,fringe_edge


def direction(theta,axial=0.):
    return np.array([np.sqrt(1-axial*axial)*np.cos(theta),np.sqrt(1-axial*axial)*np.sin(theta),axial])


def frame(alpha=2*np.pi):
    EdgeFrame,*_=functions()
    return EdgeFrame(alpha,np.array([0.,0.,1.]),np.array([[1.,0.,0.],[0.,1.,0.]]))


def masks(s,r,feature):
    alpha=feature.sector;e0,e1=feature.basis
    normals=np.array([e1,np.sin(alpha)*e0-np.cos(alpha)*e1])
    return (normals@s>0).astype(float),(normals@r>0).astype(float)


def test_ka_surface_sign_and_bilinear_reciprocity():
    _,ka,_,_,_=functions();u=1.2+.3j;v=.7-.2j;du=-2.+.4j;dv=-1.+.6j
    soft=ka(u,du,v,dv,1.,0.,1000.,'soft')
    assert_allclose(soft,-v*du/1000)
    rigid=ka(u,du,v,dv,1.,0.,1000.,'rigid')
    assert_allclose(rigid,u*dv/1000)
    assert_allclose(soft,ka(v,dv,u,du,0.,1.,1000.,'soft'))


def test_corrected_soft_halfplane_density_has_absolute_normalization():
    _,_,canonical,_,_=functions();f=frame();s=direction(np.pi/2);r=direction(np.pi)
    assert_allclose(canonical(s,r,f,7.,'soft'),-2*np.sqrt(2)/7,atol=1e-14)
    assert_allclose(canonical(s,r,f,7.,'rigid'),0.,atol=1e-14)


@pytest.mark.parametrize('material',['soft','rigid'])
@pytest.mark.parametrize('delta',[1e-2,1e-5,1e-9,0.,-1e-9,-1e-5])
def test_reflection_boundary_fringe_is_finite_on_both_sides_and_exact_limit(material,delta):
    *_,fringe=functions();f=frame();s=direction(np.pi/2);r=direction(np.pi/2+delta)
    cu,cv=masks(s,r,f)
    value=fringe(s,r,f,cu,cv,1.,material)
    assert np.isfinite(value)
    if abs(delta)<=1e-5:assert_allclose(value,-1.,atol=9e-6)


@pytest.mark.parametrize('material',['soft','rigid'])
def test_shadow_boundary_matched_limit_is_reciprocal(material):
    *_,fringe=functions();f=frame();s=direction(np.pi/3)
    values=[]
    for delta in (1e-5,1e-9,0.,-1e-9,-1e-5):
        r=direction(4*np.pi/3+delta);cu,cv=masks(s,r,f)
        value=fringe(s,r,f,cu,cv,1.,material)
        assert_allclose(value,fringe(r,s,f,cv,cu,1.,material),atol=1e-10)
        values.append(value)
    assert np.isfinite(values).all()
    assert abs(values[1]-values[3])<1e-7


def test_hidden_canonical_edge_does_not_remove_surface_overlap():
    _,_,_,overlap,fringe=functions();f=frame(1.5*np.pi)
    s=direction(.6,.2);r=direction(2.3,-.4);cu,cv=masks(s,r,f)
    expected=-overlap(s,r,f,cu,cv,2.,'soft')
    assert_allclose(fringe(s,r,f,cu,cv,2.,'soft',canonical_visible=False),expected,atol=1e-13)


def test_off_cone_fringe_and_canonical_are_reciprocal():
    _,_,canonical,_,fringe=functions();f=frame(1.5*np.pi)
    s=direction(.7,.3);r=direction(2.1,-.5);cu,cv=masks(s,r,f)
    for material in ('soft','rigid'):
        assert_allclose(canonical(s,r,f,3.,material),canonical(r,s,f,3.,material),atol=1e-13)
        assert_allclose(fringe(s,r,f,cu,cv,3.,material),fringe(r,s,f,cv,cu,3.,material),atol=1e-13)


@pytest.mark.parametrize('outside',[False,True])
@pytest.mark.parametrize('material',['soft','rigid'])
def test_rectangle_surface_equals_its_boundary_wave_plus_geometric_residue(outside,material):
    EdgeFrame,ka,_,overlap,_=functions()
    from muss.sim.layered_facet_v2 import BoundaryTarget,compile_boundary
    a=np.array([.12,-.1,1.2]);b=np.array([-.2,.25,1.6]);k=31.;rho=1.
    x0,x1=(1.5,2.1) if outside else (-.6,.6)
    corners=np.array([[x0,-.5,0.],[x1,-.5,0.],[x1,.5,0.],[x0,.5,0.]])
    mesh=np.array([corners[[0,1,2]],corners[[0,2,3]]])
    g=compile_boundary(BoundaryTarget('plate','a',mesh))
    nodes,weights=np.polynomial.legendre.leggauss(64)
    x=(x0+x1)/2+(x1-x0)*nodes/2;y=.5*nodes
    xx,yy=np.meshgrid(x,y,indexing='ij');points=np.stack((xx,yy,np.zeros_like(xx)),axis=-1)
    def field(source,point):
        delta=point-source;distance=np.linalg.norm(delta,axis=-1)
        value=rho*np.exp(1j*k*distance)/(4*np.pi*distance)
        derivative=value*(1j*k-1/distance)*delta[...,2]/distance
        return value,derivative
    u,du=field(a,points);v,dv=field(b,points)
    surface=np.sum(ka(u,du,v,dv,1.,1.,rho,material)*np.outer(weights,weights))*(x1-x0)/4
    boundary=0j
    for j,(ia,ib) in enumerate(g.edges.ends):
        p0,p1=g.edges.vertices[[ia,ib]];length=np.linalg.norm(p1-p0)
        point=(p0+p1)/2+nodes[:,None]*(p1-p0)/2
        s=a-point;s/=np.linalg.norm(s,axis=-1)[:,None]
        r=b-point;r/=np.linalg.norm(r,axis=-1)[:,None]
        f=EdgeFrame(g.edges.sector[j],g.edges.tangent[j],g.edges.basis[j])
        n0,n1=g.patch_normals[g.edges.adjacent[j]]
        cu=np.stack((s@n0>0,s@n1>0),axis=-1).astype(float)
        cv=np.stack((r@n0>0,r@n1>0),axis=-1).astype(float)
        line=overlap(s,r,f,cu,cv,rho,material)*field(a,point)[0]*field(b,point)[0]
        boundary+=length/2*np.sum(weights*line)
    mirror=a.copy();mirror[2]*=-1
    distance=np.linalg.norm(b-mirror)
    residue=0j if outside else (-1 if material=='soft' else 1)*rho*np.exp(1j*k*distance)/(4*np.pi*distance)
    assert_allclose(surface,boundary+residue,rtol=1e-9,atol=1e-12)


def test_invalid_sector_or_edge_grazing_is_not_a_valid_zero():
    _,_,canonical,_,_=functions()
    with pytest.raises(ValueError):canonical(direction(.7),direction(5.5),frame(1.5*np.pi),1.,'soft')
    with pytest.raises(ValueError):canonical(np.array([0.,0.,1.]),direction(2.),frame(),1.,'soft')

@pytest.mark.parametrize('kind',['frame','direction'])
def test_scaled_unit_geometry_is_rejected_without_implicit_renormalization(kind):
    EdgeFrame,_,canonical,_,_=functions()
    if kind=='frame':
        with pytest.raises(ValueError):
            EdgeFrame(2*np.pi,np.array([0.,0.,1.000001]),np.array([[1.,0.,0.],[0.,1.000001,0.]]))
    else:
        with pytest.raises(ValueError):canonical(direction(.7)*1.000001,direction(2.),frame(),1.,'soft')


def test_unmatched_overlap_pole_is_explicitly_unsupported():
    *_,fringe=functions();f=frame();s=direction(np.pi/2);cu,cv=masks(s,s,f)
    with pytest.raises(ValueError,match='pole'):
        fringe(s,s,f,cu,cv,1.,'soft',canonical_visible=False)