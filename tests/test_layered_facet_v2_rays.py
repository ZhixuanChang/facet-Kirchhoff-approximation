"""Independent endpoint finite differences and exact uniform derivatives."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from muss.sim.layered_facet import Layer,Interface,Medium,Event
from muss.sim._layered_facet_rays import trace_leg


def derivative(*args,**kwargs):
    from muss.sim._layered_facet_v2_rays import trace_boundary_leg
    return trace_boundary_leg(*args,**kwargs)


def uniform():return Medium((Layer('a',2000.,1000.,.2),),())


def slab():
    return Medium((Layer('a',2000.,1000.,.2),Layer('b',3000.,2000.,.4)),
        (Interface('top',0.,'a','b'),Interface('bottom',.03,'b',None,'soft')))


def differences(fun,point,step):
    basis=np.eye(3)*step
    return np.stack([(fun(point+axis)-fun(point-axis))/(2*step) for axis in basis],axis=-1)


@pytest.mark.parametrize('end',[[.012,.007,.018],[.012,.007,-.02]])
def test_uniform_field_gradient_including_equal_depth(end):
    source=np.array([[0.,0.,-.02]]);end=np.array(end);frequency=np.array([1e6,2e6])
    rays=derivative(uniform(),source,end[None],())
    delta=end-source[0];distance=np.linalg.norm(delta);direction=delta/distance
    field=rays.field(frequency)
    loss=.2*100/1e6*np.log(10)/20
    expected=field[...,None]*((2j*np.pi*frequency/2000-1/distance-loss*frequency)[None,None,:,None])*direction
    assert_allclose(rays.field_gradient(frequency),expected,rtol=1e-12,atol=1e-8)
    hessian=(np.eye(3)-np.outer(direction,direction))/(2000*distance)
    assert_allclose(rays.travel_hessian[0,0],hessian,rtol=1e-12,atol=1e-15)
    assert_allclose(rays.time_gradient[0,0],direction/2000,atol=1e-15)


@pytest.mark.parametrize('events,end',[
    ((Event('transmit','top'),),[.021,.007,.013]),
    ((Event('transmit','top'),),[0.,0.,.013]),
    ((Event('transmit','top'),Event('reflect','bottom'),Event('reflect','top')),[.021,.007,.013]),
    ((Event('reflect','top'),),[.014,.004,-.016]),
])
def test_layered_amplitude_loss_time_and_hessian_match_independent_differences(events,end):
    source=np.array([[0.,0.,-.022]]);end=np.array(end);medium=slab()
    rays=derivative(medium,source,end[None],events)
    step=1e-6
    def base(point):return trace_leg(medium,source,point[None],events)
    expected_a=differences(lambda x:base(x).amplitude[0,0],end,step)
    expected_l=differences(lambda x:base(x).attenuation[0,0],end,step)
    expected_t=differences(lambda x:base(x).tau[0,0],end,step)
    assert_allclose(rays.amplitude_gradient[0,0],expected_a,rtol=1e-5,atol=1e-7)
    assert_allclose(rays.loss_gradient[0,0],expected_l,rtol=1e-5,atol=1e-10)
    assert_allclose(rays.time_gradient[0,0],expected_t,rtol=1e-6,atol=1e-12)
    expected_h=differences(lambda x:derivative(medium,source,x[None],events).time_gradient[0,0],end,step)
    assert_allclose(rays.travel_hessian[0,0],expected_h,rtol=1e-5,atol=1e-10)
    frequencies=np.array([.8e6,1.3e6]);normal=np.array([[.3,.4,np.sqrt(.75)]])
    field_diff=differences(lambda x:base(x).green(frequencies)[0,0],end,step/20)
    expected=np.einsum('fd,d->f',field_diff,normal[0])
    assert_allclose(rays.normal_derivative(normal,frequencies)[0,0],expected,rtol=2e-5,atol=1e-7)


def test_three_medium_derivative_and_reversed_green_reciprocity():
    medium=Medium((Layer('a',1500.,1000.),Layer('b',2200.,1300.),Layer('c',3100.,2200.)),
        (Interface('ab',0.,'a','b'),Interface('bc',.004,'b','c')))
    source=np.array([[0.,0.,-.02]]);end=np.array([.017,.006,.013]);events=(Event('transmit','ab'),Event('transmit','bc'))
    rays=derivative(medium,source,end[None],events)
    expected=differences(lambda x:trace_leg(medium,source,x[None],events).amplitude[0,0],end,1e-6)
    assert_allclose(rays.amplitude_gradient[0,0],expected,rtol=1e-5)
    reverse=derivative(medium,end[None],source,tuple(reversed(events)))
    assert_allclose(rays.field([1e6]),reverse.field([1e6]).transpose(1,0,2),rtol=1e-11)


def test_zero_reflection_has_finite_nonzero_amplitude_gradient():
    medium=Medium((Layer('a',2000.,2000.),Layer('b',3000.,1000.)),(Interface('top',0.,'a','b'),))
    p=np.sqrt(7e12/108e18);s=np.sqrt(2000.**-2-p*p)
    end=np.array([.04*p/s,0.,-.02]);source=np.array([[0.,0.,-.02]]);events=(Event('reflect','top'),)
    rays=derivative(medium,source,end[None],events)
    assert abs(rays.amplitude[0,0])<1e-9
    assert np.isfinite(rays.amplitude_gradient).all()
    assert np.linalg.norm(rays.amplitude_gradient)>1
    expected=differences(lambda x:trace_leg(medium,source,x[None],events).amplitude[0,0],end,1e-7)
    assert_allclose(rays.amplitude_gradient[0,0],expected,rtol=1e-5,atol=1e-7)


def test_total_internal_reflection_complex_derivative_and_rotation():
    from scipy.spatial.transform import Rotation
    medium=slab();source=np.array([[0.,0.,-.01]]);end=np.array([[.04,.003,-.014]]);events=(Event('reflect','top'),)
    rays=derivative(medium,source,end,events)
    assert rays.valid.all() and abs(rays.amplitude[0,0].imag)>1
    expected=differences(lambda x:trace_leg(medium,source,x[None],events).amplitude[0,0],end[0],1e-7)
    assert_allclose(rays.amplitude_gradient[0,0],expected,rtol=1e-5)
    rotation=Rotation.from_rotvec([.2,-.3,.1]).as_matrix();offset=np.array([.01,.02,-.01])
    moved=Medium(medium.layers,medium.interfaces,rotation@np.array([0.,0.,1.]),offset)
    other=derivative(moved,source@rotation.T+offset,end@rotation.T+offset,events)
    assert_allclose(other.amplitude_gradient,rays.amplitude_gradient@rotation.T,rtol=1e-10,atol=1e-9)
    assert_allclose(other.travel_hessian,np.einsum('ij,abjk,lk->abil',rotation,rays.travel_hessian,rotation),rtol=1e-10,atol=1e-12)


def test_unsupported_critical_is_explicit_and_derivative_arrays_stay_finite():
    medium=Medium((Layer('a',1500.,1000.),Layer('b',3000.,2000.)),(Interface('top',0.,'a','b'),))
    rays=derivative(medium,np.array([[0.,0.,-.01]]),np.array([[.02/np.sqrt(3),0.,-.01]]),(Event('reflect','top'),))
    assert not rays.valid[0,0] and rays.status[0,0]=='unsupported_critical'
    assert np.isfinite(rays.amplitude_gradient).all() and np.isfinite(rays.travel_hessian).all()