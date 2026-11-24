import numpy as np
import pytest
from s_bvh_campaign.scene_reference import blocked, arc_breaks, visibility


def test_open_segment_circle_blockage_and_tangency():
    origin=np.array([-3.,0.])
    endpoints=np.array([[3.,0.],[-2.,0.],[3.,2.],[0.,3.]])
    np.testing.assert_array_equal(blocked(origin,endpoints,np.zeros(2),1),[True,False,True,False])
    assert not blocked(np.array([-3.,1.]),np.array([[3.,1.]]),np.zeros(2),1)[0]


def test_shadow_and_self_tangencies_partition_all_port_masks():
    centers=np.array([[.6,6.],[0.,10.]])
    ports=np.array([[-1.6,0.],[-1.4,0.],[1.4,0.],[1.6,0.]])
    for body in range(2):
        breaks=arc_breaks(body,centers,ports,1.)
        for lo,hi in zip(breaks[:-1],breaks[1:]):
            theta=lo+(hi-lo)*np.array([.001,.1,.5,.9,.999])
            actual=visibility(theta,body,centers,ports,1.)
            np.testing.assert_array_equal(actual,np.repeat(actual[:,:1],5,axis=1))


def test_self_illumination_and_occluder_are_separate():
    centers=np.array([[.6,6.],[0.,10.]])
    ports=np.array([[0.,0.]])
    assert visibility(np.array([-np.pi/2]),0,centers,ports,1.)[0,0]
    assert not visibility(np.array([-np.pi/2]),1,centers,ports,1.)[0,0]
    assert not visibility(np.array([np.pi/2]),0,centers,ports,1.)[0,0]
