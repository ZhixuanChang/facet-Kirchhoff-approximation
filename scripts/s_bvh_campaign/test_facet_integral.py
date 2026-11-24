import numpy as np
import pytest
from s_bvh_campaign.facet_integral import triangle_rule


def test_triangle_rule_preserves_area_centroid_and_outward_normal():
    triangle=np.array([[0.,0.,0.],[2.,0.,0.],[0.,3.,0.]])
    p,n,w=triangle_rule(triangle,5)
    assert abs(w.sum()-3)<1e-14
    np.testing.assert_allclose(w@p/w.sum(),triangle.mean(axis=0),atol=1e-14)
    np.testing.assert_allclose(n,np.tile([0.,0.,1.],(len(w),1)))
    shift=np.array([4.,-2.,1.]);p2,n2,w2=triangle_rule(triangle+shift,5)
    np.testing.assert_allclose(p2,p+shift,atol=1e-14)
    np.testing.assert_array_equal(n,n2);np.testing.assert_array_equal(w,w2)


def test_zero_area_triangle_is_rejected():
    with pytest.raises(ValueError,match='Degenerate'):
        triangle_rule(np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]),4)
