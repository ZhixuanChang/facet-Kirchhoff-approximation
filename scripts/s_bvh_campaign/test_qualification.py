import numpy as np
import pytest
from s_bvh_campaign.summarize import comparison,confirm_ladder


def ladder(orders,values):
    arrays=[dict(H_sc=np.full((2,3),v,dtype=complex),D_sc=np.full((2,8),v)) for v in values]
    reference=dict(H_sc=np.ones((2,3),complex),D_sc=np.ones((2,8)))
    rows=[]
    for i,(q,a) in enumerate(zip(orders,arrays)):
        row=dict(order=q,accuracy=comparison(a,reference))
        if i:row['refinement']=comparison(arrays[i-1],a,.001)
        rows.append(row)
    return rows,arrays


def test_one_small_change_does_not_qualify_quadrature():
    rows,arrays=ladder([4,8],[1.0001,1.])
    assert confirm_ladder(rows,arrays) is None


def test_lower_order_must_match_converged_result_not_just_each_neighbor():
    rows,arrays=ladder([4,8,12],[1.0014,1.0007,1.])
    assert confirm_ladder(rows,arrays)==8
    assert not rows[0]['quadrature_confirmed']
    assert rows[1]['confirmed_against_order']==12


def test_duplicate_order_is_not_a_refinement():
    rows,arrays=ladder([4,8,8],[1.,1.,1.])
    with pytest.raises(ValueError,match='strictly increasing'):
        confirm_ladder(rows,arrays)
