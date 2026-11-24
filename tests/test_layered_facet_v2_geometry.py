"""Physical contours and two-sided boundary geometry contracts."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from muss.sim.facetmesh import make_box


def rectangle(flip=False):
    a,b,c,d=np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0]],float)*.001
    return np.array([[a,b,d],[b,c,d]]) if flip else np.array([[a,b,c],[a,c,d]])


def refine(triangles):
    rows=[]
    for a,b,c in triangles:
        ab,bc,ca=(a+b)/2,(b+c)/2,(c+a)/2
        rows.extend(((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)))
    return np.array(rows)


def target(triangles=None,**options):
    from muss.sim.layered_facet_v2 import BoundaryTarget
    return BoundaryTarget('flaw','water',rectangle() if triangles is None else triangles,**options)


def geometry(item):
    from muss.sim.layered_facet_v2 import compile_boundary
    return compile_boundary(item)


def test_screen_has_four_edges_and_two_owned_virtual_traces():
    supplied=rectangle();item=target(supplied);g=geometry(item);supplied[:]=9
    assert g.triangles.shape==(4,3,3)
    assert g.edges.ends.shape==(4,2)
    assert g.edges.adjacent.shape==(4,2)
    assert_allclose(g.edges.sector,2*np.pi)
    assert_allclose(g.normals[:2],-g.normals[2:])
    assert set(g.trace_signs)=={-1,1}
    assert np.max(abs(item.triangles))<.002
    for a in (g.triangles,g.normals,g.edges.vertices,g.edges.ends,g.edges.tangent,g.edges.basis):
        assert not a.flags.writeable


@pytest.mark.parametrize('transform',[lambda t:t[:,[0,2,1]],lambda t:rectangle(True),refine,lambda t:refine(refine(t))])
def test_screen_contour_ids_are_independent_of_triangulation(transform):
    a=geometry(target()).edges;b=geometry(target(transform(rectangle()))).edges
    assert set(a.ids)==set(b.ids)
    assert len(b.ends)==4
    assert_allclose(np.linalg.norm(b.vertices[b.ends[:,1]]-b.vertices[b.ends[:,0]],axis=1),.002)


def test_box_has_twelve_convex_creases_with_consistent_fluid_frame():
    t=make_box((0,0,0),(.002,.003,.004)).triangles
    kw=dict(topology='closed_convex',features='literal_polyhedron')
    g=geometry(target(t,**kw));e=g.edges
    assert len(e.ends)==12 and len(g.patch_normals)==6
    assert_allclose(e.sector,1.5*np.pi)
    assert set(e.ids)==set(geometry(target(refine(t),**kw)).edges.ids)
    assert_allclose(np.cross(e.tangent,e.basis[:,0]),e.basis[:,1],atol=1e-14)
    assert_allclose(e.basis[:,1],g.patch_normals[e.adjacent[:,0]],atol=1e-14)


@pytest.mark.parametrize('change',[lambda t:np.concatenate((t,t[:1])),lambda t:np.concatenate((t,t[:1,[0,2,1]])),lambda t:np.concatenate((t,t[:1]+[.0002,0,0]))])
def test_duplicate_reversed_and_overlapping_faces_are_rejected(change):
    with pytest.raises(ValueError):target(change(rectangle()))


def test_nonconforming_t_junction_is_rejected():
    t=rectangle();a,b,c=t[0];m=(a+c)/2
    with pytest.raises(ValueError,match='conform|junction'):
        target(np.concatenate(([[a,b,m],[b,c,m]],t[1:])))


def test_nonplanar_screen_is_rejected():
    t=rectangle();t[1,2,2]=.0002
    with pytest.raises(ValueError,match='planar'):target(t)


def test_closed_geometry_requires_provenance_and_convexity():
    t=make_box((0,0,0),(.002,.002,.002)).triangles
    with pytest.raises(ValueError,match='feature|provenance'):target(t,topology='closed_convex')
    t[np.all(t==[.001,.001,.001],axis=-1)]=[0,0,0]
    with pytest.raises(ValueError,match='convex|concave'):
        target(t,topology='closed_convex',features='literal_polyhedron')


def test_boundary_scene_keeps_explicit_paths_and_target_layer_guards():
    from muss.sim.layered_facet_v2 import BoundaryScene
    from muss.sim.layered_facet import Layer,Medium,Ports,Path,Event,Target,Interface
    p=Ports(np.array([[0,0,-.01]]),.0001,.0001)
    route=Path('DD',(Event('scatter','flaw'),));m=Medium((Layer('water',1500.,1000.),),())
    assert BoundaryScene(m,p,(target(),),(route,)).path_ids==('DD',)
    with pytest.raises(ValueError,match='BoundaryTarget'):
        BoundaryScene(m,p,(Target('flaw','water',rectangle()),),(route,))
    layered=Medium((Layer('water',1500.,1000.),Layer('solid',3000.,2000.)),(Interface('top',.0005,'water','solid'),))
    t=rectangle();t[:,:,2]=(t[:,:,0]+.001)*.5
    with pytest.raises(ValueError,match='layer'):
        BoundaryScene(layered,p,(target(t),),(route,))

def test_nonmanifold_three_face_edge_is_rejected():
    t=rectangle();extra=np.array([[t[0,0],t[0,2],[0.,-.0007,0.]]])
    with pytest.raises(ValueError,match='nonmanifold|winding'):
        target(np.concatenate((t,extra)))


def test_explicit_feature_provenance_is_owned_and_checked():
    original=geometry(target()).edges
    supplied=original.vertices[original.ends].copy()
    labels={'provenance':'cad-test','physical_edges':supplied}
    item=target(features=labels);supplied[:]=99.
    assert set(item.features.ids)==set(original.ids)
    with pytest.raises(ValueError):item.features.vertices.setflags(write=True)
    with pytest.raises(ValueError,match='match'):
        target(features=labels)


def test_boundary_scene_accepts_owned_target_iterables():
    from muss.sim.layered_facet_v2 import BoundaryScene
    from muss.sim.layered_facet import Layer,Medium,Ports,Path,Event
    medium=Medium((Layer('water',1500.,1000.),),())
    ports=Ports(np.array([[0.,0.,-.01]]),.0001,.0001)
    scene=BoundaryScene(medium,ports,(x for x in [target()]),
                        (Path('DD',(Event('scatter','flaw'),)),))
    assert len(scene.targets)==1