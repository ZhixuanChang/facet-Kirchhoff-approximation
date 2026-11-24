"""Owned physical contours for two-sided screens and convex polyhedra."""
from dataclasses import dataclass, field
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from ._layered_facet_scene import Target, Scene
from ._layered_facet_integral import check_winding


def _owned(value, dtype=float):
    array=np.ascontiguousarray(value,dtype=dtype)
    return np.frombuffer(array.tobytes(),dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class FeatureEdges:
    vertices: np.ndarray
    ends: np.ndarray
    adjacent: np.ndarray
    sector: np.ndarray
    tangent: np.ndarray
    basis: np.ndarray
    ids: tuple
    provenance: str


@dataclass(frozen=True)
class BoundaryMesh:
    target_id: str
    topology: str
    triangles: np.ndarray
    normals: np.ndarray
    source_facet_ids: np.ndarray
    trace_signs: np.ndarray
    patch_ids: np.ndarray
    patch_normals: np.ndarray
    patch_offsets: np.ndarray
    edges: FeatureEdges


@dataclass(frozen=True)
class BoundaryTarget(Target):
    topology: str='screen'
    features: object=None
    _boundary: object=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        super().__post_init__()
        if self.topology not in ('screen','closed_convex'):
            raise ValueError('Unsupported boundary topology')
        boundary=_compile(self)
        object.__setattr__(self,'features',boundary.edges)
        object.__setattr__(self,'_boundary',boundary)


@dataclass(frozen=True)
class BoundaryScene(Scene):
    def __post_init__(self):
        object.__setattr__(self,'targets',tuple(self.targets))
        if any(not isinstance(target,BoundaryTarget) for target in self.targets):
            raise ValueError('V2 scenes require BoundaryTarget descriptors')
        super().__post_init__()


def compile_boundary(target):
    """Return immutable original-geometry features and integration traces."""
    if not isinstance(target,BoundaryTarget):
        raise ValueError('Expected BoundaryTarget')
    return target._boundary


def _raw_edges(faces):
    edges={}
    for face,(a,b,c) in enumerate(faces):
        for u,v in ((a,b),(b,c),(c,a)):
            edges.setdefault(tuple(sorted((int(u),int(v)))),[]).append((face,int(u),int(v)))
    return edges


def _check_junctions(vertices,edges,tolerance):
    tree=cKDTree(vertices)
    for a,b in edges:
        delta=vertices[b]-vertices[a];length=np.linalg.norm(delta)
        candidates=tree.query_ball_point((vertices[a]+vertices[b])/2,length/2+tolerance)
        for v in candidates:
            if v in (a,b):continue
            offset=vertices[v]-vertices[a]
            fraction=np.dot(offset,delta)/(length*length)
            if tolerance/length<fraction<1-tolerance/length:
                if np.linalg.norm(offset-fraction*delta)<=tolerance:
                    raise ValueError('Nonconforming T junction in target mesh')


def _check_planar_overlap(vertices,faces,normal,tolerance):
    axes=np.delete(np.arange(3),np.argmax(abs(normal)))
    points=vertices[:,axes]
    triangles=points[faces]
    def cross(a,b):return a[0]*b[1]-a[1]*b[0]
    def inside(p,t):
        signs=[cross(t[(i+1)%3]-t[i],p-t[i]) for i in range(3)]
        margin=tolerance*max(np.linalg.norm(t[1]-t[0]),np.linalg.norm(t[2]-t[0]))
        return min(signs)>margin or max(signs)<-margin
    def straddles(p,q,r,s):
        edge=q-p
        margin=tolerance*np.linalg.norm(edge)
        first,second=cross(edge,r-p),cross(edge,s-p)
        return (first>margin and second<-margin) or (first<-margin and second>margin)
    for i in range(len(faces)):
        a=triangles[i]
        for j in range(i):
            if len(set(faces[i])&set(faces[j]))>=2:continue
            b=triangles[j]
            if np.any(a.max(axis=0)<b.min(axis=0)-tolerance) or np.any(b.max(axis=0)<a.min(axis=0)-tolerance):continue
            hit=any(inside(p,b) for p in a) or any(inside(p,a) for p in b)
            for k in range(3):
                for m in range(3):
                    p,q=a[k],a[(k+1)%3];r,s=b[m],b[(m+1)%3]
                    # Proper crossings straddle both supporting lines. Avoid
                    # dividing by a near-zero determinant: almost-collinear
                    # edges with a shared endpoint can otherwise appear to
                    # intersect in their interiors. Orientations have units of
                    # area, so scale the distance tolerance by each edge length.
                    hit |= straddles(p,q,r,s) and straddles(r,s,p,q)
            if hit:raise ValueError('Intersecting or overlapping planar triangles')


def _patches(triangles,normals,tolerance):
    patch_normals=[];origins=[];indices=[]
    for triangle,normal in zip(triangles,normals):
        match=None
        for j,(other,origin) in enumerate(zip(patch_normals,origins)):
            if np.dot(normal,other)>1-1e-12 and abs(np.dot(triangle[0]-origin,other))<=tolerance:
                match=j;break
        if match is None:
            match=len(patch_normals);patch_normals.append(normal);origins.append(triangle[0])
        indices.append(match)
    patch_normals=np.array(patch_normals);origins=np.array(origins)
    offsets=np.sum(patch_normals*origins,axis=1)
    order=sorted(range(len(offsets)),key=lambda j:tuple(np.round(patch_normals[j],12))+(round(float(offsets[j]),12),))
    remap=np.empty(len(order),int);remap[order]=np.arange(len(order))
    return remap[np.array(indices)],patch_normals[order],offsets[order]


def _merge_segments(records,vertices):
    remaining=set(range(len(records)));incident={}
    for j,(a,b,adjacent) in enumerate(records):
        incident.setdefault(a,[]).append(j);incident.setdefault(b,[]).append(j)
    merged=[]
    while remaining:
        index=min(remaining);remaining.remove(index)
        a,b,adjacent=records[index];direction=vertices[b]-vertices[a]
        direction=direction/np.linalg.norm(direction)
        for side in (0,1):
            while True:
                endpoint=a if side==0 else b;found=None
                for j in incident[endpoint]:
                    if j not in remaining:continue
                    u,v,key=records[j]
                    d=vertices[v]-vertices[u];d=d/np.linalg.norm(d)
                    if key==adjacent and np.dot(direction,d)>1-1e-12:
                        if (side==0 and v==a) or (side==1 and u==b):found=j;break
                if found is None:break
                remaining.remove(found);u,v,_=records[found]
                if side==0:a=u
                else:b=v
        merged.append((a,b,adjacent))
    return merged

def _compile(target):
    triangles=target.triangles
    vertices,inverse=np.unique(triangles.reshape(-1,3),axis=0,return_inverse=True)
    faces=inverse.reshape(-1,3)
    if len(np.unique(np.sort(faces,axis=1),axis=0))!=len(faces):
        raise ValueError('Duplicate or reversed duplicate target faces')
    cross=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals=cross/np.linalg.norm(cross,axis=1)[:,None]
    scale=max(float(np.linalg.norm(np.ptp(vertices,axis=0))),1e-12)
    tolerance=128*np.finfo(float).eps*max(scale,float(np.max(abs(vertices))),1e-8)
    if target.topology=='screen':
        if np.max(abs((vertices-vertices[0])@normals[0]))>tolerance:
            raise ValueError('A screen must be planar')
    check_winding(triangles)
    raw=_raw_edges(faces)
    _check_junctions(vertices,raw,tolerance)
    if target.topology=='screen':
        _check_planar_overlap(vertices,faces,normals[0],tolerance)
        degree={}
        for (a,b),rows in raw.items():
            if len(rows)==1:
                degree[a]=degree.get(a,0)+1;degree[b]=degree.get(b,0)+1
        if not degree or any(value!=2 for value in degree.values()):
            raise ValueError('Nonmanifold screen boundary or point junction')
        trace_triangles=np.concatenate((triangles,triangles[:,[0,2,1]]))
        trace_normals=np.concatenate((normals,-normals))
        signs=np.r_[np.ones(len(triangles),int),-np.ones(len(triangles),int)]
        source_facets=np.tile(np.arange(len(triangles)),2)
    else:
        if target.features is None:
            raise ValueError('Closed target requires physical feature provenance')
        if any(len(rows)!=2 for rows in raw.values()):
            raise ValueError('Closed convex target must be a closed manifold')
        for triangle,normal in zip(triangles,normals):
            if np.max((vertices-triangle[0])@normal)>tolerance:
                raise ValueError('Concave target is outside closed_convex support')
        connected={0};pending=[0]
        neighbors=[[] for _ in triangles]
        for rows in raw.values():
            a,b=rows[0][0],rows[1][0];neighbors[a].append(b);neighbors[b].append(a)
        while pending:
            for neighbor in neighbors[pending.pop()]:
                if neighbor not in connected:connected.add(neighbor);pending.append(neighbor)
        if len(connected)!=len(triangles):
            raise ValueError('Use separate target IDs for disconnected closed bodies')
        trace_triangles=triangles;trace_normals=normals
        signs=np.ones(len(triangles),int);source_facets=np.arange(len(triangles))
    patches,patch_normals,offsets=_patches(trace_triangles,trace_normals,tolerance)
    if target.topology=='closed_convex':
        for patch in range(len(patch_normals)):
            _check_planar_overlap(vertices,faces[patches==patch],patch_normals[patch],tolerance)
    records=[]
    for rows in raw.values():
        if target.topology=='screen':
            if len(rows)!=1:continue
            face,a,b=rows[0];p0,p1=int(patches[face]),int(patches[face+len(triangles)])
            if p0>p1:a,b,p0,p1=b,a,p1,p0
        else:
            (face,a,b),(other,c,d)=rows
            p0,p1=int(patches[face]),int(patches[other])
            if p0==p1:continue
            if p0>p1:a,b,p0,p1=c,d,p1,p0
        records.append((a,b,(p0,p1)))
    records=_merge_segments(records,vertices)
    ends=[];adjacent=[];sectors=[];tangents=[];bases=[];ids=[]
    for a,b,patch_pair in records:
        tangent=vertices[b]-vertices[a];tangent=tangent/np.linalg.norm(tangent)
        n0,n1=patch_normals[list(patch_pair)]
        e0=np.cross(n0,tangent);e0=e0/np.linalg.norm(e0)
        e1=np.cross(tangent,e0)
        other=np.cross(n1,-tangent);other=other/np.linalg.norm(other)
        angle=np.arctan2(np.dot(other,e1),np.dot(other,e0))%(2*np.pi)
        if target.topology=='screen':angle=2*np.pi
        elif angle<=np.pi+1e-12:raise ValueError('Unsupported concave or flat physical crease')
        coordinates=vertices[sorted((a,b))]
        coordinates=np.where(coordinates==0,0.,coordinates)
        identity=hashlib.sha256(target.topology.encode()+coordinates.tobytes()).hexdigest()[:24]
        ends.append((a,b));adjacent.append(patch_pair);sectors.append(angle)
        tangents.append(tangent);bases.append((e0,e1));ids.append(identity)
    order=np.argsort(ids)
    features=FeatureEdges(_owned(vertices),_owned(np.asarray(ends)[order],np.int64),
        _owned(np.asarray(adjacent)[order],np.int64),_owned(np.asarray(sectors)[order]),
        _owned(np.asarray(tangents)[order]),_owned(np.asarray(bases)[order]),
        tuple(ids[j] for j in order),_provenance(target.features,target.topology))
    _check_explicit_features(target.features,features)
    return BoundaryMesh(target.id,target.topology,_owned(trace_triangles),_owned(trace_normals),
        _owned(source_facets,np.int64),_owned(signs,np.int64),_owned(patches,np.int64),
        _owned(patch_normals),_owned(offsets),features)


def _provenance(supplied,topology):
    if supplied is None and topology=='screen':return 'screen_boundary'
    if isinstance(supplied,FeatureEdges):return supplied.provenance
    if isinstance(supplied,str) and supplied=='literal_polyhedron':return supplied
    if isinstance(supplied,dict) and supplied.get('provenance') and 'physical_edges' in supplied:
        return str(supplied['provenance'])
    raise ValueError('Explicit physical feature provenance is required')


def _check_explicit_features(supplied,features):
    if isinstance(supplied,FeatureEdges):
        if set(supplied.ids)!=set(features.ids):raise ValueError('Physical feature IDs do not match geometry')
    elif isinstance(supplied,dict):
        given=np.asarray(supplied['physical_edges'],float)
        if given.shape!=(len(features.ends),2,3) or not np.isfinite(given).all():
            raise ValueError('Explicit physical_edges must contain every physical contour')
        def keys(edges):
            return {tuple(sorted(tuple(point) for point in segment)) for segment in edges}
        if keys(given)!=keys(features.vertices[features.ends]):
            raise ValueError('Explicit physical_edges do not match target contours')
