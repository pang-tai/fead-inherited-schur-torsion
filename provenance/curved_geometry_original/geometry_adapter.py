"""Use original CDT algorithm and fitted-geometry code with existing GEOS C ABI.
Shapely 2.0.5 does not expose GEOSConstrainedDelaunayTriangulation. This adapter
uses the cached GEOS 3.11.2 C API via WKB; no network or Python package install.
"""
import ast
from ctypes import CDLL, c_void_p, c_size_t, c_char_p, POINTER, c_ubyte,string_at
from pathlib import Path
from types import SimpleNamespace
import os,numpy as np
from shapely import Polygon, from_wkb
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parent/'source'
GEOS=Path(os.environ.get('SCHUR_GEOS','/opt/anaconda3/pkgs/geos-3.11.2-hf0c8a7f_0/lib/libgeos_c.dylib'))
lib=CDLL(str(GEOS))
def f(name,restype,*argtypes):
    r=getattr(lib,name);r.restype=restype;r.argtypes=argtypes;return r
p=c_void_p;n=c_size_t
init=f('GEOS_init_r',p);finish=f('GEOS_finish_r',None,p)
rd=f('GEOSGeomFromWKB_buf_r',p,p,c_char_p,n)
cdt=f('GEOSConstrainedDelaunayTriangulation_r',p,p,p)
wr=f('GEOSGeomToWKB_buf_r',p,p,p,POINTER(n))
delete=f('GEOSGeom_destroy_r',None,p,p)
free=f('GEOSFree_r',None,p,p)
getv=f('GEOSversion',c_char_p)
def constrained_delaunay_triangles(poly):
    ctx=init();input=out=ptr=None
    try:
        wkb=poly.wkb
        input=rd(ctx,wkb,len(wkb))
        if not input:raise RuntimeError('GEOS WKB read failed')
        out=cdt(ctx,input)
        if not out:raise RuntimeError('GEOS constrained Delaunay failed')
        sz=n()
        ptr=wr(ctx,out,sz)
        if not ptr:raise RuntimeError('GEOS WKB write failed')
        geom=from_wkb(string_at(ptr,sz.value))
        if abs(sum(tri.area for tri in geom.geoms)-poly.area)>1e-11:raise RuntimeError('triangulation failed area audit')
        return geom
    finally:
        if ptr:free(ctx,ptr)
        if out:delete(ctx,out)
        if input:delete(ctx,input)
        finish(ctx)
def extract(fname,*names):
    src=(ROOT/fname).read_text()
    return '\n'.join(line for nd in ast.parse(src).body if isinstance(nd,(ast.FunctionDef,ast.ClassDef)) and nd.name in names for line in [ast.get_source_segment(src,nd)])
exec(extract('geometry_fem.py','level_np'))
exec(extract('nested_enriched_tangent.py','distance_to_interface'))
_a=.470142064105115;_b=.101286507323456
QP=np.array([[1/3,1/3,1/3],[_a,_a,1-2*_a],[_a,1-2*_a,_a],[1-2*_a,_a,_a],[_b,_b,1-2*_b],[_b,1-2*_b,_b],[1-2*_b,_b,_b]])
QW=np.array([.225,*([.132394152788506]*3),*([.125939180544827]*3)])
exec(extract('curved_p2_fem.py','reference_basis'))
NREF,GREF=reference_basis()
# The archived subclass needs only _assemble_load from its base class.
class CurvedP2:
    def _assemble_load(self):
        vals=2*np.einsum('ek,ki->ei',self.weights,NREF)
        return np.bincount(self.tri.ravel(),weights=vals.ravel(),minlength=self.n)[self.free]
exec(extract('fitted_multigeometry_p2.py','_geometry','_projection','_triangulate_polygon','make_mesh','MultiCurvedP2'))
