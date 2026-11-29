"""Synthetic contracts independent of OQ01 scores."""
import numpy as np
from .chart import cast, interpolate, kernel

def run():
    # Every origin has its own crossing. The other five arms share this plane.
    class Plane:
        def domain(self, points, arm):
            return np.ones(len(points),dtype=np.int8)
        def read(self, points):
            vals = np.tile((2 - points[:, 2])[:, None], (1, 6))
            domain = np.ones_like(vals, dtype=np.int8)
            return vals, domain, np.zeros(len(points), bool)
    o = np.array([[0., 0., 0.], [1., 0., .35]])
    d = np.tile([0., 0., 1.], (2, 1))
    pred, _ = cast(Plane(), o, d)
    np.testing.assert_allclose(pred, np.broadcast_to([[2.], [1.65]], (2, 6)), atol=.00626)
    np.testing.assert_allclose(kernel(np.array([0., .2, .4])), [1., 3/16, 0.])
    # A constant vector survives both voxel lookup and local interpolation.
    from scipy.spatial import cKDTree
    pts = np.array([[0., 0., 0.], [.2, 0., 0.]])
    feat = np.tile([2., 1.], (2, 1))
    q = interpolate(np.array([[.1, 0., 0.], [3., 0., 0.]]), cKDTree(pts), feat)
    np.testing.assert_allclose(q, [[2., 1.], [0., 0.]])
    print('synthetic contracts passed')


def path_checks():
    from .chart import common_component
    # A small unsupported sliver between x/y voxel crossings is missed by
    # three bisections; both interval endpoints and the reported root are valid.
    class Sliver:
        def domain(self, pts, arm):
            return np.where((pts[:,0]>=.2)&(pts[:,1]<.2),0,2)
    dirs=np.array([[1.,1.,0.]])/np.sqrt(2)
    origins=np.array([[.2,.2-.0005,0.]])-dirs*.728
    np.testing.assert_array_equal(common_component(Sliver(),origins,dirs,np.array([.7]),
        np.array([.8]),np.array([3]),np.array([2])),[False])

    class Behind:
        def read(self, pts):
            shape=(len(pts),6)
            return np.tile((2.002-pts[:,2])[:,None],(1,6)), np.ones(shape,'i1'), pts[:,2]>=2.09
        def domain(self, pts, arm):
            return np.ones(len(pts),'i1')
    p,opp=cast(Behind(),np.zeros((1,3)),np.array([[0.,0.,1.]]))
    assert np.isfinite(p).all() and not opp[0]

if __name__ == '__main__':
    run()
    path_checks()
    print('support and opportunity contracts passed')
