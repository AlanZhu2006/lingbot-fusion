"""Matched causal cold-start control with the original zero-level likelihood."""
import numpy as np

from . import full_route


class ZeroLevelTracker(full_route.BiasAwareForsterTracker):
    def _surface_residual(self, y, q):
        f, grad, sup, _ = self.field.eval_value_and_grad(y)
        norm = np.linalg.norm(grad, axis=1)
        ok = sup & (norm > 0)
        return y[ok], q[ok], grad[ok]/norm[ok,None], f[ok]/norm[ok]


class UncenteredTangentTracker(full_route.BiasAwareForsterTracker):
    """Identical correspondence and normal, but keep F(center) in the tangent."""
    def _surface_residual(self, y, q):
        centers, assigned = self.anchors.centers(y)
        value, grad, sup, _ = self.field.eval_value_and_grad(centers)
        norm = np.linalg.norm(grad, axis=1)
        ok = sup & (norm > 0)
        y_ok = y[assigned][ok]
        n = grad[ok]/norm[ok,None]
        residual = np.einsum("ij,ij->i", y_ok-centers[ok], n) + value[ok]/norm[ok]
        return y_ok, q[assigned][ok], n, residual


def main():
    r = full_route.OQ01SpinReader()
    c = full_route.load_oq01_calib()
    try:
        imu = full_route.load_oq01_imu()
        for key, cls in [('zerolevel', ZeroLevelTracker), ('uncentered', UncenteredTangentTracker)]:
            d = full_route.track(r, 64, 500, 500, full_route.frame0(r.index[500,0], c),
                                 c, imu, tracker_class=cls)
            np.savez_compressed(full_route.OUT/'diagnostics'/f's500_500_64r_seed_{key}.npz', **d)
    finally:
        r.close()


if __name__ == '__main__':
    main()
