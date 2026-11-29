"""No spin-end publication may depend on IMU beyond its publication time."""
import numpy as np

from .full_route import frame0, OQ01SpinReader, load_oq01_calib, load_oq01_imu
from .forster_tracker import BiasAwareForsterTracker
from .scalar_field import SharedScalarField


def test_imu_prefix_including_warmup():
    reader = OQ01SpinReader()
    try:
        calib = load_oq01_calib()
        imu = load_oq01_imu()
        first = reader.index[0, 0]
        anchor = frame0(first, calib)
        trackers = [BiasAwareForsterTracker(SharedScalarField(), calib['T_il'], imu) for _ in range(2)]
        for tracker in trackers:
            tracker.init_from_pose(anchor, first)
        full, online = trackers
        for i in range(6):
            spin = reader.read_spin(i, rings=8)
            end = np.searchsorted(imu['t'], spin['end'], side='right')
            online.imu_t = imu['t'][:end]
            online.imu_acc = imu['acc'][:end]
            online.imu_gyr = imu['gyr'][:end]
            np.testing.assert_array_equal(full.step_spin(spin), online.step_spin(spin))
            for attr in ('v','ba','bg','P'):
                np.testing.assert_array_equal(getattr(full, attr),getattr(online, attr))
    finally:
        reader.close()
