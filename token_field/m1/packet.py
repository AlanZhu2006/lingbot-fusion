"""Fixed-shape, causal camera/LiDAR/IMU inputs. All masks are frame-local."""

from dataclasses import dataclass, fields, replace

import torch


ARMS = ("scalar_ray", "spatial_ray", "spatial_ray_imu")
IMU = ("imu_rotvec", "imu_acc_v", "imu_acc_p", "imu_dt", "imu_valid")


@dataclass(frozen=True)
class SensorPacket:
    K: torch.Tensor
    has_K: torch.Tensor
    sparse_depth: torch.Tensor
    lidar_valid: torch.Tensor
    u_ref: torch.Tensor
    valid_frac: torch.Tensor
    imu_rotvec: torch.Tensor
    imu_acc_v: torch.Tensor
    imu_acc_p: torch.Tensor
    imu_dt: torch.Tensor
    imu_valid: torch.Tensor

    def __post_init__(self):
        if self.sparse_depth.ndim != 4:
            raise ValueError("sparse_depth must be [batch,frames,height,width]")
        bn = self.sparse_depth.shape[:2]
        suffix = {
            "K": (3, 3),
            "sparse_depth": self.sparse_depth.shape[2:],
            "imu_dt": (1,),
            **dict.fromkeys(IMU[:3], (3,)),
        }
        for f in fields(self):
            value = getattr(self, f.name)
            if value.dtype != torch.float32 or value.shape != bn + suffix.get(f.name, ()):
                raise ValueError(f"incorrect dtype or shape for {f.name}")

    def map(self, fn):
        return type(self)(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def to(self, device):
        return self.map(lambda value: value.to(device, non_blocking=True))

    def pin_memory(self):
        return self.map(torch.Tensor.pin_memory)


def make_packet(K, has_K, sparse_depth, lidar_valid, motion=None):
    """Normalize missing values at the ingestion boundary, before computing statistics."""
    z = torch.as_tensor(sparse_depth, dtype=torch.float32)
    to = lambda x: torch.as_tensor(x, dtype=torch.float32, device=z.device)
    has_K, lidar_valid = to(has_K), to(lidar_valid)
    K = torch.where(has_K[..., None, None].bool(), to(K), torch.eye(3, device=z.device))
    hit = torch.isfinite(z) & (z > 1e-3) & lidar_valid[..., None, None].bool()
    z = torch.where(hit, z, 0.0)
    # Sort only the observed samples. The median interpolates the two central log depths.
    med = []
    for frame, support in zip(z.flatten(0, 1), hit.flatten(0, 1)):
        values = frame[support].log()
        med.append(values.quantile(0.5) if values.numel() else frame.new_zeros(()))
    ref = torch.stack(med).reshape_as(lidar_valid)
    motion = motion or {}
    valid = to(motion.get("imu_valid", torch.zeros_like(lidar_valid)))
    data = {}
    for name, width in zip(IMU[:-1], (3, 3, 3, 1)):
        value = to(motion[name]) if name in motion else z.new_zeros((*valid.shape, width))
        data[name] = torch.where(valid[..., None].bool(), value, 0.0)
    return SensorPacket(
        K, has_K, z, lidar_valid, ref, hit.float().mean((-2, -1)), **data, imu_valid=valid
    )


def apply_arm_mask(packet, arm_mode):
    spatial, motion = {
        "scalar_ray": (False, False),
        "spatial_ray": (True, False),
        "spatial_ray_imu": (True, True),
    }[arm_mode]
    updates = {} if spatial else {"sparse_depth": torch.zeros_like(packet.sparse_depth)}
    if not motion:
        updates.update({key: torch.zeros_like(getattr(packet, key)) for key in IMU})
    return replace(packet, **updates)


def slice_packet(packet, start, end):
    return packet.map(lambda value: value[:, start:end])
