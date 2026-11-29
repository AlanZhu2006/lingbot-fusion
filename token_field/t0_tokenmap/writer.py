"""Build immutable chart arrays exclusively from a source packet, raw past spins and D2 poses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import resource
import time
import numpy as np
from token_field.stage0_implicit.oq01_io import OQ01SpinReader
from token_field.stage0_implicit.scalar_field import SharedScalarField, _pack
from .common import ARMS, H, OUT, RINGS, Poses, get_packets, save_json, transform

def pixel_rays(u, v, K):
    return np.stack(((u-K[0,2])/K[0,0], (v-K[1,2])/K[1,1], np.ones_like(u)), axis=-1)

def pooled_depth(patches):
    """Adaptive mean of each decoded 14x14 metric axial-depth patch into 8x8 bins."""
    bounds = [(i*14//8, ((i+1)*14+7)//8) for i in range(8)]
    return np.stack([patches[..., y:yy, x:xx].mean(axis=(-1,-2))
                     for y,yy in bounds for x,xx in bounds], axis=-1)

def group(keys, values):
    unique, ix, counts = np.unique(keys, return_inverse=True, return_counts=True)
    out = np.zeros((len(unique),values.shape[1]), dtype=np.float64)
    np.add.at(out, ix, values)
    return unique, counts.astype('i4'), out / counts[:,None]

def compact(field, prefix):
    keys, rows = [], []
    for key, tile in field._tiles.items():
        start = tile % 128 * 512
        data = field._slabs[tile//128][start:start+512]
        ids = np.flatnonzero(data[:,1] > 0)
        keys.append(key + ((ids//64)<<40) + (((ids//8)%8)<<20) + (ids%8))
        rows.append(data[ids])
    keys, rows = np.concatenate(keys), np.concatenate(rows)
    order = keys.argsort()
    assert len(keys) == field.num_vertices
    return {prefix+'_key':keys[order], prefix+'_value':(rows[:,0]/rows[:,1])[order],
            prefix+'_weight':rows[order,1]}

class ResidualWriter(SharedScalarField):
    """Capture the actual hit/band targets before LiDAR scatter, including grazing cosine."""
    def __init__(self, depth):
        super().__init__(H)
        self.depth = depth
        self.keys = []
        self.values = []

    def _scatter_update(self, pts, targets, weights):
        # The three free-space probes in SharedScalarField all carry weight .15.
        band = weights != .15
        for idx in np.array_split(np.flatnonzero(band), max(1, (int(band.sum())+32767)//32768)):
            val, _, ok, _ = self.depth.eval_value_and_grad(pts[idx])
            self.keys.append(_pack(np.floor(pts[idx][ok]/H).astype(np.int64)))
            self.values.append(targets[idx][ok]-val[ok])
        return super()._scatter_update(pts, targets, weights)

def build(task):
    split, p, rings = task
    started = time.monotonic()
    folder = OUT/split/p['id']
    filename = folder/f'chart_{rings}.npz'
    assert not filename.exists()
    K = np.array(p['K'])
    poses = Poses(rings, p['cutoff'])
    cameras = [poses.camera(p,t) for t in p['source_times']]
    anchor = cameras[0]
    local = np.linalg.inv(anchor)
    with np.load(folder/'features.npz') as f:
        z, embedding = f['z'], f['projected']
    logs, obs_count = [], []
    for n, dep in zip(p['sources'], z):
        with np.load(folder/(n+'_rasters.npz')) as f:
            ids, obs = f[f'idx{rings}'], f[f'z{rings}']
        assert len(ids) and (obs>0).all()
        logs.append(np.log(obs.astype(float))-np.log(dep.ravel()[ids].astype(float)))
        obs_count.append(len(obs))
    scale = np.exp(np.median(np.concatenate(logs)))
    depth = SharedScalarField(H)
    token_key, features = [], []
    y,x = np.indices(z.shape[1:])
    rays = pixel_rays(x,y,K)
    radii = np.linalg.norm(rays,axis=-1)
    py,px = np.indices((20,36))
    u,v = 14*px+6.5,14*py+6.5
    patch_rays = pixel_rays(u,v,K)
    roundtrip = []
    for dep,tau,cam in zip(z,embedding,cameras):
        T = local @ cam
        metric = dep.astype(float)*scale
        rho = metric*radii
        good = (rho>=.7) & (rho<=30)
        dirs = rays[good] @ T[:3,:3].T / radii[good,None]
        depth.integrate_rays(np.broadcast_to(T[:3,3],dirs.shape),dirs,rho[good])
        patches = metric.reshape(20,14,36,14).transpose(0,2,1,3)
        axial = patches[...,6:8,6:8].mean((-1,-2))
        surface = patch_rays*axial[...,None]
        centers = transform(surface,T)
        back = transform(centers,np.linalg.inv(T)) @ K.T
        err = np.max(abs(back[...,:2]/back[...,2:]-np.stack((u,v),-1)))
        assert err < 1e-8
        roundtrip.append(float(err))
        slant = np.linalg.norm(surface,axis=-1)
        keep = (slant>=.7) & (slant<=30)
        token_key.append(_pack(np.floor(centers[keep]/H).astype('i8')))
        features.append(np.concatenate((tau,pooled_depth(patches)),axis=-1)[keep])
    tk,tc,means = group(np.concatenate(token_key),np.concatenate(features))
    lidar = ResidualWriter(depth)
    reader = OQ01SpinReader()
    nreturns = []
    for spin in p['spins']:
        assert reader.index[spin,1] <= p['cutoff'] and reader.index[spin,1] == poses.end[spin]
        raw = reader.read_spin(spin, rings=rings)
        o,d,rho = poses.rays(spin, raw['t'], raw['pts'], p['cutoff'])
        lidar.integrate_rays(transform(o,local),d @ local[:3,:3].T,rho)
        nreturns.append(len(rho))
    reader.close()
    rk,rc,e = group(np.concatenate(lidar.keys),np.concatenate(lidar.values)[:,None])
    arrays = dict(anchor=anchor,h=np.array(H),**compact(lidar,'lidar'),**compact(depth,'depth'),
                  residual_key=rk,residual_count=rc,residual=e[:,0],token_key=tk,token_count=tc,
                  true=means[:,:64].astype('f4'),decoded=means[:,64:].astype('f4'))
    # The common committed fields are shared on disk. Count a standalone payload for each arm.
    sizes = {k:v.nbytes for k,v in arrays.items()}
    base_bytes = sum(sizes[k] for k in ('anchor','h','lidar_key','lidar_value','lidar_weight'))
    depth_bytes = base_bytes+sum(v for k,v in sizes.items() if k.startswith('depth_'))
    spatial_bytes = depth_bytes+sum(v for k,v in sizes.items() if k.startswith('residual'))
    payload_bytes = sum(sizes[k] for k in ('token_key','token_count','true'))
    budgets = dict(zip(ARMS,[base_bytes,depth_bytes,spatial_bytes]+[spatial_bytes+payload_bytes]*3))
    assert sizes['true']==sizes['decoded']
    np.savez(filename,**arrays)
    digest = hashlib.sha256(filename.read_bytes()).hexdigest()
    save_json(folder/f'commit_{rings}.json',dict(sha256=digest,ring=rings,pose_ring=poses.rings,
        budget_bytes=budgets,array_bytes=sizes,shared_archive_bytes=filename.stat().st_size,
        scale=float(scale),scale_observations=obs_count,source_spins=p['spins'],
        source_returns=nreturns,token_cells=len(tk),residual_cells=len(rk),
        roundtrip_max_px=roundtrip,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        seconds=time.monotonic()-started))
    print('committed',p['id'],rings,'rings',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split')
    parser.add_argument('--workers',type=int,default=3,choices=range(1,5))
    args=parser.parse_args()
    tasks=[(args.split,p,r) for p in get_packets(args.split) for r in RINGS]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(build,tasks))
