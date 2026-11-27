"""Frozen Gate M0 evaluation. Inference is restricted to a Torch GPU allocation."""
import argparse
import gc
import json
import os
import time
from collections import defaultdict
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from metrics import calibrated, cast, oracle, pose_pairs, stats, trajectory


def save(path, obj):
    stage=path.with_suffix('.partial')
    stage.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    stage.replace(path)


class Packet:
    def __init__(self, root):
        self.root=root
        self.meta=json.loads((root/'manifest.json').read_bytes())
        self.K=np.array(self.meta['K'])
        self.obs={}
        for name,frame in self.meta['frames'].items():
            assert frame['scan_end']<=frame['timestamp']
            with np.load(root/f'obs/{name}.npz') as f:
                self.obs[name]=dict(f)

    def image(self,name):
        with Image.open(self.root/f'rgb/{name}.jpg') as im:
            assert im.size==tuple(self.meta['size'])
            return torch.from_numpy(np.asarray(im.convert('RGB')).copy()).permute(2,0,1).float().div_(255)

    def truth(self,names):
        return np.asarray([self.meta['frames'][n]['T_world_cam'] for n in names])

    def residuals(self,name,xyz,rings):
        obs=self.obs[name]
        z=xyz[...,2].ravel()[obs[f'idx{rings}']]
        assert np.isfinite(z).all() and z.min()>0
        return np.log(obs[f'z{rings}'].astype('f8'))-np.log(z.astype('f8'))


def abot_pass(model,p,names):
    model.reset()
    times=[]
    def images():
        for name in names:
            torch.cuda.synchronize()
            start=time.perf_counter()
            yield p.image(name)[None,None].cuda().to(torch.bfloat16)
            torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-start))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=model.network.inference_stream_iter(images(),num_frames=len(names),output_keys=['local_points','camera_poses'])
    assert len(times)==len(names)
    return tuple(out[k][0].float().cpu().numpy() for k in ('local_points','camera_poses')) + (times,)


def pi_pass(model,p,names,rings):
    image=torch.stack([p.image(n) for n in names])[None].cuda()
    kwargs={}
    if rings:
        depths=np.zeros((len(names),*image.shape[-2:]),dtype='f4')
        for dep,n in zip(depths,names):
            obs=p.obs[n]
            dep.ravel()[obs[f'idx{rings}']]=obs[f'z{rings}']
        K=p.K.astype('f4').copy()
        K[:2,2]+=.5  # Pi3X get_pixel uses corner-origin pixel centers.
        kwargs=dict(depths=torch.from_numpy(depths)[None].cuda(),
                    intrinsics=torch.from_numpy(K).cuda().expand(1,len(names),3,3))
    active=torch.full((1,len(names)),bool(rings),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=model(image,**kwargs,mask_add_ray=active,mask_add_depth=active,mask_add_pose=torch.zeros_like(active))
    return tuple(out[k][0].float().cpu().numpy() for k in ('local_points','camera_poses'))


class Windows:
    def __init__(self,p):
        self.p=p
        self.data={}
        self.scales={}
        self.pose={}
        self.pred={}
        for w in p.meta['windows']:
            k=w['id']
            with np.load(p.root/f'score/{k}.npz') as f:
                self.data[k]=dict(f)
            self.pred[k]={key:self.data[k][key] for key in ('b7_16','b7_8','angular16','angular8')}
            self.pose[k]={}
            self.scales[k]={}

    def add(self,w,label,xyz,pose,prefix_xyz,rings_list,shipped):
        k=w['id']
        a=self.data[k]
        raw=xyz[-1]
        assert np.isfinite(raw).all() and raw[...,2].min()>0 and np.isfinite(pose).all()
        maps={'K':calibrated(raw,self.p.K),'native':raw}
        for rings in rings_list:
            res=self.p.residuals(k,raw,rings)
            scales={'per_frame':float(np.exp(np.median(res)))}
            if shipped:
                scales['shipped']=1.
            else:
                prefix=self.p.residuals(w['frames'][0],prefix_xyz,rings)
                scales['prefix']=float(np.exp(np.median(prefix)))
            for mode,scale in scales.items():
                arm=f'{label}/{rings}/{mode}'
                self.scales[k][arm]=scale
                self.pose[k][arm]=pose_pairs(pose,self.p.truth(w['frames']),scale)
                for rendering,vertices in maps.items():
                    self.pred[k][arm+'/'+rendering]=cast(vertices*scale,a['origin'],a['direction'])

    def summarize(self,out):
        evaluation=[w['id'] for w in self.p.meta['windows'] if w['split']=='evaluation']
        arms=list(self.pred[evaluation[0]])
        def collect(keys,field):
            return np.concatenate([self.data[k][field] for k in keys])
        def report(keys,arm):
            pred=np.concatenate([self.pred[k][arm] for k in keys])
            ref=collect(keys,'reference')
            oz,dz=collect(keys,'origin')[:,2],collect(keys,'direction')[:,2]
            mask=collect(keys,'frustum')
            return dict(all=stats(pred,ref,oz,dz),frustum=stats(pred[mask],ref[mask],oz[mask],dz[mask]))
        blocks={k:{arm:report([k],arm) for arm in arms} for k in evaluation}
        metrics={arm:report(evaluation,arm) for arm in arms}
        for arm in self.pose[evaluation[0]]:
            rel=np.array([self.pose[k][arm] for k in evaluation])
            for render in ('K','native'):
                metrics[arm+'/'+render]['pose_rmse_m_deg_by_pair']=np.sqrt((rel**2).mean(0)).tolist()
        bounds=oracle(collect(evaluation,'origin'),collect(evaluation,'direction'),collect(evaluation,'reference'),self.p.K,self.p.meta['size'])
        floor=100*bounds.mean()
        for arm in arms:
            if arm.endswith('/K'):
                assert metrics[arm]['all']['capped_cm']+.001>=floor
        save(out/'windows.json',dict(metrics=metrics,blocks=blocks,scales=self.scales,poses=self.pose,
              oracle_cm=floor, eval_ids=evaluation,relative_pose_pairs=['0-1','1-2','0-2'],
              signed_bias='mean log(predicted axial depth / reference axial depth), paired positive finite depths',
              rendering='target-frame pixel mesh, TL-BR triangles, first intersection at 0.7 to 30 m; no confidence rejection',
              quantiles='absolute slant-range error on finite returns; miss=1m for capped mean; successes divided by all targets'))
        arrays={f'{k}__{arm}':v for k in evaluation for arm,v in self.pred[k].items()}
        np.savez_compressed(out/'ranges.npz',**arrays)


def continuous(model,p,out):
    names=p.meta['cam0']
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.perf_counter()
    xyz,poses,ms=abot_pass(model,p,names)
    wall=(time.perf_counter()-start)*1000/len(names)
    peak=torch.cuda.max_memory_allocated()/2**30
    residuals=[p.residuals(n,x,16) for n,x in zip(names,xyz)]
    prefix=float(np.exp(np.median(np.concatenate(residuals[:10]))))
    st=np.exp([np.median(r) for r in residuals])
    scaled=poses.astype('f8')
    scaled[:,:3,3]*=prefix
    truth=p.truth(names)
    metrics=trajectory(scaled,truth)
    # Quantiles are by chronological frame index.
    quarters=[]
    for ids in np.array_split(np.arange(len(st)),4):
        logratio=np.log(st[ids]/prefix)
        quarters.append(dict(first=int(ids[0]),last=int(ids[-1]),median_scale_ratio=float(np.exp(np.median(logratio))),
                     median_signed_log_z_error=float(-np.median(logratio))))
    controls={}
    for ring in (64,16,8):
        with np.load(p.root/f'score/fast{ring}.npz') as f:
            controls[str(ring)]=trajectory(f['poses'],truth)
    save(out/'trajectory.json',dict(abot=metrics,fastlio_common_times_cam0=controls,prefix_scale=prefix,
         quarters=quarters,frames=len(names),mean_ms_per_frame_with_copy=wall,mean_step_ms=np.mean(ms),
         p90_step_ms=np.quantile(ms,.9),peak_allocated_GiB=peak,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
    np.savez_compressed(out/'trajectory.npz',timestamps=[p.meta['frames'][n]['timestamp'] for n in names],
                        raw_poses=poses,scaled_poses=scaled,T_world_cam=truth,s_t=st,ms=ms)


@torch.inference_mode()
def run(args):
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    from abot_recon.config import InferenceConfig
    from abot_recon.model import build_model
    from pi3.models.pi3x import Pi3X
    from safetensors.torch import load_file
    torch.manual_seed(1701)
    p=Packet(args.data)
    windows=Windows(p)
    runinfo=dict(gpu=torch.cuda.get_device_name(),pytorch=str(torch.__version__),cuda=torch.version.cuda,
                 dtype='bf16 autocast, fp32 geometry heads',job=os.environ['SLURM_JOB_ID'],
                 packages={k:metadata.version(k) for k in ('safetensors','accelerate','einops','torchvision')})
    cfg=InferenceConfig(checkpoint=args.abot,attention_backend='sdpa',max_frames=512,loop_closure=False)
    model=build_model(cfg).requires_grad_(False)
    assert not model.network.use_paged_kv and not model.training
    runinfo['abot_load']='strict=True'
    save(args.out/'runtime.json',runinfo)
    for w in p.meta['windows']:
        xyz,pose,_=abot_pass(model,p,w['frames'])
        windows.add(w,'abot',xyz,pose,xyz[0],[16,8],False)
    windows.summarize(args.out)
    print('ABot windows complete',flush=True)
    continuous(model,p,args.out)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print('continuous pass complete',flush=True)
    model=Pi3X()
    model.load_state_dict(load_file(str(args.pi3x)),strict=True)
    model=model.eval().requires_grad_(False).cuda()
    runinfo['pi3x_load']='strict=True'
    save(args.out/'runtime.json',runinfo)
    for w in p.meta['windows']:
        for ring in (0,16,8):
            xyz,pose=pi_pass(model,p,w['frames'],ring)
            # A singleton pass prevents bidirectional Pi3X from seeing k-1/k in the prefix fit.
            first=pi_pass(model,p,w['frames'][:1],0)[0][0] if not ring else None
            windows.add(w,'pi3x_sparse' if ring else 'pi3x_rgb',xyz,pose,first,[ring] if ring else [16,8],bool(ring))
        print('Pi3X',w['id'],flush=True)
    windows.summarize(args.out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for key in ('data','abot','pi3x','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    run(parser.parse_args())
