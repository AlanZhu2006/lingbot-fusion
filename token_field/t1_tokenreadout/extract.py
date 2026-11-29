import time
import resource
import cv2
import numpy as np
import torch
from token_field.t0_tokenmap.extract import WEIGHTS, build_model, InferenceConfig
from .common import OUT,budget,verify_prereg,save_json,SEED
from .scenes import clips,image

@torch.inference_mode()
def extract():
    verify_prereg()
    budget(start=True)
    cv2.setNumThreads(1); torch.set_num_threads(1); torch.manual_seed(SEED)
    catalog=clips()
    save_json(OUT/'disjoint_clips.json',catalog)
    folder=OUT/'disjoint_features'
    folder.mkdir()
    projection=np.random.default_rng(SEED).standard_normal((1024,64),dtype=np.float32)/8
    np.save(OUT/'projection.npy',projection)
    model=build_model(InferenceConfig(checkpoint=WEIGHTS,attention_backend='sdpa',device='cuda:0',
          max_frames=512,loop_closure=False)).requires_grad_(False)
    assert not model.training and not model.network.use_paged_kv
    patch=[]; boundary=[]
    def tap(module,args,out):
        boundary.append(out[:,model.network.patch_start_idx:].float())
    def capture(module,args):
        x=args[0][0]
        assert x.shape==(1,720,1024) and torch.equal(boundary.pop(),x)
        patch.append(x[0].cpu().numpy()@projection)
    h1=model.network.point_decoder.register_forward_hook(tap)
    h2=model.network.point_head.register_forward_pre_hook(capture)
    for p in catalog:
        model.reset()
        patch.clear()
        def images():
            for j in (4,12):
                x=torch.from_numpy(np.ascontiguousarray(image(p,j))).permute(2,0,1).float()/255
                yield x[None,None].to('cuda:0',torch.bfloat16)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model.network.inference_stream_iter(images(),num_frames=2,output_keys=['local_points'])
        z=pred['local_points'][0,...,2].float().cpu().numpy()
        proj=np.stack(patch).reshape(2,20,36,64)
        assert np.isfinite(proj).all() and np.isfinite(z).all() and (z>0).all()
        np.savez(folder/f"{p['i']}.npz",projected=proj,z=z)
        if p['i']%20==0: print('source clips',p['i']+1, '/',len(catalog),flush=True)
    h1.remove(); h2.remove()
    save_json(OUT/'feature_receipt.json',dict(clips=len(catalog),frames=len(catalog)*2,
        gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        end_unix=time.time(),exact_point_head_input_verified=True))
if __name__=='__main__':
    extract()
