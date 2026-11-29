"""Exactly two frozen ABot streaming forwards per packet. Capture point_head's actual input."""
import argparse
import resource
import sys
import time
import numpy as np
import torch
from PIL import Image
from .common import OUT, RUN, SEED, get_packets, save_json

sys.path.insert(0, str(RUN/'token-field-gate-m0/preflight-source'))
from abot_recon.config import InferenceConfig
from abot_recon.model import build_model

WEIGHTS = '/home/asus/Research/Nav-graph-blind/.workspace-assets/models/abot_recon/abot_recon.safetensors'

@torch.inference_mode()
def extract(split):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    packets = get_packets(split)
    projection = np.random.default_rng(SEED).standard_normal((1024,64),dtype=np.float32) / 8
    path = OUT/'projection.npy'
    if path.exists():
        np.testing.assert_array_equal(np.load(path), projection)
    else:
        np.save(path, projection)
    model = build_model(InferenceConfig(checkpoint=WEIGHTS, attention_backend='sdpa',
                device='cuda:0', max_frames=512, loop_closure=False)).requires_grad_(False)
    assert not model.training and not model.network.use_paged_kv
    patch = []
    boundary = []
    def decoder_hook(module, args, out):
        boundary.append(out[:,model.network.patch_start_idx:].float())
    def head_hook(module, args):
        x = args[0][0]
        assert x.shape == (1,720,1024) and torch.equal(x, boundary.pop())
        patch.append(x[0].cpu().numpy() @ projection)
    h1 = model.network.point_decoder.register_forward_hook(decoder_hook)
    h2 = model.network.point_head.register_forward_pre_hook(head_hook)
    started = time.monotonic()
    for p in packets:
        folder = OUT/split/p['id']
        assert not (folder/'features.npz').exists()
        model.reset()
        patch.clear()
        def images():
            for n in p['sources']:
                with Image.open(folder/(n+'.jpg')) as im:
                    assert im.size == (504,280)
                    x = torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1).float().div_(255.)
                yield x[None,None].to('cuda:0',torch.bfloat16)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            result = model.network.inference_stream_iter(images(),num_frames=2,output_keys=['local_points'])
        z = result['local_points'][0,...,2].float().cpu().numpy()
        feat = np.stack(patch).reshape(2,20,36,64)
        assert z.shape == (2,280,504) and (z>0).all() and np.isfinite(z).all() and np.isfinite(feat).all()
        np.savez(folder/'features.npz', z=z, projected=feat)
        print('extracted', p['id'], p['sources'], flush=True)
    h1.remove()
    h2.remove()
    save_json(OUT/split/'extraction.json', dict(frames=2*len(packets),gpu=torch.cuda.get_device_name(0),
        python=sys.executable, torch=str(torch.__version__), peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        seconds=time.monotonic()-started,source='M0 preflight-source, point_decoder spatial slice equals point_head input exactly'))

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split')
    extract(p.parse_args().split)
