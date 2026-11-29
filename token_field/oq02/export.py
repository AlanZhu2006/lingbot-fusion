"""Torch-only wrapper around the Stage-0 streaming export."""
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
from lingbot_map2.models.gcr_stream import load_model
from token_field.stage0_lingbot_v2.eval_lingbot_v2 import rgb_from_tar, run_sdpa_sequence


def main():
    packet, destination, weights = map(Path, sys.argv[1:])
    with tarfile.open(packet) as tar:
        meta = json.load(tar.extractfile('manifest.json'))
        ids = meta['cam0']
        rgb = [rgb_from_tar(tar, f'rgb/{key}.jpg') for key in ids]
    model = load_model(weights/'model_weights.pt', config=weights/'config.json', device='cuda:0',
                       depth=True, compile=False, max_frames=4096)
    types = dict(poses_c2w='f4', depths='f2', depth_confs='f2', Ks='f4', layer11='f2')
    for A in (8, 1):
        target = destination / f'oq02_A{A}.npz'
        if target.exists():
            continue
        run = run_sdpa_sequence(model._native, rgb, np.asarray(meta['K'], dtype='f4'),
                                scale_frames=A, window=64, size_wh=(512,288), device=model.device)
        arrays = {key: run[key].astype(dtype) for key,dtype in types.items()}
        for key, shape in dict(poses_c2w=(4,4), depths=(288,512), depth_confs=(288,512), Ks=(3,3), layer11=(21,1024)).items():
            assert arrays[key].shape == (len(ids),*shape)
        # Keep the archived array schema while enforcing evaluator-only GT access.
        arrays['truth'] = np.full((len(ids),4,4), np.nan, dtype='f4')
        with tempfile.NamedTemporaryFile(dir=destination, prefix=f'.A{A}.', delete=False) as fp:
            np.savez_compressed(fp, **arrays)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(fp.name,target)
        fd=os.open(destination,os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        print(target.name, len(ids), run['ms_per_frame'], flush=True)


if __name__ == '__main__':
    main()
