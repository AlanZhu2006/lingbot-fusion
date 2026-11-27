"""Run the original seven Phase 0 mathematical checks inside a GPU allocation."""
import os
import sys
from pathlib import Path
import torch
from token_field.train_bilevel import jsonfile, runtime


def main(output):
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    # The Phase 0 CPU CLI masks CUDA at import. Restore the Slurm assignment
    # before any device selection and leave that existing module byte-identical.
    from token_field import verify_phase0 as v
    if visible is None:
        os.environ.pop('CUDA_VISIBLE_DEVICES',None)
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = visible
    name = runtime('cuda', 0)
    print(dict(gpu=name, torch=str(torch.__version__), cuda=torch.version.cuda,
               capability=torch.cuda.get_device_capability()), flush=True)
    torch.set_default_device('cuda')
    torch.use_deterministic_algorithms(True)
    assert torch.zeros(1).is_cuda
    v.seed = torch.manual_seed
    tests = [v.test_plane,v.test_transport,v.test_locality,v.test_ray,
             v.test_meta,v.test_fusion,v.test_pggo]
    results = {}
    for index, test in enumerate(tests):
        v.seed(108 if test == v.test_pggo else 101+index)
        results[test.__name__] = test()
        print('PASS',test.__name__,flush=True)
    jsonfile(output,dict(device=name,torch=str(torch.__version__),cuda=torch.version.cuda,
                         capability=torch.cuda.get_device_capability(),tests=results,
                         oq01='external dataset excluded from procedural gate'))


if __name__=='__main__':
    main(Path(sys.argv[1]))
