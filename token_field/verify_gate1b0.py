"""Four local CPU gates. Launch with CUDA_VISIBLE_DEVICES=''."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .field import accumulate
from .gate1a_eval import Packet
from .gate1b0_pack import DEST, build
from .gate1b0_eval import atomic_json, nominal_prior, pose_error
from .se3 import se3_exp, se3_inv, se3_log, so3_exp, so3_log
from .xview_ttt import B_S, B_left, FactoredGroup, G_i, View, Warp, polish_relative_pose


def relative(a, b):
    return float((a-b).norm()/b.norm().clamp_min(1e-20))


def rank_parity():
    rng = torch.Generator().manual_seed(721)
    def rand(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=rng)
    K = torch.tensor([[336.,0,335.5],[0,336.,251.5],[0,0,1]], dtype=torch.float64)
    T = se3_exp(K.new_tensor([-.8,.12,.05,.001,.005,.01]))
    xyz = rand(7,3)
    xyz[:,2] += 9
    radii = xyz.norm(dim=-1)
    row = torch.arange(len(xyz)).repeat_interleave(4)
    cell = (row+torch.arange(4).repeat(len(xyz)))%11
    basis = SimpleNamespace(query=row, cell=cell, psi=rand(len(row),64))
    touched = cell.unique()
    dz = rand(len(touched),64)
    report = {}
    for C in (49,128,768):
        def view():
            return View(rand(504,672,1), None if C==49 else rand(36,48,C))
        source, target = view(), view()
        warp = Warp(xyz,K,source)
        mode = 'zncc' if C==49 else 'dino'
        r, J, valid = warp.target(radii,T,target,mode)
        assert valid.all()
        # Independent autograd JVP runs through the value-only sampler and normalizer.
        _, ad = torch.autograd.functional.jvp(lambda t: warp.target(t,T,target,mode,None)[0],
                                              radii, torch.ones_like(radii))
        slope = rand(len(r)).abs()+.2
        v = -J[...,0]/slope[:,None]
        sigma, conf = .4, rand(len(r)).abs()
        group = FactoredGroup.contract(basis,v,r,sigma,conf)
        dense = (-ad/slope[:,None])[row,:,None]*basis.psi[:,None]
        weight = conf/(sigma**2*(r.norm(dim=-1)/sigma).clamp_min(1))
        ix = torch.searchsorted(touched,cell)
        g = accumulate((dense.mT@r[row,:,None]).squeeze(-1)*weight[row,None],ix,len(dz))
        H = accumulate((dense.mT@dense)*weight[row,None,None],ix,len(dz))
        Jd = accumulate((dense@dz[ix,:,None]).squeeze(-1),row,len(r))
        truth = (weight[:,None]*Jd.square()).sum()
        gf,Hf = group.blocks(touched)
        actual = dict(gradient=relative(gf,g), block_hessian=relative(Hf,H),
                      directional_curvature=relative(group.curvature(touched,dz),truth),
                      normalized_feature_derivative=relative(J[...,0],ad))
        assert max(actual.values()) < 1e-12, actual
        report[C] = actual
    return report


def tangent_parity():
    xi = torch.tensor([.7,-1.2,2.5,.32,-.17,.39],dtype=torch.float64)
    T, ext = se3_exp(xi),se3_exp(xi.flip((0,))*.21)
    R, p = T[:3,:3],T[:3,3]
    S = T@ext
    a = xi[3:]
    def transform_test(d):
        trial = T.clone()
        trial[:3,:3] = R@so3_exp(d[3:])
        trial[:3,3] = p+d[:3]
        sensor = trial@ext
        return (torch.cat((sensor[:3,3]-S[:3,3],so3_log(S[:3,:3].T@sensor[:3,:3]))),
                se3_log(sensor@se3_inv(S)),
                torch.cat((d[:3],so3_log(so3_exp(a).T@so3_exp(a+d[3:])))))
    columns = []
    eps = 1e-5
    for d in eps*torch.eye(6,dtype=xi.dtype):
        columns.append([(plus-minus)/(2*eps) for plus,minus in zip(transform_test(d),transform_test(-d))])
    analytic = [B_S(R,ext[:3,:3],ext[:3,3]),B_left(R,p),G_i(a)]
    report = {key:float((torch.stack(cols,1)-exact).abs().max()) for key,cols,exact in
              zip(('B_S','B_left','G_i'),zip(*columns),analytic)}
    assert max(report.values()) < 1e-8
    return report


def real_pair(packet):
    a,b = 'cam1_0036','cam1_0037'
    K = torch.tensor(packet.K,dtype=torch.float64)
    views = [View(K.new_tensor(cv2.cvtColor(packet.rgb(k),cv2.COLOR_RGB2GRAY))[...,None]/255) for k in (a,b)]
    xyz = K.new_tensor(packet.arrays('observed/'+a+'.npz')['xyz'])
    gt = se3_inv(K.new_tensor(packet.frames[b]['T_world_cam']))@K.new_tensor(packet.frames[a]['T_world_cam'])
    initial = se3_exp(K.new_tensor([.03,0,0,0,math.radians(.4),0]))@gt
    report = dict(initial=pose_error(initial,gt), input_points=len(xyz),
                  injection='target-camera left twist, +x 3 cm and +y 0.40 deg',
                  prior='isotropic within translation and rotation: 10 cm and 1 degree standard deviations')
    for policy, distant in [('all_ranges',False),('rotation_landmarks',True)]:
        T,h = polish_relative_pose(xyz,*views,K,initial,nominal_prior(K),rotation_landmarks=distant)
        report[policy] = dict(**pose_error(T,gt), iterations=h)
    assert report['rotation_landmarks']['rotation_deg'] < .08, report
    return report


def verify(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized():
        raise RuntimeError("verification requires hidden CUDA")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    report = dict(rank_1=rank_parity(), tangents=tangent_parity())
    path = build(args.out,count=2,tiny=True)
    p = Packet(path)
    report['real_pair'] = real_pair(p)
    p.tar.close()
    subprocess.run([sys.executable,'-m','token_field.gate1b0_eval','--device','cpu','--smoke',
                    '--data',str(path),'--out',str(args.out/'smoke'),'--dino',str(args.dino)],check=True)
    result = json.loads((args.out/'smoke/gate1b0_summary.json').read_text(),
                        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    assert result['smoke'] and not result['cuda_initialized'] and len(result['windows']) == 2
    scores = result['aggregate']['tls']
    assert all(np.isfinite(r['primary']['all_ray_capped_mean_m']) and r['primary']['hits']>0 for r in scores.values())
    for record in result['windows']:
        opt = record['optimization']
        assert opt['tls']['ray_ids']==opt['tls_polished']['ray_ids'] and opt['tls']['visual_rays'] > 0
        for label in ('tls','tls_polished'):
            for steps in opt[label]['descent'].values():
                assert all(after <= before for before,after in steps)
        for view in record['depth_basin'].values():
            assert all(rec['rays']>0 for costs in view.values() for rec in costs.values())
    assert all(len(rows)==1 for rows in result['revisit'].values())
    report['smoke'] = dict(windows=len(result['windows']), arms=len(scores), tls=scores['b7_mls']['primary'],
                           visual_rays=[w['optimization']['tls']['visual_rays'] for w in result['windows']],
                           revisit_pairs=sum(map(len,result['revisit'].values())),cuda_initialized=False)
    report['cuda_initialized'] = torch.cuda.is_initialized()
    assert not report['cuda_initialized']
    atomic_json(args.out/'verification.json',report)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    if os.path.exists('/dev/nvidiactl'):
        os.execvp('bwrap',['bwrap','--bind','/','/','--dev','/dev','--',sys.executable,
                           '-m','token_field.verify_gate1b0',*sys.argv[1:]])
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEST)
    parser.add_argument('--dino',type=Path,required=True)
    verify(parser.parse_args())
