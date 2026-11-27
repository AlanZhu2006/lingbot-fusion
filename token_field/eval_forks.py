"""Evaluate a frozen checkpoint on independent scenes with matched causal forks."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from .episodes import TEST, episode
from .phase1 import Model, ARMS
from .train_bilevel import runtime, jsonfile

BASE, _, FULL, LIDAR, SHUFFLE = ARMS


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def delta(a, b):
    return {k: None if a[k] is None or b[k] is None else a[k]-b[k] for k in a}


def compare(scene, ref):
    a, b = [scene['arms'][k] for k in (FULL, ref)]
    dif = delta(a['metrics'], b['metrics'])
    pairs = [(x,y) for x,y in zip(a['range_errors_cm'], b['range_errors_cm'])
             if x is not None and y is not None]
    dif['common_rays'] = len(pairs)
    for i, key in enumerate(('full_common_mae_cm', 'reference_common_mae_cm')):
        dif[key] = float(np.mean([pair[i] for pair in pairs])) if pairs else None
    return dif


def estimate(x, draws):
    if any(v is None for v in x):
        return dict(mean=None, ci95=None)
    x = np.asarray(x)
    return dict(mean=float(x.mean()), ci95=np.quantile(x[draws].mean(1), [.025,.975]).tolist())


def improvement(a, b, draws):
    if any(v is None for v in a+b) or min(b) <= 0:
        return dict(pct=None, ci95=None)
    a,b = np.asarray(a), np.asarray(b)
    return dict(pct=float(100*(1-a.mean()/b.mean())),
                ci95=np.quantile(100*(1-a[draws].mean(1)/b[draws].mean(1)), [.025,.975]).tolist())


def summarize(scenes):
    draws = np.random.default_rng(828).integers(len(scenes), size=(4000,len(scenes)))
    arms, contrasts, gains = {}, {}, {}
    keys = scenes[0]['arms'][FULL]['metrics']
    for arm in ARMS:
        arms[arm] = {k: estimate([s['arms'][arm]['metrics'][k] for s in scenes], draws)
                     for k in keys}
        if arm == FULL:
            continue
        diffs = [s['full_minus_reference'][arm] for s in scenes]
        contrasts[arm] = {k: estimate([d[k] for d in diffs], draws) for k in keys}
        gains[arm] = dict(range_mae=improvement([d['full_common_mae_cm'] for d in diffs],
                                                [d['reference_common_mae_cm'] for d in diffs], draws),
                          weak_axis=improvement([s['arms'][FULL]['metrics']['weak_axis_cm'] for s in scenes],
                                                [s['arms'][arm]['metrics']['weak_axis_cm'] for s in scenes], draws))
    def beats(ref, threshold, strict=False):
        gains_pct = [x['pct'] for x in gains[ref].values()]
        return all(x is not None and (x>threshold if strict else x>=threshold) for x in gains_pct)
    metrics = arms[FULL]
    med = metrics['range_median_cm']['mean']
    checks = dict(median_range=med is not None and med<=5,
                  coverage=metrics['coverage_pct']['mean']>=80,
                  gain_vs_feedforward=beats(BASE, 15), beats_shuffled=beats(SHUFFLE, 0, True),
                  beats_lidar_only=beats(LIDAR, 0, True))
    for k in ('translation_cm', 'rotation_deg'):
        checks['healthy_'+k] = (metrics['healthy_'+k]['mean'] <=
                                1.05*metrics['prior_healthy_'+k]['mean'])
    return dict(schema_version=1, scene_ids=[s['scene_id'] for s in scenes], arms=arms,
                full_minus_reference=contrasts, gains_pct=gains, checks=checks,
                verdict='GO' if all(checks.values()) else 'NO-GO',
                protocol=dict(scene_weight='equal; median threshold uses mean of scene medians',
                              range_gain='mean absolute error on pairwise-common supported rays',
                              bootstrap='paired scene resampling, 4000 draws, percentile 95%',
                              gate='point estimates; both range MAE and weak-axis error for each control',
                              healthy_prior='procedural point-to-plane odometry surrogate',
                              zero_hits='null error and failed corresponding gate'))


@torch.no_grad()
def evaluate(args):
    runtime(args.device, 3107)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = Model().to(args.device).eval()
    model.load_state_dict(state['model'])
    scenes = []
    for scene_id in TEST[:args.test_scenes]:
        ep = episode(scene_id, args.device)
        fork = model.prepare(ep)
        def state_hash():
            return digest([fork.initial.centers, fork.initial.tokens, fork.base.centers,
                           fork.base.tokens, ep.b.pose, ep.b.points, ep.b.features, ep.b.rgb,
                           ep.weak.prior, ep.healthy.prior, ep.ray_dirs])
        s = dict(scene_id=scene_id, shared_state_sha256=state_hash(), arms={})
        for arm in ARMS:
            chart = model.commit(fork, ep, arm)
            s['arms'][arm] = model.score(fork, chart, ep, controls=True)
            if state_hash() != s['shared_state_sha256']:
                raise RuntimeError('Fork modified the common state')
        s['full_minus_reference'] = {ref: compare(s,ref) for ref in ARMS if ref != FULL}
        scenes.append(s)
    summary = summarize(scenes)
    summary['checkpoint_step'] = state['step']
    summary['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.oq01_root:
        from .oq01_forks import evaluate_oq01
        summary['oq01'] = evaluate_oq01(args.oq01_root, model, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    jsonfile(args.output/'eval_scenes.json', dict(schema_version=1, scenes=scenes))
    jsonfile(args.output/'eval_summary.json', summary)
    print(summary['verdict'], summary['checks'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--test-scenes', type=int, choices=range(1, len(TEST)+1), default=len(TEST))
    p.add_argument('--oq01-root', type=Path, help='Optional Oxford repository/data root')
    evaluate(p.parse_args())
