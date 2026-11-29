"""Aggregate the once-written ranges. All bootstrap resampling is by whole spatial block."""
import json
import numpy as np
from .common import ARMS, OUT, RINGS, SEED, get_packets, save_json
from token_field.m0.metrics import stats

CONTROLS=('permuted','spatial','decoded','lidar')
MODES=('tls','d2')
METRICS=('n','hits','coverage_pct','capped_cm','median_cm','p90_cm')

def statistics(p,ref):
    # Axial bias is unused. The four range metrics are exactly the M0 definitions.
    row=stats(p,ref,np.zeros(len(ref)),np.ones(len(ref)))
    return {k:row[k] for k in METRICS}

def opportunity(pred,comp):
    real,shuf=pred[:,3],pred[:,4]
    both=np.isfinite(real)&np.isfinite(shuf)
    flips=np.isfinite(real)^np.isfinite(shuf)
    different=both&(real!=shuf)
    return dict(n=len(comp),competing=int(comp.sum()),changed=int((flips|different).sum()),
                finite_changed=int(different.sum()),hit_miss_flips=int(flips.sum()),
                true_only_hits=int((np.isfinite(real)&~np.isfinite(shuf)).sum()),
                permuted_only_hits=int((~np.isfinite(real)&np.isfinite(shuf)).sum()))

def metrics(pred,ref,comp):
    return dict(arms={a:statistics(pred[:,i],ref) for i,a in enumerate(ARMS)},
                opportunity=opportunity(pred,comp))

def compare(blocks,draws,control):
    sums=[]; counts=[]
    for b in blocks:
        a=b['arms']
        counts.append(a['true']['n'])
        sums.append((a['true']['capped_cm']-a[control]['capped_cm'])*counts[-1])
    sums,counts=np.array(sums),np.array(counts)
    bootstrap=sums[draws].sum(1)/counts[draws].sum(1)
    return dict(delta_cm=float(sums.sum()/counts.sum()),
                ci95_cm=np.quantile(bootstrap,[.025,.975]).tolist())

def summarize():
    root=OUT/'evaluation'
    packets=get_packets('evaluation')
    assert json.loads((root/'verified.json').read_text())['passed']
    names=[p['id'] for p in packets]
    blocks={}
    data={}
    for name in names:
        folder=root/name
        with np.load(folder/'scores.npz') as f:
            data[name]=dict(f)
        blocks[name]=dict(commits={str(r):json.loads((folder/f'commit_{r}.json').read_text()) for r in RINGS},
                          metrics={},evaluation_runtime=json.loads((folder/'evaluation_runtime.json').read_text()))
    draws=np.random.default_rng(SEED).integers(len(names),size=(10000,len(names)))
    agg={}
    for mode in MODES:
        agg[mode]={}
        for r in RINGS:
            ring=str(r)
            row=agg[mode][ring]={}
            for scope in ('all','frustum'):
                packed=[]
                for name in names:
                    d=data[name]
                    keep=d['frustum'] if scope=='frustum' else np.ones(512,bool)
                    key=f'{mode}_{r}'
                    part=(d[key][keep],d['reference'][keep],d[key+'_competing'][keep])
                    packed.append(part)
                    b=metrics(*part)
                    b['delta_true_minus_control_cm']={c:b['arms']['true']['capped_cm']-b['arms'][c]['capped_cm'] for c in CONTROLS}
                    blocks[name]['metrics'].setdefault(mode,{}).setdefault(ring,{})[scope]=b
                merged=metrics(*(np.concatenate(x) for x in zip(*packed)))
                bs=[blocks[n]['metrics'][mode][ring][scope] for n in names]
                merged['paired']={c:compare(bs,draws,c) for c in CONTROLS}
                row[scope]=merged
    gates={}
    practical={}
    for r in RINGS:
        row=agg['tls'][str(r)]['all']
        a=row['arms']
        ratio=a['true']['median_cm']/a['lidar']['median_cm']
        practical[str(r)]=dict(true_minus_lidar_hit_median_pct=100*(ratio-1),
                                target_met=bool(ratio<=(1.05 if r==64 else .8)))
        if r!=64:
            paired=row['paired']
            gates[str(r)]=dict(lower_than_each={c:paired[c]['delta_cm']<0 for c in CONTROLS[:3]},
                               true_minus_permuted_upper_below_zero=paired['permuted']['ci95_cm'][1]<0)
    passed=all(all(g['lower_than_each'].values()) and g['true_minus_permuted_upper_below_zero'] for g in gates.values())
    branch=('Token content matters under the specified training-free read.' if passed else
            'Token content does not carry transferable metric correction under a training-free read; next is the disjoint-scene learned decoder probe (T1-MVV).')
    bytes_total={str(r):{a:sum(blocks[n]['commits'][str(r)]['budget_bytes'][a] for n in names) for a in ARMS} for r in RINGS}
    ex={s:json.loads((OUT/s/'extraction.json').read_text()) for s in ('development','evaluation')}
    resources=json.loads((OUT/'locked_resources.json').read_text())
    assert resources['exit']==0
    return dict(decision_rule=(OUT/'protocol.md').read_text().split('\n\n')[1],
        protocol=(OUT/'protocol.md').read_text(),primary_mode='tls',arm_order=ARMS,
        split=dict(development=json.loads((OUT/'development/verified.json').read_text()),
                   evaluation=json.loads((root/'verified.json').read_text()),evaluation_ids=names),
        historical_ceiling=dict(percent=20.49,baseline='archived 8r B7-MLS',footprint='current frustum only'),
        bootstrap=dict(seed=SEED,draws=10000,unit='paired spatial block',interval='percentile',weighting='pooled rays per resample'),
        metrics=agg,blocks=blocks,source_packets=packets,budget_sum_bytes=bytes_total,
        extraction=ex,locked_resources=resources,decision=dict(gates=gates,passed=passed,branch=branch),
        secondary_hit_median=practical,score_unit='cm',miss_cost_cm=100,
        byte_convention='standalone packed numerical arrays including keys, support, counts, anchor and spacing; derived read indices and transient workspaces excluded',
        prior_baseline_ceiling_pct=20.49)

def md(report):
    lines=[]
    def add(*items):
        lines.extend(items)
    def table(header,rows):
        add('| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|')
        for row in rows:
            add('| '+' | '.join(map(str,row))+' |')
        add('')
    a=report['metrics']
    add('','## Decision','',report['decision']['branch'],'')
    for r,g in report['decision']['gates'].items():
        test=a['tls'][r]['all']['paired']
        lo,hi=test['permuted']['ci95_cm']
        add(f"- {r}r true minus permuted was {test['permuted']['delta_cm']:+.5f} cm (95% CI {lo:+.5f} to {hi:+.5f}). True minus spatial was {test['spatial']['delta_cm']:+.5f} cm and true minus decoded was {test['decoded']['delta_cm']:+.5f} cm.")
    add('','## Paired ray scores','',
        'Each row pools 6,656 rays from 13 locked blocks. The archived current-frustum mask selects 1,104 of those rays. Hit median and p90 use finite predictions. All distance columns are in cm.','')
    for mode,label in [('tls','M0 TLS-deskewed C-camera rays · primary'),('d2','D2 per-firing rays · sensitivity')]:
        add('### '+label,'')
        rows=[]
        for r in RINGS:
            m=a[mode][str(r)]
            for arm in ARMS:
                item=[r,arm]
                for scope in ('all','frustum'):
                    met=m[scope]['arms'][arm]
                    item.extend(f'{met[k]:.4f}' if k=='capped_cm' else f'{met[k]:.2f}' for k in ('capped_cm','coverage_pct','median_cm','p90_cm'))
                rows.append(item)
        table(['Rings','Arm','All capped','Cover %','Hit med','Hit p90','Frustum capped','Cover %','Hit med','Hit p90'],rows)
    add('## Paired spatial-block intervals','','Differences are true minus control, in cm. Each cell gives the pooled difference and paired 95% interval.','')
    for mode in MODES:
        rows=[]
        for r in RINGS:
            for scope in ('all','frustum'):
                row=[mode,r,scope]
                for c in CONTROLS:
                    entry=a[mode][str(r)][scope]['paired'][c]
                    lo,hi=entry['ci95_cm']
                    row.append(f"{entry['delta_cm']:+.5f} [{lo:+.5f}, {hi:+.5f}]")
                rows.append(row)
        table(['Rays','Rings','Mask',*CONTROLS],rows)
    add('## Opportunity and permutation','','Counts use the true-arm traversal for competing residuals. A changed prediction is a finite range change or a hit/miss flip.','')
    rows=[]
    for mode in MODES:
        for r in RINGS:
            for scope in ('all','frustum'):
                q=a[mode][str(r)][scope]['opportunity']
                rows.append([mode,r,scope,q['n'],q['competing'],q['changed'],q['finite_changed'],q['hit_miss_flips']])
    table(['Rays','Rings','Mask','N','Competing','Changed','Finite changed','Hit/miss flips'],rows)
    add('## Persistent bytes and working memory','','Standalone packed bytes summed over 13 independently committed charts. Each count includes the anchor, lattice spacing, field keys and support. Residual and payload cells include counts. The geometry, true and permuted payloads use 64 float32 values per stored token cell. Exact per-block bytes and array sizes are in the JSON. Read-time indices and feature-extraction caches are working storage.','')
    table(['Rings',*ARMS],[[r,*[report['budget_sum_bytes'][str(r)][c] for c in ARMS]] for r in RINGS])
    ex=report['extraction']
    res=report['locked_resources']
    def gib(v): return v/2**30
    peak=max(x['peak_allocated'] for x in ex.values())
    reserved=max(x['peak_reserved'] for x in ex.values())
    worker=max(c['peak_rss_bytes'] for b in report['blocks'].values() for c in b['commits'].values())
    add(f"ABot processed {sum(x['frames'] for x in ex.values())} source frames. PyTorch peak allocated/reserved was {gib(peak):.2f}/{gib(reserved):.2f} GiB on cuda:0. The sampled aggregate locked process-tree RSS peaked at {gib(res['peak_sampled_process_tree_rss_bytes']):.2f} GiB (50 ms sampling, shared pages can be counted more than once). The largest field-worker lifetime RSS was {gib(worker):.2f} GiB. The locked run took {res['elapsed_s']:.1f} s, including model load, construction, both ray casts and validation.",'')
    add('## Secondary practical targets','','Relative changes compare the true-token and LiDAR-only hit medians on all nominated rays with finite predictions in the respective arm.','')
    for r,v in report['secondary_hit_median'].items():
        criterion='at least 20% lower' if r!='64' else 'at most 5% worse'
        add(f"- {r}r median changed by {v['true_minus_lidar_hit_median_pct']:+.2f}% ({criterion}, {'met' if v['target_met'] else 'missed'}).")
    add('','## Per-block all-ray deltas','','All values are true minus control in cm. Each block has 512 nominated firings.','')
    for mode in MODES:
        for r in RINGS:
            add(f'### {mode.upper()}, {r} rings','')
            rows=[]
            for name,b in report['blocks'].items():
                row=b['metrics'][mode][str(r)]['all']
                rows.append([name,*[f"{row['delta_true_minus_control_cm'][c]:+.5f}" for c in CONTROLS]])
            table(['Block',*CONTROLS],rows)
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    report=summarize()
    save_json(OUT/'t0_report.json',report)
    (OUT/'t0_summary.md').write_text((OUT/'protocol.md').read_text()+md(report))
