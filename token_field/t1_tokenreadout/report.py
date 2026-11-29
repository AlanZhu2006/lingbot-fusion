"""Paired all-ray and frustum scores, with percentile resampling over whole blocks."""
import numpy as np
from token_field.t0_tokenmap.report import statistics
from token_field.t0_tokenmap.common import OUT as T0
from .common import OUT,ARMS,SEEDS,RINGS,TRAIN,VAL,SEED,load,save_json,digest

def summarize():
    receipt=load(OUT/'locked_receipt.json')
    names=receipt['blocks']
    blocks={name:{} for name in names}
    data={}
    for n in names:
        with np.load(OUT/'locked_ranges'/(n+'.npz')) as f: data[n]=dict(f)
    draws=np.random.default_rng(SEED).integers(13,size=(10000,13))
    metrics={}; gate={}; guard={}
    for mode in ('tls','d2'):
        for r in RINGS:
            for si,seed in enumerate(SEEDS):
                key=f'{mode}_{r}_{seed}'
                metrics[key]={}
                for mask in ('all','frustum'):
                    preds=[]; refs=[]; costs=[]; ns=[]
                    for n in names:
                        f=data[n]
                        ix=f['frustum'] if mask=='frustum' else slice(None)
                        pred=f[f'{mode}_{r}'][ix,3*si:3*si+3]
                        ref=f['reference'][ix]
                        preds.append(pred); refs.append(ref)
                        cost=np.where(np.isfinite(pred),np.minimum(1,abs(pred-ref[:,None])),1)*100
                        costs.append(cost.sum(0)); ns.append(len(ref))
                        a=blocks[n].setdefault(key,{})
                        a[mask]=dict(arms={arm:statistics(pred[:,j],ref) for j,arm in enumerate(ARMS)},
                           T_minus_G_cm=float((cost[:,1]-cost[:,0]).mean()),
                           T_minus_S_cm=float((cost[:,1]-cost[:,2]).mean()))
                    p,ref,c,ns=np.concatenate(preds),np.concatenate(refs),np.stack(costs),np.array(ns)
                    pair={}
                    for j,arm in ((0,'G'),(2,'S')):
                        diff=c[:,1]-c[:,j]
                        dist=diff[draws].sum(axis=1)/ns[draws].sum(axis=1)
                        pair[arm]=dict(delta_cm=float(diff.sum()/ns.sum()),
                                      ci95_cm=np.quantile(dist,[.025,.975]).tolist())
                    metrics[key][mask]=dict(arms={arm:statistics(p[:,j],ref) for j,arm in enumerate(ARMS)},paired=pair)
                if mode=='tls' and r in (4,8):
                    comp=metrics[key]['all']['paired']
                    gate[key]=dict(T_below_G=comp['G']['delta_cm']<0,T_below_S=comp['S']['delta_cm']<0,
                                   T_G_CI_below_zero=comp['G']['ci95_cm'][1]<0)
    t0=load(T0/'t0_report.json')
    lid=t0['metrics']['tls']['64']['all']['arms']['lidar']['median_cm']
    for seed in SEEDS:
        v=metrics[f'tls_64_{seed}']['all']['arms']['T']['median_cm']
        guard[str(seed)]=dict(T_hit_median_cm=v,T0_lidar_hit_median_cm=lid,
                            change_pct=100*(v/lid-1),met=v<=1.05*lid)
    passed=all(all(row.values()) for row in gate.values())
    decision=('Learned token readout earns its place.' if passed else
              'Store metric geometry explicitly in the LIN-SLAM field and reserve tokens for place recognition and loop proposal.')
    freeze=load(OUT/'model_freeze.json')
    allrows=load(OUT/'rows.json')['charts']; clips=load(OUT/'disjoint_clips.json')
    scenes={}
    histories=load(OUT/'training_histories.json')
    for s in TRAIN+VAL:
        rows=[r for r in allrows if r['scene']==s]
        scenes[s]=dict(role='fit' if s in TRAIN else 'selection',
            clips=sum(p['scene']==s for p in clips),charts=len(rows),empty_charts=sum(r['kept']==0 for r in rows),
            eligible=sum(r['eligible'] for r in rows),cached=sum(r['kept'] for r in rows))
    rule=(OUT/'preregistration.md').read_text().split('\n\n')[1]
    return dict(decision_rule=rule,pass_gate=passed,branch=decision,gates=gate,dense_guard=guard,metrics=metrics,
                per_block=blocks,bootstrap=dict(draws=10000,seed=SEED,unit='spatial block',interval='percentile'),
                arm_order=[f'{s}_{a}' for s in SEEDS for a in ARMS],scenes=scenes,model_freeze=freeze,
                histories=histories,extraction=load(OUT/'feature_receipt.json'),locked_receipt=receipt,
                max_prepare_worker_rss=load(OUT/'rows.json')['max_worker_lifetime_rss_bytes'],
                validation_objective='equal-scene mean later-C projective signed-distance smooth-L1 (metres)',
                locked_inputs_open_unix=load(OUT/'locked_open.json')['open_unix'],
                representation='frozen ABot point_decoder; 64D projected full spatial patches',frustum_rays=1104,
                all_rays=6656,miss_charge_cm=100,prereg_sha256=digest(OUT/'preregistration.md'))

def markdown(r):
    lines=['# T1-MVV learned token readout','',r['decision_rule'],'','## Decision','',r['branch'],'']
    def table(head,rows):
        lines.extend(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|'])
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        lines.append('')
    lines.extend(['Primary results use 6,656 nominated physical firings from 13 blocks. Negative differences favor T. The 95% percentile intervals use 10,000 paired spatial-block resamples.',''])
    def pair(v):
        lo,hi=v['ci95_cm']; return f"{v['delta_cm']:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    for mode,title in [('tls','TLS-deskewed target-camera rays'),('d2','D2 per-firing pose sensitivity')]:
        lines.extend(['## '+title,''])
        for mask in ('all','frustum'):
            lines.extend([('All-ray' if mask=='all' else 'Current-frustum (1,104 rays)')+' capped means and differences in cm.',''])
            rows=[]
            for rcount in RINGS:
                for s in SEEDS:
                    m=r['metrics'][f'{mode}_{rcount}_{s}'][mask]
                    rows.append([rcount,s,*[f"{m['arms'][a]['capped_cm']:.4f}" for a in ARMS],pair(m['paired']['G']),pair(m['paired']['S'])])
            table(['Rings','Seed','G','T','S','T − G [95% CI]','T − S [95% CI]'],rows)
    lines.extend(['## 64r guard',''])
    for s,g in r['dense_guard'].items():
        lines.append(f"- Seed {s} had a true-token hit median of {g['T_hit_median_cm']:.3f} cm against {g['T0_lidar_hit_median_cm']:.3f} cm for T0 LiDAR ({g['change_pct']:+.2f}%). The 5% guard {'passed' if g['met'] else 'failed'}.")
    f=r['model_freeze']
    lines.extend(['','## Fit and selection','',
         f"All six models used {f['parameters']:,} trainable parameters and {f['steps']} AdamW steps. The common validation-selected checkpoint was step {f['selected_step']}. The source clips supplied two ABot frames each. The three-ring chart count includes each triplet at 4r, 8r and 64r.",''])
    table(['Scene','Use','Clips','Charts','Empty','Cached supervised points'],[[k,v['role'],v['clips'],v['charts'],v['empty_charts'],f"{v['cached']:,}"] for k,v in r['scenes'].items()])
    rows=[]
    for name,history in r['histories'].items():
        row=next(x for x in history if x['step']==f['selected_step'])
        rows.append([name,*[f"{row['selection_scenes'][s]:.6f}" for s in VAL],f"{row['selection_mean']:.6f}"])
    table(['Fit','Office loss (m)','ARKit Test loss (m)','Scene mean (m)'],rows)
    lines.extend([f"Feature preparation through checkpoint freeze took {f['total_training_wall_s']:.1f} s of the 10,800 s limit. Dataset loading, the six fits and checkpoint selection took {f['optimizer_wall_s']:.1f} s. Peak PyTorch allocation during fitting was {f['peak_gpu_allocated_bytes']/2**30:.2f} GiB. Frozen ABot extraction peaked at {r['extraction']['peak_gpu_allocated_bytes']/2**30:.2f} GiB. Largest preparation-worker lifetime RSS was {r['max_prepare_worker_rss']/2**30:.2f} GiB.",'',
         'Every arm received the same local LiDAR and decoded-depth features, including the 64-D pooled depth patch. S used permuted token cells during fitting, selection and testing. Each chart used only observations through B. Ground-truth C depth supplied signed-distance labels on disjoint scenes. OQ01 targets were opened after checkpoint selection. The direct evidence covers this projected ABot representation and readout. Place-recognition performance was outside this experiment.','',
         '## Coverage and hit errors','','Columns give coverage in percent and median/p90 finite slant-range errors in cm.',''])
    for mode in ('tls','d2'):
        rows=[]
        for count in RINGS:
            for s in SEEDS:
                for arm in ARMS:
                    m=r['metrics'][f'{mode}_{count}_{s}']
                    row=[mode,count,s,arm]
                    for mask in ('all','frustum'):
                        v=m[mask]['arms'][arm]
                        row.extend(f'{v[k]:.3f}' for k in ('coverage_pct','median_cm','p90_cm'))
                    rows.append(row)
        table(['Rays','Rings','Seed','Arm','All cov','Hit med','Hit p90','Frustum cov','Hit med','Hit p90'],rows)
    lines.extend(['## Paired all-ray differences by block','','Every cell gives T − G / T − S in cm. The JSON also includes absolute per-block scores for each arm, seed and mask.',''])
    for mode in ('tls','d2'):
        for seed in SEEDS:
            rows=[]
            for n,block in r['per_block'].items():
                row=[n]
                for count in RINGS:
                    z=block[f'{mode}_{count}_{seed}']['all']
                    row.append(f"{z['T_minus_G_cm']:+.4f} / {z['T_minus_S_cm']:+.4f}")
                rows.append(row)
            lines.extend([f'### {mode.upper()}, seed {seed}',''])
            table(['Block','4r','8r','64r'],rows)
    return '\n'.join(lines)+'\n'

if __name__=='__main__':
    report=summarize()
    save_json(OUT/'t1_report.json',report)
    (OUT/'t1_summary.md').write_text(markdown(report))
