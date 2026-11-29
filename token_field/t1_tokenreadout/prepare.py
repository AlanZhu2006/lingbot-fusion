"""Construct source charts on the disjoint scenes; attach C supervision only after commitment."""
from concurrent.futures import ProcessPoolExecutor
import resource
import time
import cv2
import numpy as np
from token_field.stage0_implicit.scalar_field import SharedScalarField,_pack
from token_field.t0_tokenmap.writer import ResidualWriter,compact,group,pooled_depth,pixel_rays
from .common import OUT,H,RINGS,SEED,load,save_json,budget,transform,verify_prereg
from .scenes import depth
from .read import ReadChart

def sensor(dep,K):
    v,u=np.nonzero(dep>0)
    ray=pixel_rays(u,v,K)
    norm=np.linalg.norm(ray,axis=1)
    unit=ray/norm[:,None]
    rho=dep[v,u]*norm
    elev=np.rad2deg(np.arcsin(-unit[:,1]))
    beams=np.linspace(-45.,45.,64)
    ring=np.searchsorted((beams[1:]+beams[:-1])/2,elev)
    az=np.rint(np.rad2deg(np.arctan2(unit[:,0],unit[:,2]))/.4).astype(int)%900
    ok=(abs(elev-beams[ring])<=np.rad2deg(np.arctan(.5/K[1,1])))&(rho>=.7)&(rho<=30.)
    ids=np.flatnonzero(ok)
    order=ids[np.argsort(rho[ids],kind='stable')]
    _,first=np.unique(ring[order]*900+az[order],return_index=True)
    take=order[first]
    return dict(uv=v[take]*dep.shape[1]+u[take],rho=rho[take],dirs=unit[take],ring=ring[take],
                z=dep[v[take],u[take]])

def source(p,z,tau,Ks,local,obs,rings):
    lr=[]
    for zi,j in zip(z,(4,12)):
        s=obs[j]; keep=s['ring']%(64//rings)==0
        lr.append(np.log(s['z'][keep].astype(float))-np.log(zi.ravel()[s['uv'][keep]].astype(float)))
    logs=np.concatenate(lr)
    if not len(logs):
        return None,0
    scale=np.exp(np.median(logs))
    field=SharedScalarField(H)
    keys=[]; features=[]
    for i,j in enumerate((4,12)):
        K=Ks[j]; T=local[j]
        dep=z[i].astype(float)*scale
        v,u=np.indices(dep.shape)
        rays=pixel_rays(u,v,K); lens=np.linalg.norm(rays,axis=-1)
        rho=dep*lens; keep=(rho>=.7)&(rho<=30.)
        dirs=rays[keep]@T[:3,:3].T/lens[keep,None]
        if len(dirs):
            field.integrate_rays(np.broadcast_to(T[:3,3],dirs.shape),dirs,rho[keep])
        patches=dep.reshape(20,14,36,14).transpose(0,2,1,3)
        v,u=np.indices((20,36))
        y=pixel_rays(14*u+6.5,14*v+6.5,K)*patches[...,6:8,6:8].mean((-1,-2))[...,None]
        distance=np.linalg.norm(y,axis=-1)
        keep=(distance>=.7)&(distance<=30.)
        keys.append(_pack(np.floor(transform(y[keep],T)/H).astype('i8')))
        features.append(np.concatenate((tau[i],pooled_depth(patches)),axis=-1)[keep])
    tk,counts,mean=group(np.concatenate(keys),np.concatenate(features))
    lidar=ResidualWriter(field)
    for j,s in enumerate(obs):
        keep=s['ring']%(64//rings)==0
        if not keep.any(): continue
        T=local[j]
        dirs=s['dirs'][keep]@T[:3,:3].T
        lidar.integrate_rays(np.broadcast_to(T[:3,3],dirs.shape),dirs,s['rho'][keep])
    rk,rc,e=group(np.concatenate(lidar.keys),np.concatenate(lidar.values)[:,None])
    a=dict(h=np.array(H),anchor=np.array(p['pose'][4]),**compact(field,'depth'),**compact(lidar,'lidar'),
           token_key=tk,token_count=counts,true=mean[:,:64].astype('f4'),decoded=mean[:,64:].astype('f4'),
           residual_key=rk,residual_count=rc,residual=e[:,0])
    return ReadChart(a),float(scale)

def samples(p,chart,C):
    dep,K=depth(p,20)
    v,u=np.nonzero(dep>0)
    ray=pixel_rays(u,v,K)
    length=np.linalg.norm(ray,axis=1)
    rho=dep[v,u]*length
    candidates=np.flatnonzero((rho>=.7)&(rho<=30))
    sel=np.random.default_rng(SEED+p['i']).choice(candidates,min(4096,len(candidates)),replace=False)
    rho=rho[sel]
    dirs=(ray[sel]/length[sel,None])@C[:3,:3].T
    t=np.column_stack([rho+d*H for d in (-3,-1.5,-.75,0,.5)]+
                [.5+k*(rho-2*H-.5) for k in (.35,.65,.85)])
    points=C[:3,3]+t[...,None]*dirs[:,None,:]
    ok=(t>=.7)&(t<=30)
    f,dom,g,tau=chart.features(points[ok])
    target=np.clip((rho[:,None]-t)[ok],-2*H,2*H)[dom==2]-f[dom==2]
    return np.column_stack((g,tau,target.astype('f4')))

def process(p):
    cv2.setNumThreads(1)
    folder=OUT/'disjoint_rows'
    with np.load(OUT/'disjoint_features'/f"{p['i']}.npz") as f:
        z,tau=f['z'],f['projected']
    obs=[]; Ks=[]
    for j in range(13):
        dep,K=depth(p,j)
        obs.append(sensor(dep,K)); Ks.append(K)
    local=np.linalg.inv(np.array(p['pose'][4]))@np.array(p['pose'],dtype=float)
    records=[]
    for r in RINGS:
        chart,scale=source(p,z,tau,Ks,local,obs,r)
        rows=samples(p,chart,local[20]) if chart is not None else np.empty((0,206),'f4')
        assert rows.shape[1]==206 and np.isfinite(rows).all()
        count=len(rows)
        if count>8192:
            rng=np.random.default_rng([SEED,p['i'],r])
            rows=rows[rng.choice(count,8192,replace=False)]
        np.save(folder/f"{p['i']}_{r}.npy",rows)
        records.append(dict(clip=p['i'],scene=p['scene'],split=p['split'],rings=r,scale=scale,
                            eligible=count,kept=len(rows)))
    if p['i']%10==0: print('charted clip',p['i'],p['scene'],flush=True)
    return records,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024

def main():
    verify_prereg(); budget()
    catalog=load(OUT/'disjoint_clips.json')
    (OUT/'disjoint_rows').mkdir()
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(process,catalog))
    save_json(OUT/'rows.json',dict(charts=[x for records,_ in results for x in records],
        max_worker_lifetime_rss_bytes=max(r for _,r in results),end_unix=time.time()))
if __name__=='__main__':
    main()
