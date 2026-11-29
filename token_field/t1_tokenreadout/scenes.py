"""Enumerate only the six disjoint scenes; read source and label modalities separately."""
import numpy as np
import cv2
from token_field.m1.datasets import crop_resize
from .common import DATA,TRAIN,VAL
SIZE=(504,280)

def clips():
    result=[]
    for scene in TRAIN+VAL:
        if scene.isdigit():
            split='Training' if scene in TRAIN else 'Test'
            d=DATA/'processed_arkit'/split/scene
            with np.load(d/'new_scene_metadata.npz') as f:
                names=f['images'].astype(str)
                t=np.array([float(n[:-4].split('_')[-1]) for n in names])
                order=t.argsort()
                names=names[order]
                K=np.tile(np.eye(3),(len(t),1,1))
                K[:,0,0],K[:,1,1],K[:,0,2],K[:,1,2]=f['intrinsics'][order,2:].T
                poses=f['trajectories'][order]
            groups=np.split(np.arange(len(t)),np.flatnonzero(np.diff(t[order])>1.)+1)
        else:
            d,=sorted((DATA/'processed_ground').glob(scene+'__*'))
            names=np.array(sorted(p.stem for p in (d/'images').glob('*.jpg')))
            groups=np.split(np.arange(len(names)),np.flatnonzero(np.diff(names.astype(int))!=1)+1)
            ks=[]; ps=[]
            for n in names:
                with np.load(d/'cameras'/(n+'.npz')) as f:
                    ks.append(f['camera_intrinsics']); ps.append(f['camera_pose'])
            K,poses=np.array(ks),np.array(ps)
        for g in groups:
            for offset in range(0,len(g)-20,16):
                ids=g[offset:offset+21]
                result.append(dict(i=len(result),scene=scene,split='train' if scene in TRAIN else 'selection',
                  path=str(d),names=names[ids].tolist(),K=K[ids].tolist(),pose=poses[ids].tolist()))
    return result

def image(p,j):
    from pathlib import Path
    d=Path(p['path']); n=p['names'][j]
    path=d/'vga_wide'/n.replace('.png','.jpg') if p['scene'].isdigit() else d/'images'/(n+'.jpg')
    im=cv2.imread(str(path))
    assert im is not None
    rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    return crop_resize(rgb,np.zeros(rgb.shape[:2],'f4'),np.array(p['K'][j]),SIZE)[0]

def depth(p,j):
    from pathlib import Path
    d=Path(p['path']); n=p['names'][j]
    if p['scene'].isdigit():
        raw=cv2.imread(str(d/'lowres_depth'/n),cv2.IMREAD_UNCHANGED).astype('f4')/1000
    else:
        raw=np.load(d/'depths'/(n+'.npy'))
        raw=np.where(np.load(d/'masks'/(n+'.npy')).astype(bool)|(raw>=1000),0,raw)
    raw=np.where(np.isfinite(raw)&(raw>0),raw,0).astype('f4')
    _,dep,K=crop_resize(np.zeros(raw.shape,'u1'),raw,np.array(p['K'][j]),SIZE)
    return dep,K.astype(float)
