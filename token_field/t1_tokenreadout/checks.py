import torch
from .model import MLP
def check():
    torch.manual_seed(1701)
    model=MLP()
    geom=torch.ones(5,77)
    zero=torch.zeros(5,64)
    out=model(geom,zero)
    assert torch.equal(out,torch.zeros(5))
    # Keep the constant trainable in every parameterization.
    assert model.offset.requires_grad and model.offset.shape==(64,)
    assert sum(p.numel() for p in model.parameters())==11265
if __name__=='__main__':
    check()

def field_checks():
    import numpy as np
    from token_field.stage0_implicit.scalar_field import _pack
    from token_field.t0_tokenmap.chart import cast
    from .read import LearnedChart
    from .common import H
    coords=np.indices((5,5,22)).reshape(3,-1).T-2
    key=_pack(coords)
    values=1.95-coords[:,2]*H
    scalar={name+suffix:data for name in ['depth','lidar'] for suffix,data in
        [('_key',key),('_value',values),('_weight',np.ones_like(values))]}
    tk=_pack(np.array([[0,0,9],[0,0,10],[0,1,9],[1,0,9],[1,1,9]]))
    rng=np.random.default_rng(725)
    a=dict(h=H,anchor=np.eye(4),**scalar,token_key=tk,true=rng.normal(size=(len(tk),64)).astype('f4'),
           decoded=rng.uniform(1,3,(len(tk),64)).astype('f4'),residual_key=tk,residual=np.zeros(len(tk)))
    chart=LearnedChart(a,[MLP().eval() for _ in range(6)])
    pt=np.array([[.1,.1,1.9],[.1,.1,1.5]])
    f,dom,g,t=chart.features(pt)
    np.testing.assert_allclose(g[:,1:4],[[0,0,-1],[0,0,-1]],atol=1e-6)
    np.testing.assert_allclose(f,g[:,0]*H,atol=1e-6)
    assert dom.tolist()==[2,2] and not np.array_equal(t[0,:64],t[0,64:])
    # Missing-depth and missing-residual neighborhoods have separate paths.
    outside=chart.features(np.array([[300.,0.,0.]]))
    assert outside[1].tolist()==[0] and outside[2].shape==(0,77)
    empty=chart.features(np.array([[.11,.11,.5]]))
    assert empty[1].tolist()==[2] and empty[2][0,10:12].tolist()==[0.,0.]
    dst,op=cast(chart,np.array([[.11,.11,0],[.11,.11,.32]]),np.array([[0.,0.,1.],[0.,0.,1.]]))
    np.testing.assert_allclose(dst,np.broadcast_to([[1.95],[1.63]],(2,6)),atol=.00626)
    assert np.all(dst==dst[:,:1])
    print('zero readout, feature order, scalar gradient, shuffling and per-origin fallback-domain contracts passed')

if __name__=='__main__':
    field_checks()
