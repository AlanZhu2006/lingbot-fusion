"""CPU and CUDA checks for the page writer and the exact retrieval boundary."""
import numpy as np
import torch
from . import s21_memory as mem, stream


def checks(device):
    rng=torch.Generator().manual_seed(2071)
    def rand(shape):
        return torch.randn(shape,generator=rng).to(device)
    def compare(name,actual,reference,dtype):
        e=(actual.float()-reference.float()).abs().max().item()
        mag=reference.float().abs().max().item()
        cap=max(1e-5,1e-5*mag) if dtype=="FP32" else 0.02*mag
        row=dict(check=name,max_abs=e,reference_max=mag,relative=e/mag if mag else None,allowed=cap)
        assert e<=cap,row
        return row
    device=torch.device(device)
    poses=np.tile(np.eye(4),(145,1,1))
    poses[:,:3,3]=np.arange(145)[:,None]
    chosen,keys=mem.retrieval(poses)
    assert (chosen[:87]==-1).all() and chosen[87]==0 and chosen[103]==1
    changed=poses.copy(); changed[104:,:3,3]=999
    np.testing.assert_array_equal(mem.retrieval(changed)[0][:105],chosen[:105])
    bad=poses.copy(); bad[104]=np.nan
    assert mem.retrieval(bad,True)[0][104]==-1
    rows=[]
    with mem.accurate(device):
        k,v,q=[rand((2,n,64)).bfloat16() for n in (24,24,48)]
        ck,cv,b,_=mem.cluster(k,v,6)
        ck2,cv2,b2,_=mem.cluster(k,v,6)
        assert torch.equal(ck,ck2) and torch.equal(b,b2) and torch.equal(cv,cv2)
        assert torch.equal(mem.corrected(cv,torch.zeros_like(cv)),cv)
        ks,vs,bs,_=mem.cluster(k,v,24)
        assert torch.equal(ks,k) and torch.equal(vs,v) and (bs==0).all()
        live_k,live_v=[rand((2,17,64)).bfloat16() for _ in range(2)]
        live=stream.partial(q[None],live_k[None],live_v[None])
        merged=mem.reader(q[None],live,(ck[None],cv[None],b[None,:,None]))
        zero=mem.reader(q[None],live,(ck[None],mem.corrected(cv,torch.zeros_like(cv))[None],b[None,:,None]))
        assert torch.equal(merged,zero)
        raw_result=mem.reader(q[None],live,(k[None],v[None],None))
        single=mem.reader(q[None],live,(ks[None],vs[None],bs[None,:,None]))
        def dense(q,keys,values,bias=None):
            l=(q.float() @ keys.float().transpose(-1,-2))/8
            if bias is not None: l=l+bias[:,None]
            return l.softmax(-1) @ values.float(),l.logsumexp(-1)
        joined_keys=torch.cat((live_k,k),1); joined_values=torch.cat((live_v,v),1)
        total,lt=dense(q,joined_keys,joined_values)
        part,lp=dense(q,k,v)
        rows.append(compare("singleton actual read vs FP32 raw",single[0],total,"BF16"))
        rows.append(compare("raw split vs FP32 raw",raw_result[0],total,"BF16"))
        # Dropping exactly-zero bias routes singleton slots through the same raw kernel.
        assert torch.equal(mem.reader(q[None],live,(ks[None],vs[None],None)),raw_result)
        x,y=mem.residual_rows(total,lt,part,lp,q,ck,cv,b)
        keys0=torch.cat((live_k,ck),1); values0=torch.cat((live_v,cv),1)
        bias0=torch.cat((torch.zeros(2,17,device=device),b),1)
        base,_=dense(q,keys0,values0,bias0)
        rows.append(compare("fixed-complement Ostar - O0",y,total-base,"FP32"))
        delta=rand(cv.shape)
        fitted,_=dense(q,keys0,torch.cat((live_v,cv.float()+delta),1),bias0)
        rows.append(compare("combined-read linear design",x@delta,fitted-base,"FP32"))
        # Exactly rank-deficient column and singular values straddling the FP32 default cutoff.
        u=torch.linalg.qr(rand((2,128,6))).Q
        a=u * torch.tensor([1.,.5,.2,.1,2e-6,0.],device=device)
        yy=rand((2,128,4))
        actual,rank=mem.solve_design(a,yy)
        expected=torch.linalg.pinv(a)@yy
        assert (rank==4).all()
        rows.append(compare("rank-deficient minimum-norm write",actual,expected,"FP32"))
        check_o,check_z=mem.fp32_read(q[None],joined_keys[None],joined_values[None])
        rows.append(compare("FP32 teacher output",check_o[0],total,"FP32"))
        rows.append(compare("FP32 teacher LSE",check_z[0],lt,"FP32"))
    return dict(device=str(device),zero_correction_bitwise=True,singleton_payload_bitwise=True,
                singleton_zero_bias_raw_kernel_bitwise=True,paired_clustering_identical=True,
                first_eligible=87,queries_per_source=36603,discrepancies=rows)


if __name__=="__main__":
    import json
    print(json.dumps(checks("cpu"),indent=2))
