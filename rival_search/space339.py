import numpy as np
def whiten(reps,r,n):
    import torch
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name()
    def norm(x):return torch.nn.functional.normalize(x,dim=-1)
    def unit(x):return norm(torch.as_tensor(np.ascontiguousarray(x),device='cuda').float())
    rows=torch.tensor(r,dtype=torch.long,device='cuda')
    def calc(q,d):
        Q=norm(q);D=norm(d);A=Q[:n]@D.T
        parts=[]
        for i in range(0,len(rows),64):
            R=rows[i:i+64]
            v=A.T[R]
            direct=(Q[n+i:n+i+len(R),None]*D[R]).sum(2)
            ls=(v*60.).logsumexp(2)/60.
            parts.append(torch.stack([direct,v.amax(2),ls,direct-ls],2))
        return torch.cat(parts).cpu().numpy()
    out=[]
    for key,d,qs in reps:
        D=unit(d)
        u=D.mean(0)
        D=D-u
        a,b=torch.linalg.eigh(D.double().T@D.double())
        a=a.flip(0).clamp_min(0);b=b.flip(1).float()
        scale=((a+a.mean())/a.mean()).rsqrt().float()
        d0=(D@b)*scale
        for query in qs:
            assert len(query)==len(rows)+n
            out.append(calc(((unit(query)-u)@b)*scale,d0))
        print('SPACE',key,flush=True)
    v=np.concatenate(out,2).astype(float)
    assert v.shape==(*r.shape,20) and np.isfinite(v).all()
    return v
