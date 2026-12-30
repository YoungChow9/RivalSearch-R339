import numpy as np
def corrections(X,s,weights,keys=('context','self')):
    import torch
    from torch import nn
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    assert 'A100' in torch.cuda.get_device_name(0) and torch.cuda.device_count()==1
    A=torch.as_tensor(X,device='cuda',dtype=torch.float64)
    u,scale,rms=[torch.as_tensor(weights[k],device='cuda') for k in ['u','scale','rms']]
    a=A-A.mean(1,keepdim=True)
    p=torch.as_tensor(s,device='cuda',dtype=torch.float32).log_softmax(1).clamp_min(-12)/6
    Z=torch.cat([((A-u)/scale).clamp(-4,4).float(),(a/rms).clamp(-4,4).float(),p],dim=2)
    mask=torch.eye(64,device='cuda',dtype=torch.bool)
    class Residual(nn.Module):
        def __init__(self,attend):
            super().__init__()
            self.attend=attend
            self.embed=nn.Sequential(nn.Linear(Z.shape[-1],48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.15))
            self.qkv=nn.Linear(48,48)
            self.head=nn.Sequential(nn.Linear(80,32),nn.SiLU(),nn.Dropout(.10),nn.Linear(32,2))
            nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
        def forward(self,z,p):
            h=self.embed(z);q,k,v=self.qkv(h).chunk(3,dim=2)
            if self.attend:
                logits=q@k.transpose(1,2)/4.+p[:,:,1].unsqueeze(1)*3.
                aux=logits.masked_fill(mask,-torch.inf).softmax(2)@v
            else:aux=v
            return self.head(torch.cat([h,aux,aux*v],2)).tanh()*2.
    out={}
    with torch.no_grad():
        for key in keys:
            mdl=Residual(key=='context').eval().cuda()
            runs=[]
            for seed in [308,309,310,311]:
                params={k:torch.as_tensor(weights[f'{key}_{seed}_{k}']) for k in mdl.state_dict()}
                mdl.load_state_dict(params,strict=True)
                runs.append(torch.cat([mdl(Z[i:i+128],p[i:i+128]) for i in range(0,len(Z),128)]).cpu().numpy().astype(float))
            out[key]=np.mean(runs,axis=0)
    return out

