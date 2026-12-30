"""Fresh exact ranking from R339 encoder outputs. No qrels or cached orders."""
from encode339 import sha,inputs,load,save,Path,os,np,fcntl,subprocess
def compute(index,req,bank,docs):
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(3)
    tq=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda')
    norm=lambda x:torch.nn.functional.normalize(tq(x).float(),dim=1)
    n=len(bank);m=len(req['queries']);k=req['k'];u=n+m
    qi=sorted(req['queries']);names=sorted(docs);lookup=dict(zip(names,range(len(names))))
    assert len(names)>=k+1 and k>=64 and n>=8
    raw=index('g','.native')
    q0=torch.nn.functional.normalize(tq(raw[:u]).double(),dim=1)
    d0=torch.nn.functional.normalize(tq(raw[u:]).double(),dim=1)
    order=[]
    for off in range(0,m,96):
        S=q0[n+off:n+off+96]@d0.T
        for i,v in enumerate(qi[off:off+96]):
            if v in lookup:S[i,lookup[v]]=-torch.inf
        order.append(torch.argsort(S,dim=1,descending=True,stable=True)[:,:k])
    native=torch.cat(order);rows=native[:,:32]
    assert rows.shape==(m,32)
    layers=index('g')
    extra=index('f').reshape(2,u,4,2048)
    skip=tq(np.array([lookup.get(i,-1) for i in qi]))
    def extend(M):
        nonlocal rows
        assert M.shape==(m,len(names))
        if (skip>=0).any():
            valid=skip>=0
            M[torch.where(valid)[0],skip[valid]]=-torch.inf
        M.scatter_(1,rows,-torch.inf)
        tail=torch.cat([torch.argsort(-a,dim=1,stable=True)[:,:8] for a in M.split(128)])
        rows=torch.cat((rows,tail),1)
    D=norm(layers[u:,0]);Q=norm(extra[0,:,0])
    A=Q[n:]@D.T
    extend(A.clone())
    extend(A-(Q[:n]@D.T).amax(0))
    extend(norm(index('query')[n:])@norm(index('w')).T)
    extend(norm(extra[0,n:,2])@norm(layers[u:,6]).T)
    assert rows.shape==(m,64) and (rows!=skip[:,None]).all() and (rows.sort(1).values.diff(dim=1)>0).all()
    del D,Q,A
    cols={}
    def add(key,v):
        x=v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
        assert x.shape==(m,64) and np.all(np.isfinite(x)) and key not in cols,key
        cols[key]=x
    assert layers.shape==(u+len(names),9,2048)
    def representations():
        yield 'g',q0.float(),d0.float()
        for j,h in enumerate((8,16,24,28,32,34,35,36),1):
            l=norm(layers[:,j])
            yield 'l'+str(h),l[:u],l[u:]
        yield 'p',norm(index('p')),d0.float()
        yield 'w',norm(index('query')),norm(index('w'))
    peer=None
    for key,Q,D in representations():
        a=Q[:n]@D.T
        out=[];peers=[]
        for l in range(0,m,64):
            r=rows[l:l+64];x=Q[n+l:n+l+len(r)]
            v=a.T[r];den=torch.full((len(r),1),float(n),device='cuda')
            mu=v.sum(2)/den;sd=((v*v).sum(2)/den-mu.square()).clamp_min(1e-12).sqrt()
            z,ix=v.topk(8,dim=2)
            who=ix[:,:,0] if peer is None else peer[l:l+len(r)]
            peers.append(who)
            out.append(torch.stack([(x[:,None]*D[r]).sum(2),mu,sd,z[:,:,0],z.mean(2),torch.logsumexp(50*v,2)/50,
                v.gather(2,who.unsqueeze(-1)).squeeze(2),(x[:,None]*Q[who]).sum(2)],2))
        if peer is None:peer=torch.cat(peers)
        z=torch.cat(out)
        for i,suf in enumerate(['','_mu','_sd','_max','_top8','_soft','_rival','_qq']):
            if (key,suf)!=('g','_rival'):add(key+suf,z[:,:,i])
        print('REP',key,len(cols),flush=True)
    add('len',np.log1p(index('g','.length')[u:][rows.cpu().numpy()].astype('f')))
    support=[]
    for l in range(0,m,128):
        D=d0[rows[l:l+128]];adj=D@D[:,:6].transpose(1,2)
        mask=tq(np.arange(64))[:,None]!=tq(np.arange(6))[None,:]
        support.append((adj*(mask&(mask.int().cumsum(1)<=5))).sum(2)/5)
    add('near',torch.cat(support).float())
    for h,(level,di) in enumerate(zip(['post','24','34','36'],[0,3,6,8])):
        D=norm(layers[u:,di])
        for j,key in enumerate(['finance','reply']):
            Q=norm(extra[j,:,h]);a=Q[:n]@D.T
            top,which=a.topk(2,dim=1)
            vals=[]
            for l in range(0,m,32):
                r=rows[l:l+32];x=Q[n+l:n+l+len(r)]
                direct=(x[:,None]*D[r]).sum(2)
                v=a.T[r];den=torch.full((len(r),1),float(n),device='cuda')
                mu=v.sum(2)/den;sd=((v*v).sum(2)/den-mu.square()).clamp_min(1e-8).sqrt()
                ls=(60*v).logsumexp(2)/60
                gap=v-torch.where(r[:,:,None]==which[None,None,:,0],top[None,None,:,1],top[None,None,:,0])
                lead=gap.amax(2)
                vals.append(torch.stack([direct,v.amax(2),ls,(direct-mu)/sd,direct-ls,lead,lead.clamp_min(0),
                     torch.exp(80*gap.clamp_max(0)).sum(2).log1p()],2))
            z=torch.cat(vals)
            for i,suf in enumerate(['direct','max','lse','z','margin','lead','win','near']):
                add(('F' if i<5 else 'H')+key+level+'_'+suf,z[:,:,i])
    w=load('weights327.json');assert len(cols)==153 and set(cols)==set(w['features'])
    X=np.stack([cols[f] for f in w['features']],axis=2).astype(float)
    raw_col=X.copy()
    X-=X.mean(1,keepdims=True)
    logits=X@w['C']
    all_docs=[norm(raw[u:])]+[norm(layers[u:,j]) for j in (3,6,8)]+[norm(index('w'))]
    ii=torch.arange(64,device='cuda')
    ix=ii.expand(64,-1)[~torch.eye(64,device='cuda',dtype=torch.bool)].reshape(64,63)
    features=[]
    for l in range(0,m,128):
        z=rows[l:l+128]
        scores=tq(logits[l:l+128]).float()[:,ix]
        best=scores.argmax(2,keepdim=True)
        alpha=scores.softmax(2)
        parts=[]
        for view in all_docs:
            dd=view[z]
            mat=dd@dd.transpose(1,2)
            rel=mat[:,ii[:,None],ix]
            rel=rel-rel.mean(2,keepdim=True)
            for V in [rel,rel/rel.std(2,keepdim=True).clamp_min(.01)]:
                parts.extend([V.gather(2,best).squeeze(2),(V*alpha).sum(2)])
        features.append(torch.stack(parts,2))
    co=torch.cat(features).cpu().numpy().astype(float)
    extra_co=co-co.mean(1,keepdims=True)
    F=np.concatenate((X[:,:,:129],extra_co),2)@w['F']
    H=np.concatenate((X,extra_co),2)@w['H']
    perm=np.argsort(-F,axis=1,kind='stable')
    first=perm[:,:10].copy()
    perm[:,:10]=np.take_along_axis(first,np.argsort(-np.take_along_axis(H,first,1),1,kind='stable'),1)
    assert np.array_equal(np.sort(first,1),np.sort(perm[:,:10],1))
    rr=rows.cpu().numpy()
    from space339 import whiten
    def reps():
        yield 'post',raw[u:],[extra[0,:,0],raw[:u]]
        yield '34',layers[u:,6],[extra[0,:,2],layers[:u,6]]
        yield 'qwen',index('w'),[index('query')]
    V=whiten(reps(),rr,n)
    new=np.concatenate((X,extra_co,V-V.mean(1,keepdims=True)),2)@w['soft']
    top_logits=np.take_along_axis(new,perm[:,:4],1)
    mid=perm[:,4:10]
    perm[:,4:10]=np.take_along_axis(mid,np.argsort(-np.take_along_axis(new,mid,1),axis=1,kind='stable'),1)
    from dual339 import corrections
    assert sha('net338.npz')=='5971076ca470a52cfee00cc0a53dbfb60caa387c2104735a58bcca91a5b4cd50'
    delta=corrections(np.concatenate((raw_col,co,V),2),np.stack([F,new],2),dict(np.load('net338.npz')))
    improved=new+(delta['context'][:,:,1]+delta['self'][:,:,1])/2
    inner=np.take_along_axis(improved,perm[:,:10],1)
    block=np.take_along_axis(rr,perm,1)
    rank=native.cpu().numpy().copy()
    for i,lead in enumerate(block):
        more=rank[i][~np.isin(rank[i],lead)]
        rank[i]=np.concatenate([lead,more])[:k]
    ids=np.array(names)[rank]
    assert all(len(set(row))==k and i not in row for i,row in zip(qi,ids))
    return dict(lists={i:row.tolist() for i,row in zip(qi,ids)},logits=top_logits.tolist(),inner=inner.tolist(),keys=qi)
def run():
    req,bank,c=inputs()
    meta=load('encoded339.json')
    assert sha('request339.gz')==meta['request'] and sha('encode339.py')==meta['code']
    folder=Path('live339_'+meta['request'][:16])
    for k,v in meta['shards'].items():assert sha(folder/k)==v,k
    def index(key,suffix=''):
        parts=[np.load(folder/(key+str(j)+suffix+'.npy'),mmap_mode='r') for j in range(meta['ng'])]
        a=np.empty((sum(map(len,parts)),)+parts[0].shape[1:],dtype=parts[0].dtype)
        for j,x in enumerate(parts):a[j::len(parts)]=x
        return a
    rank=compute(index,req,bank,c)
    save('stage339.gz',rank)
    save('ranked339.json',dict(nonce=req['nonce'],stage=sha('stage339.gz'),request=sha('request339.gz')))
    print('READY',sha('stage339.gz'),len(rank['keys']),flush=True)
if __name__=='__main__':
    assert __debug__ and not Path('stage339.gz').exists()
    with open('probe.lock','a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ['CUDA_VISIBLE_DEVICES']=os.environ['RIVAL_GPU_IDS'].split(',')[0]
        run()
