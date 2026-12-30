"""Text-only two-encoder implementation, no archived queries, orders or judgments."""
from pathlib import Path
import hashlib,gzip,json,os,sys,subprocess,fcntl,time,zipfile
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import numpy as np
web='Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: '
finance='Instruct: Given a financial question, retrieve user replies that best answer the question\nQuery: '
reply='Instruct: Find the original forum replies that directly addressed this personal finance question, including its specific circumstances.\nQuery: '
def sha(f):
    s=hashlib.sha256()
    with open(f,'rb') as fp:
        for b in iter(lambda:fp.read(1<<21),b''):s.update(b)
    return s.hexdigest()
def load(f):
    with (gzip.open if str(f).endswith('.gz') else open)(f,'rb') as fp:return json.load(fp)
def pack(d):return json.dumps(d,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def save(f,d):
    with open(f,'xb') as fp:fp.write(gzip.compress(pack(d),mtime=0) if str(f).endswith('.gz') else pack(d))
def inputs():
    req=load('request339.gz')
    assert req['weights']==sha('weights327.json') and req['bank']==sha('bank339.gz') and req['protocol']==sha('protocol339.md')
    corpus=load('corpus339.gz')
    assert hashlib.sha256(pack(corpus)).hexdigest()==req['corpus']
    return req,load('bank339.gz'),corpus
def encode(j,ng,folder):
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1
    giga=Path(os.environ['GIGA_PATH']).resolve();qw=Path(os.environ['QWEN_PATH']).resolve()
    assert sha('giga229.json')=='c714700d9d218793b85586ba3ac906f1cd2c16fb1a48a34af0c087ccc37e5e51'
    for k,v in list(load('giga229.json')['hashes'].items())[j::ng]:assert sha(giga/k)==v,k
    pins={p.name:sha(p) for p in sorted(qw.iterdir()) if p.suffix in ('.json','.safetensors','.txt') and p.is_file() and int(hashlib.sha256(p.name.encode()).hexdigest(),16)%ng==j}
    req,bank,c=inputs()
    q=bank+[req['queries'][i] for i in sorted(req['queries'])]
    docs=[c[i] for i in sorted(c)]
    assert not set(bank)&set(req['queries'].values())
    sys.path.insert(0,str(giga.parent))
    from giga229.modeling_gigarembed import GigarEmbedModel,GigarEmbedConfig
    cfg=GigarEmbedConfig.from_pretrained(str(giga),local_files_only=True)
    cfg.text_config._attn_implementation='sdpa'
    model,info=GigarEmbedModel.from_pretrained(str(giga),config=cfg,dtype=torch.bfloat16,local_files_only=True,use_safetensors=True,output_loading_info=True)
    assert not any(info.values())
    model=model.requires_grad_(False).eval().cuda();tk=model.tokenizer
    assert tk.padding_side=='right' and model.model.config._attn_implementation=='sdpa'
    levels=[8,16,24,28,32,34,35]
    def pool(z,m):return torch.nn.functional.normalize(z.masked_fill(~m[:,:,None].bool(),0).float().sum(1),dim=1)
    def calculate(stream,kind,cap):
        text=stream[j::ng]
        lens=np.array([len(v) for l in range(0,len(text),384) for v in tk(text[l:l+384],max_length=cap,truncation=True,padding=False)['input_ids']])
        assert np.all(lens>0)
        ix=np.argsort(-lens,kind='stable');n=0
        shape=dict(g=(9,2048),p=(2048,),f=(4,2048),w=(2560,))[kind]
        data=np.empty((len(ix),)+shape,np.float16 if kind in 'wf' else np.float32)
        print('START',j,kind,len(ix),lens.sum(),time.time(),flush=True)
        with torch.inference_mode():
            while n<len(ix):
                budget=14800 if kind=='w' else 8192
                pick=ix[n:n+max(1,min(96,budget//lens[ix[n]]))]
                b=tk([text[i] for i in pick],max_length=cap,padding=True,truncation=True,return_tensors='pt').to('cuda')
                m=b.attention_mask
                if kind=='w':
                    assert m[:,-1].all()
                    v=torch.nn.functional.normalize(model(**b,use_cache=False).last_hidden_state[:,-1].float(),dim=1)
                else:
                    o=model.model(input_ids=b.input_ids,attention_mask=m,use_cache=False,output_hidden_states=True)
                    post=pool(model.latent_attention_model(o.last_hidden_state,m),m)
                    if n==0:
                        ref=model(**b,return_embeddings=True,use_cache=False).float()
                        assert (post*ref).sum(1).min()>.99
                    if kind=='p':v=post
                    else:
                        layers=levels if kind=='g' else [24,34]
                        v=torch.stack([post]+[pool(model.model.norm(o.hidden_states[k]),m) for k in layers]+[pool(o.last_hidden_state,m)],1)
                    del o
                data[pick]=v.cpu().numpy();n+=len(pick)
                if n//3000>(n-len(pick))//3000:print('ROWS',kind,n,flush=True)
        assert np.isfinite(data).all()
        stem=folder/(kind+str(j))
        if kind=='g':
            np.save(stem.with_suffix('.native.npy'),data[:,0])
            np.save(stem.with_suffix('.length.npy'),lens)
            data=data.astype('f2')
        np.save(stem.with_suffix('.npy'),data)
        print('DONE',j,kind,time.time(),flush=True)
    calculate([web+t for t in q]+docs,'g',4096)
    calculate(q,'p',4096)
    calculate([p+t for p in [finance,reply] for t in q],'f',4096)
    del model,tk
    torch.cuda.empty_cache()
    tk=AutoTokenizer.from_pretrained(qw,local_files_only=True,padding_side='left')
    model=AutoModel.from_pretrained(qw,local_files_only=True,use_safetensors=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    assert model.config.hidden_size==2560
    calculate([finance.rstrip()+t for t in q],'w',512)
    (folder/f'w{j}.npy').replace(folder/f'query{j}.npy')
    calculate(docs,'w',2048)
    save(folder/('done%d.json'%j),dict(pins=pins,request=sha('request339.gz'),code=sha(__file__)))
def main():
    from pathlib import Path
    if not __debug__:raise ValueError('assertions required')
    if len(sys.argv)>1:return encode(int(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
    with open('probe.lock','a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ng=int(os.environ.get('WORKERS','4'))
        free=subprocess.check_output(['nvidia-smi','-i',os.environ['RIVAL_GPU_IDS'],'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        assert len(free.splitlines())==ng and all(int(i.split(',')[0])<40 and int(i.split(',')[1])==0 for i in free.splitlines())
        inputs()
        root=Path('live339_'+sha('request339.gz')[:16])
        root.mkdir(exist_ok=True,mode=0o700)
        jobs=[]
        for j in range(ng):
            if (root/('done%d.json'%j)).exists():continue
            with open(root/f'encoder{j}.log','a') as fp:
                jobs.append(subprocess.Popen([sys.executable,'-B','-u',__file__,str(j),str(ng),str(root)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ['RIVAL_GPU_IDS'].split(',')[j]),stdout=fp,stderr=subprocess.STDOUT,pass_fds=(lk.fileno(),)))
        print('PIDS',root,[p.pid for p in jobs],flush=True)
        assert not any([p.wait(timeout=3600) for p in jobs])
        pins={}
        for j in range(ng):
            done=load(root/f'done{j}.json')
            assert done['request']==sha('request339.gz') and done['code']==sha(__file__)
            pins.update(done['pins'])
        save('encoded339.json',dict(request=sha('request339.gz'),code=sha(__file__),ng=ng,pins=pins,shards={k.name:sha(k) for k in sorted(root.glob('*.npy'))}))
        print('LOCK',sha('encoded339.json'))
if __name__=='__main__':main()
