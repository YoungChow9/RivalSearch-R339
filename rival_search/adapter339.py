"""Research adapter for FiQA2018 Retrieval. No query lookup or saved ranking in the model."""
from pathlib import Path
import gzip,hashlib,json,os,secrets,shutil,subprocess,sys,tempfile,zipfile
from .io339 import table,digest,save,load,sha
HOME=Path(__file__).resolve().parent
REVISION='27a168819829fe9bcd655c2df245fb19452e8e06'
def training_bank(archive):
    if sha(archive)!='32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02':
        raise ValueError('Expected the original BEIR FiQA archive')
    with zipfile.ZipFile(archive) as z:
        ids=sorted({line.split()[0] for line in z.read('fiqa/qrels/train.tsv').decode().splitlines()[1:]})
        users=set(ids)
        texts={row['_id']:row['text'] for row in map(json.loads,z.open('fiqa/queries.jsonl')) if row['_id'] in users}
    assert len(ids)==5500
    return [texts[i] for i in ids]

class RivalSearch:
    """Process local data only. The runner inherits the workstation GPU allocation."""
    mteb_model_meta=None
    def __init__(self,*,giga,qwen,title,bank,workers=4,scratch=None):
        self.giga=Path(giga).resolve();self.qwen=Path(qwen).resolve()
        self.title=Path(title).resolve();self.bank=bank;self.workers=int(workers);self.scratch=scratch
        if not __debug__ or not 1<=self.workers<=4:raise ValueError('Assertions and GPU workers are required')
    def index(self,corpus,**kwargs):self.c=table(corpus)
    def prepare(self,queries,k,folder):
        q=table(queries)
        if k>len(self.c)-1 or len(self.c)<65:raise ValueError('Corpus too small')
        if set(q.values())&set(self.bank):raise ValueError('Queries overlap the training bank')
        for f in ['dual339.py','net338.npz','encode339.py','rank339.py','space339.py','lm339.py','join339.py','pins327.json','weights327.json','giga229.json','protocol339.md']:
            shutil.copyfile(HOME/f,folder/f)
        save(folder/'corpus339.gz',self.c)
        save(folder/'bank339.gz',self.bank)
        request=dict(corpus=digest(self.c),queries=q,k=max(64,k),requested=k,nonce=secrets.token_hex(16),
          weights=sha(folder/'weights327.json'),protocol=sha(folder/'protocol339.md'),bank=sha(folder/'bank339.gz'))
        save(folder/'request339.gz',request)
        return request
    def search(self,queries,*,top_k,top_ranked=None,**kwargs):
        if not hasattr(self,'c'):raise RuntimeError('Call index first')
        if top_k<1:raise ValueError('top_k must be positive')
        gpus=devices(self.workers)
        if top_ranked is not None:raise ValueError('Requires full Retrieval inputs')
        if sha(HOME/'pins327.json')!='6e5e618a6fe5f06bfe621eb9b4043dc7be3cb51604f9c8522161dc43d667f909':raise ValueError("Unexpected title checkpoint manifest")
        if self.giga.name!='giga229':raise ValueError('Install verified Giga checkpoint under giga229/')
        for name,pin in load(HOME/'qwen_pins.json').items():
            if sha(self.qwen/name)!=pin:raise ValueError('Unmatched Qwen file '+name)
        for name,pin in load(HOME/'giga229.json')['hashes'].items():
            if sha(self.giga/name)!=pin:raise ValueError('Unmatched Giga file '+name)
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            folder=Path(tmp)
            req=self.prepare(queries,top_k,folder)
            env=dict(os.environ,RIVAL_GPU_IDS=','.join(gpus),GIGA_PATH=str(self.giga),QWEN_PATH=str(self.qwen),TITLE_PATH=str(self.title),WORKERS=str(self.workers))
            env.pop('FIQA_ARCHIVE',None)
            for script in ['encode339.py','rank339.py','lm339.py']:
                subprocess.run([sys.executable,'-B','-u',script],env=env,cwd=folder,check=True)
            lock=load(folder/'seal339.json')
            if lock['nonce']!=req['nonce']:raise ValueError('Unmatched response')
            for k,pin in lock['hashes'].items():assert sha(folder/k)==pin
            results=load(folder/'answer339.gz')
            assert set(results)==set(req['queries'])
            return {q:{d:float(len(lst)-j) for j,d in enumerate(lst[:top_k])} for q,lst in results.items()}


def devices(count):
    raw=os.environ.get('CUDA_VISIBLE_DEVICES','')
    ids=[v.strip() for v in raw.split(',')]
    if len(ids)!=count or not all(i.isascii() and i.isdigit() and i==str(int(i)) for i in ids) or len(set(ids))!=count:
        raise ValueError('Explicitly allocate 1 to 4 distinct numeric CUDA_VISIBLE_DEVICES matching WORKERS')
    return ids
