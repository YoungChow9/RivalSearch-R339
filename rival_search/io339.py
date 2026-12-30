"""Text, file and digest helpers shared with the original evaluation driver."""
from pathlib import Path
from importlib.metadata import version
import sys,os,json,gzip,zipfile,hashlib,secrets
from collections import defaultdict
import numpy as np
def sha(f):
    s=hashlib.sha256()
    with open(f,'rb') as fp:
        for chunk in iter(lambda:fp.read(2**21),b''):s.update(chunk)
    return s.hexdigest()
def pack(d):return json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def digest(d):return hashlib.sha256(pack(d)).hexdigest()
def save(p,d):
    with Path(p).open('xb') as f:f.write(gzip.compress(pack(d),mtime=0) if str(p).endswith('.gz') else pack(d))
def load(p):return json.loads(gzip.decompress(Path(p).read_bytes()) if str(p).endswith('.gz') else Path(p).read_bytes())
def table(x):
    assert not any(x['title']) if 'title' in x.column_names else True
    t=dict(zip(x['id'],x['text'],strict=True));assert len(t)==len(x['id'])
    return t
