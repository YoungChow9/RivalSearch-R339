"""Offline package smoke test. No test queries, GPU, network or model download."""
from pathlib import Path
import tempfile, os
import numpy as np
from unittest.mock import patch
from rival_search.adapter339 import RivalSearch, devices, HOME
from rival_search.io339 import sha,load
from rival_search.join339 import finalize

class Table(dict):
    @property
    def column_names(self): return list(self)

def run():
    assert sha(HOME/'net338.npz')=='5971076ca470a52cfee00cc0a53dbfb60caa387c2104735a58bcca91a5b4cd50'
    with np.load(HOME/'net338.npz',allow_pickle=False) as w:
        assert len(w.files)>5
        for key in w.files:assert np.isfinite(w[key]).all()
    with patch.dict(os.environ,CUDA_VISIBLE_DEVICES='4,5'):
        assert devices(2)==['4','5']
        for bad in ('', '1,1', '0,', '0,01','-1,2'):
            os.environ['CUDA_VISIBLE_DEVICES']=bad
            try:devices(2)
            except ValueError:pass
            else:raise AssertionError(bad)
    model=RivalSearch(giga='giga229',qwen='qwen4',title='title32',bank=['stored title'])
    model.index(Table(id=[str(i) for i in range(65)],text=['body']*65))
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        req=model.prepare(Table(id=['x'],text=['a synthetic question']),10,folder)
        assert req['k']==64 and req['requested']==10
        assert load(folder/'bank339.gz')==model.bank and not list(folder.glob('*qrel*'))
        assert load(folder/'request339.gz')['queries']=={'x':'a synthetic question'}
        try:model.prepare(Table(id=['q'],text=model.bank),10,folder)
        except ValueError:pass
        else:raise AssertionError('train overlap')
    a={'keys':['q'],'inner':[[1,2,0,3,-1,-2,-3,-4,-5,-6]],'logits':[[1.,2.,0.,3.]],'lists':{'q':list('abcdefghijk')}}
    assert finalize(a,np.zeros((1,4)),{'joint':[1.,.5]})['q']==list('dbacefghijk')
    print('OK: tensors, device isolation, query guard, request and ranking')

if __name__=='__main__':run()
