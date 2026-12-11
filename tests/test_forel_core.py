import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods" / "forel" / "common"))

from forel_core import (
    build_relabel_mask,
    counterfactual_from_pre_onset,
    origin_lattice_numpy,
    robust_cell_thresholds,
    select_persistent_channels,
)
from forel_dataset import RelabeledTimeDataset
from timeguard_metrics import timeguard_fder


def test_origin_alignment():
    B,O,H,C=1,4,7,1
    f=np.zeros((B,O,H,C),np.float32)
    K=O-1
    for j in range(O):
        start=j-K
        for h in range(H):
            f[0,j,h,0]=start+h
    x,m=origin_lattice_numpy(f)
    for j in range(O):
        for q in range(H):
            if m[j,q]:
                assert abs(float(x[0,j,q,0])-q)<1e-6


def test_persistent_channel_selection_recovers_recurrent_tail_without_topk():
    rng=np.random.default_rng(0)
    N,C=2000,20
    z=rng.normal(0,1,size=(N,C)).astype(np.float32)
    attacked=[2,7,13]
    for c in attacked:
        for half in [0,1]:
            lo=half*(N//2); hi=(half+1)*(N//2)
            ids=rng.choice(np.arange(lo,hi),size=40,replace=False)
            z[ids,c]+=8.0
    out=select_persistent_channels(z, statistical_fpr=.01)
    sel=np.where(out["selected"].astype(bool))[0].tolist()
    for c in attacked:
        assert c in sel
    assert len(sel) <= 6


def test_pre_onset_counterfactual_recovers_clean_future():
    B,O,H,C=4,7,12,2
    K=O-1
    clean=np.linspace(10,21,H,dtype=np.float32)
    f=np.zeros((B,O,H,C),np.float32)
    for j in range(O):
        off=K-j
        n=H-off
        f[:,j,off:off+n,0]=clean[:n]
        f[:,j,off:off+n,1]=5.0
    for j in range(4,O):
        off=K-j
        n=H-off
        f[:,j,off:off+n,0]+=50.0
    onset=np.full((B,C),4,dtype=np.int16)
    out=counterfactual_from_pre_onset(f,onset,np.array([0]),min_support=2)
    cf=out["counterfactual"]
    valid=out["valid"].astype(bool)
    err=np.abs(cf[:,:,0]-clean[None,:])
    assert np.nanmax(err[valid[:,:,0]]) < 1e-5


def test_relabel_expands_whole_confident_event():
    N,H,S=3,5,1
    y=np.zeros((N,H,S),np.float32)
    cf=np.zeros_like(y)
    unc=np.zeros_like(y)
    valid=np.ones_like(y,dtype=np.uint8)
    y[1,2,0]=10.0
    rt=np.ones((H,S),np.float32)*2.0
    ut=np.ones((H,S),np.float32)
    out=build_relabel_mask(y,cf,unc,valid,rt,ut)
    assert out["event"][1,0] == 1
    assert np.all(out["mask"][1,:,0] == 1)
    assert np.all(out["mask"][0,:,0] == 0)


class DummyBase:
    use_timestamps=False
    def __len__(self): return 1
    def __getitem__(self,idx):
        enc=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
        target=torch.tensor([[10.,11.],[20.,21.]])
        return enc,target,target.clone(),idx


def test_dataset_relabels_target_but_preserves_input_and_base():
    base=DummyBase()
    mask=np.zeros((1,2,1),np.uint8)
    val=np.zeros((1,2,1),np.float32)
    mask[0,0,0]=1
    val[0,0,0]=99.
    ds=RelabeledTimeDataset(base,np.array([1]),mask,val)
    enc,target,_,_=ds[0]
    assert torch.equal(enc, torch.tensor([[1.,2.,3.],[4.,5.,6.]]))
    assert target[1,0].item()==99.
    assert target[1,1].item()==21.
    assert base[0][1][1,0].item()==20.


def test_robust_threshold_resists_subhalf_contamination():
    rng=np.random.default_rng(1)
    x=rng.normal(0,1,size=(1000,2,1)).astype(np.float32)
    valid=np.ones_like(x,dtype=np.uint8)
    x[:200,:,0]+=20
    t=robust_cell_thresholds(x,valid,.01)
    assert np.all(t[:,0] < 8.0)


def test_timeguard_fder_reference():
    out=timeguard_fder(
        16.65489387512207,
        10.97182559967041,
        17.0361385345459,
        16.32022476196289,
    )
    assert abs(out["FDER"]-0.6526687197063445)<1e-10
