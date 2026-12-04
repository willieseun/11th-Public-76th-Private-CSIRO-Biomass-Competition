#!/usr/bin/env python3
"""CSIRO Image2Biomass: cross-fitted OOF blending + held-out MIL uncertainty audit.

Grounded in 3x6-mil.ipynb (cells 18,21,24,25,27-31).
No DINOv3/SigLIP inference or backbone training is performed.  MIL uncertainty
requires cached TRAIN tile embeddings from the ORIGINAL training feature recipe.
Outputs are held-out analyses, never competition submissions.

Example on Kaggle (add the two datasets used by 3x6-mil.ipynb):
  python csiro_oof_crossfit_uncertainty.py --run both --output /kaggle/working/csiro_audit

Optionally, for Experiment 2:
  --orig-cache /kaggle/input/<dataset>/dino_vit7b16_tiles3x6_resizeOFF_raw_v2_train.npz
  --flip-cache /kaggle/input/<dataset>/...train_hflip.npz

Optional alternate precomputed *held-out* variance file with image_path and
<target>_var columns: --variance-table path.csv
"""
from __future__ import annotations
import argparse
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from scipy.stats import spearmanr, norm

LABELS = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]
S5_LABELS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
LAM = np.array([0.1, 0.1, 0.1, 0.5, 0.2], dtype=np.float64)
MODELS = ["DINOv3_MIL", "S5_DINO", "S5_SigLIP"]
GRID = np.array([(i, j, 100-i-j) for i in range(101) for j in range(101-i)], dtype=np.float64)/100


def report(message):
    print(message, flush=True)


def canonical_path(path):
    s = str(path).replace('\\', '/').strip()
    m = re.search(r'(?:^|/)train/(.+)$', s)
    return ('train/' + m.group(1)) if m else s.lstrip('./')


def keys(paths, name):
    x = [canonical_path(t) for t in paths]
    if len(x) != len(set(x)):
        raise ValueError(f"Duplicate image paths in {name}")
    return x


def from_path(path, paths, data, common):
    lut = {p:i for i,p in enumerate(keys(paths, path))}
    return np.asarray(data)[[lut[p] for p in common]]


def find_dir(provided: str | None, fallback: str, sentinel: str):
    if provided:
        p=Path(provided)
        if not (p/sentinel).exists():
            raise FileNotFoundError(f"Not found: {p/sentinel}")
        return p
    known = Path(fallback)
    if (known/sentinel).exists():return known
    for base in [Path('/kaggle/input'),Path('/mnt/data'),Path.cwd()]:
        if not base.exists():continue
        matches = list(base.glob(f'**/{sentinel}')) if base==Path('/kaggle/input') else list(base.rglob(sentinel))
        if matches:
            if len(matches)>1:
                report(f"Multiple directories contain {sentinel}: {[str(x.parent) for x in matches[:6]]}. Using {matches[0].parent}")
            return matches[0].parent
    raise FileNotFoundError(f"Cannot find dataset directory containing '{sentinel}'. Attach Kaggle input datasets or pass --{('mil-dir' if sentinel=='model_config.json' else 's5-dir')}.")


def load_inputs(s5dir, mildir):
    report('Reading existing OOF files (not rerunning backbone inference)')
    s5 = pd.read_csv(s5dir/'df_model_input_multiscale.csv',usecols=lambda c:c in set(S5_LABELS+['image_path','group_id']))
    sig = pd.read_csv(s5dir/'df_model_input_siglip.csv',usecols=lambda c:c in set(S5_LABELS+['image_path','group_id']))
    mil = pd.read_parquet(mildir/'oof_predictions.parquet')
    for label,frame in [('S5-DINO',s5),('S5-SigLIP',sig),('MIL',mil)]:
        if 'image_path' not in frame.columns:raise ValueError(f'{label} missing image_path')
        keys(frame.image_path, label)
    common=sorted(set(keys(s5.image_path,'s5')) & set(keys(sig.image_path,'sig')) & set(keys(mil.image_path,'mil')))
    if not common:raise ValueError('No shared image_path keys across three sources')
    report(f'Aligned {len(common)} images; counts: S5={len(s5)}, SigLIP={len(sig)}, MIL={len(mil)}')
    if len(common)!=357:report(f'WARNING: Original notebook used 357; here found {len(common)}')
    orig_y=np.load(s5dir/'y_multiscale.npy')
    sig_y=np.load(s5dir/'y_siglip.npy')
    orig_p=np.load(s5dir/'oof_preds_multiscale.npy')
    sig_p=np.load(s5dir/'oof_preds_siglip.npy')
    if not all(a.shape==(len(s5),5) for a in [orig_y,orig_p]):raise ValueError('S5 y/pred shapes disagree with CSV')
    if not all(a.shape==(len(sig),5) for a in [sig_y,sig_p]):raise ValueError('SigLIP y/pred shapes disagree with CSV')
    reorder=[S5_LABELS.index(t) for t in LABELS]
    y=from_path('s5',s5.image_path,orig_y[:,reorder],common)
    ys=from_path('sig',sig.image_path,sig_y[:,reorder],common)
    if not np.allclose(y,ys,atol=1e-3,rtol=1e-5):
        raise ValueError(f'S5 and SigLIP training targets disagree (max diff {np.max(np.abs(y-ys))})')
    pm=from_path('mil',mil.image_path,mil[LABELS].to_numpy(float),common)
    ps=from_path('s5',s5.image_path,orig_p[:,reorder],common)
    pg=from_path('sig',sig.image_path,sig_p[:,reorder],common)
    preds=np.stack([pm,ps,pg],axis=1) # [N,model,target]
    if not (np.isfinite(y).all() and np.isfinite(preds).all()):raise ValueError('Nonfinite targets or predictions')
    if 'group_id' not in s5:raise ValueError('No group_id in S5 dataframe; cannot perform group-safe meta CV.')
    group=from_path('s5',s5.image_path,s5.group_id.values,common).astype(str)
    report(f"Meta-CV grouping: S5 group_id, unique groups={np.unique(group).size}. Check what this key represents before claiming spatial/temporal separation.")
    return {'paths':common, 'y':y, 'preds':preds, 'group':group,'mil_dir':mildir,'s5_dir':s5dir,'mil_df':mil}


def weighted_mean_targetwise_r2(y,p):
    ss=np.sum((y-y.mean(axis=0))**2,axis=0)
    if np.any(ss<=0):return float('nan')
    r2=1-np.sum((y-p)**2,axis=0)/ss
    return float(np.average(r2,weights=LAM))


def global_weighted_r2(y,p):
    # Official competition form: one weighted mean across all N x 5 label positions.
    mu=np.sum(y*LAM[None,:])/(len(y)*sum(LAM))
    num=np.sum((y-p)**2*LAM[None,:])
    den=np.sum((y-mu)**2*LAM[None,:])
    return float(1-num/den) if den>0 else float('nan')


def per_target_r2(y,p):
    den=np.sum((y-y.mean(axis=0))**2,axis=0)
    return np.where(den>0,1-np.sum((y-p)**2,axis=0)/den, np.nan)


def choose_weights(P,y,criterion='targetwise'):
    # P: N x 3 x 5; exact 0.01-grid search, original notebook's optimiser.
    if criterion=='per_target':
        weights=np.zeros((5,3))
        for k in range(5):
            a=P[:,:,k]
            q=a.T@a
            b=a.T@y[:,k]
            loss=np.einsum('bi,ij,bj->b',GRID,q,GRID, optimize=True)-2*GRID@b
            weights[k]=GRID[int(np.argmin(loss))]
        return weights
    Gram=np.zeros((3,3)); linear=np.zeros(3)
    for k in range(5):
        a=P[:,:,k]
        if criterion=='targetwise':
            sst=np.sum((y[:,k]-y[:,k].mean())**2)
            if sst<=0:raise ValueError(f'Cannot optimise mean R2 with constant training target {LABELS[k]}')
            coef=LAM[k]/sst
        elif criterion=='official':coef=LAM[k]
        else:raise ValueError(criterion)
        Gram+=coef*(a.T@a)
        linear+=coef*(a.T@y[:,k])
    loss=np.einsum('bi,ij,bj->b',GRID,Gram,GRID,optimize=True)-2*GRID@linear
    return GRID[int(np.argmin(loss))]


def combine(P,w):
    if w.shape==(3,):return np.einsum('nmj,m->nj',P,w)
    if w.shape==(5,3):return np.einsum('nmj,jm->nj',P,w)
    raise ValueError(w.shape)


def constrain(p):
    # Exactly original 3x6-mil.ipynb cell 31.
    x=np.clip(p.copy(),0.,200.)
    idx={name:i for i,name in enumerate(LABELS)}
    g,d,t=(idx['Dry_Green_g'],idx['Dry_Dead_g'],idx['Dry_Total_g'])
    s=x[:,g]+x[:,d]
    mask=s>x[:,t]
    if mask.any():
        scale=x[mask,t]/(s[mask]+1e-8)
        x[mask,g]*=scale;x[mask,d]*=scale
    return x


def experiment1(inp,out,nfolds=5):
    out.mkdir(parents=True,exist_ok=True)
    y,P,groups,paths=inp['y'],inp['preds'],inp['group'],inp['paths']
    nuniq=np.unique(groups).size
    if nuniq<nfolds:raise ValueError(f'Need at least {nfolds} groups, found {nuniq}; rerun with --n-meta-folds smaller.')
    methods=['MIL','S5-DINO','S5-SigLIP','Simple mean','Global (targetwise-weighted)','Global (official-metric)','Per-target','Per-target + constraints']
    pred={name:np.full_like(y,np.nan) for name in methods}
    pred['MIL'][:]=P[:,0,:];pred['S5-DINO'][:]=P[:,1,:];pred['S5-SigLIP'][:]=P[:,2,:];pred['Simple mean'][:]=P.mean(axis=1)
    folds=np.full(len(y),-1)
    ws=[]
    # A meta-holdout split only. Base OOF models' training sets may overlap the
    # held-out meta labels. This does not replace full nested CV of base models.
    for f,(tr,va) in enumerate(GroupKFold(n_splits=nfolds).split(y,groups=groups)):
        assert not (set(groups[tr])&set(groups[va]))
        folds[va]=f
        w1=choose_weights(P[tr],y[tr], 'targetwise')
        w2=choose_weights(P[tr],y[tr], 'official')
        w3=choose_weights(P[tr],y[tr], 'per_target')
        pred['Global (targetwise-weighted)'][va]=combine(P[va],w1)
        pred['Global (official-metric)'][va]=combine(P[va],w2)
        pred['Per-target'][va]=combine(P[va],w3)
        pred['Per-target + constraints'][va]=constrain(pred['Per-target'][va])
        ws.append({'meta_fold':f,'train_images':len(tr),'heldout_images':len(va),'train_groups':len(set(groups[tr])),'heldout_groups':len(set(groups[va])),
                   'global_targetwise_weights':w1.tolist(),'global_official_weights':w2.tolist(),'per_target_weights':{lab:w3[k].tolist() for k,lab in enumerate(LABELS)}})
        report(f"Meta fold {f}: train={len(tr)} holdout={len(va)} global R2={global_weighted_r2(y[va],pred['Per-target'][va]):.4f}")
    assert np.all(folds>=0)
    score_rows=[]
    for name in methods:
        p=pred[name]
        if not np.isfinite(p).all():raise ValueError(f'Incomplete predictions: {name}')
        r=per_target_r2(y,p)
        score_rows.append({'method':name,'n':len(y),'mean_targetwise_r2':weighted_mean_targetwise_r2(y,p), 'official_global_r2':global_weighted_r2(y,p), **{f'r2_{k}':v for k,v in zip(LABELS,r)}})
    scores=pd.DataFrame(score_rows)
    scores.to_csv(out/'crossfit_scores.csv',index=False)
    json.dump(ws,open(out/'crossfit_fold_weights.json','w'),indent=2)
    wide={'image_path':paths,'group_id':groups,'meta_fold':folds}
    for k,l in enumerate(LABELS):wide[f'true_{l}']=y[:,k]
    for name in methods:
        for k,l in enumerate(LABELS):wide[f'{name}__{l}']=pred[name][:,k]
    pd.DataFrame(wide).to_csv(out/'crossfit_predictions.csv',index=False)
    full={m:choose_weights(P,y,c).tolist() for m,c in [('global_targetwise','targetwise'),('global_official','official'),('per_target','per_target')]}
    full_pred={
     'Global (targetwise-weighted)':combine(P,np.asarray(full['global_targetwise'])),
     'Global (official-metric)':combine(P,np.asarray(full['global_official'])),
     'Per-target':combine(P,np.asarray(full['per_target'])),
    }
    full_pred['Per-target + constraints']=constrain(full_pred['Per-target'])
    full_fit={m:{'mean_targetwise_r2':weighted_mean_targetwise_r2(y,p),'official_global_r2':global_weighted_r2(y,p)} for m,p in full_pred.items()}
    json.dump({'warning':'Full-OOF weights and scores are in-sample meta-fit diagnostics, not held-out estimates.','weights':full,'full_oof_fitting_scores':full_fit},open(out/'full_oof_weight_fit_DIAGNOSTIC.json','w'),indent=2)
    report('\nCROSS-FITTED SCORES (meta-held-out):\n'+scores[['method','mean_targetwise_r2','official_global_r2']].to_string(index=False,float_format=lambda n:f'{n:.6f}'))
    report('NB: These are meta-held-out scores from BASE OOF arrays, not unbiased fully nested CV of all base learners.')
    return scores


def fold_weight_paths(mildir,fold):
    j=mildir/f'fold{fold}_ensemble.json'
    if j.exists():
        meta=json.loads(j.read_text()); paths=[mildir/name for name in meta.get('member_weight_files',[])]
        if not paths:raise ValueError(f'Empty member list in {j}')
    else:
        paths=sorted(mildir.glob(f'fold{fold}_m*.pth'))
        if not paths:paths=[mildir/f'fold{fold}.pth']
    for x in paths:
        if not x.is_file():raise FileNotFoundError(x)
    return paths


def load_npz_feature(p,expected_paths,n_tile=18):
    # The original CSIRO feature extractor saved image_paths as a NumPy object
    # array, which requires allow_pickle=True to deserialize. ONLY use feature
    # archives from your own/trusted Kaggle datasets (never unknown .npz files).
    with np.load(p,allow_pickle=True) as z:
        if 'X' not in z or 'image_paths' not in z:raise ValueError(f'Missing X/image_paths in {p}')
        X=np.asarray(z['X'])
        ip=keys(z['image_paths'],str(p))
    # Some original Kaggle MIL archives store flattened [images, tiles * hidden_dim]
    # rather than [images, tiles, hidden_dim]. For example [357, 73728] =
    # [357, 18, 4096]. Restore the tile axis in original row-major order.
    if X.ndim == 2:
        if X.shape[1] % n_tile != 0:
            raise ValueError(f'Cannot unpack {X.shape[1]} cached features into {n_tile} tiles: {p}')
        flat_shape = X.shape
        X = X.reshape(len(X), n_tile, X.shape[1] // n_tile)
        report(f'Restored flattened MIL tile cache {flat_shape} -> {X.shape}: {p.name}')
    if X.ndim != 3 or X.shape[1] != n_tile or len(ip) != len(X):
        raise ValueError(f'Incorrect MIL tile cache shape: {p}: {X.shape} (expected [N,{n_tile},D])')
    lut={name:i for i,name in enumerate(ip)}
    if not set(expected_paths).issubset(lut):
        raise ValueError(f'Cache {p.name} missing {len(set(expected_paths)-set(lut))} requested images')
    X=X[[lut[name] for name in expected_paths]].astype('float32')
    if not np.isfinite(X).all():raise ValueError(f'Nonfinite tile embedding values in {p}')
    return X


def discover_npz(inp,kind):
    # Only *training* tile embeddings, no test embeddings and no model parameters.
    stems=[inp['mil_dir'],inp['s5_dir'],Path('/kaggle/working'),Path.cwd()]
    seen=set()
    choices=[]
    for base in stems:
        if not base.exists():continue
        try: it=base.rglob('*.npz')
        except OSError:continue
        for p in it:
            if p in seen:continue
            seen.add(p)
            name=p.name.lower()
            if 'train' not in name or not any(x in name for x in ['tile','vit7b','dino']):continue
            if kind=='orig' and ('flip' in name or 'hflip' in name):continue
            if kind=='flip' and ('flip' not in name and 'hflip' not in name):continue
            choices.append(p)
    # Search other Kaggle input datasets if not already in project weights.
    if not choices and Path('/kaggle/input').exists():
        for p in Path('/kaggle/input').rglob('*.npz'):
            name=p.name.lower()
            if 'train' not in name or not any(x in name for x in ['tile','vit7b','dino']):continue
            isflip=('flip' in name or 'hflip' in name)
            if isflip!=(kind=='flip'):continue
            choices.append(p)
    if not choices:return None
    choices.sort(key=lambda p:(('resizeoff' not in p.name.lower()),('raw' not in p.name.lower()),len(str(p))))
    report(f"Found candidate {kind} TRAIN tile cache(s): {[str(x) for x in choices[:4]]}")
    return choices[0]


def predict_mil_oof(inp,orig_cache,flip_cache=None,batch=128):
    import torch
    import torch.nn as nn
    mil_dir=inp['mil_dir']; config=json.load(open(mil_dir/'model_config.json'))
    if config.get('head_type')!='MILUncertaintyHead':raise ValueError('This code supports MILUncertaintyHead only (not other MIL head types).')
    fold_df=pd.read_csv(mil_dir/'folds.csv')
    if not {'image_path','fold'}.issubset(fold_df):raise ValueError('folds.csv missing required columns')
    fold_paths=keys(fold_df.image_path,'MIL folds')
    if not set(inp['paths']).issubset(set(fold_paths)):raise ValueError('Not all aligned OOF paths appear in MIL folds.csv')
    fold_lut=dict(zip(fold_paths,fold_df.fold.to_numpy()))
    folds=np.array([int(fold_lut[p]) for p in inp['paths']])
    orig=load_npz_feature(orig_cache,inp['paths'])
    flip=load_npz_feature(flip_cache,inp['paths']) if flip_cache else None
    if flip is None and config.get('use_flip_tta',True):
        report('WARNING: No TRAIN flip feature cache supplied. MIL uncertainty is ORIGINAL-VIEW only; it does not match flip-TTA ensemble.')
    labels_ckpt=list(config.get('labels',[]))
    if set(labels_ckpt)!=set(LABELS):raise ValueError(f'Unexpected MIL labels: {labels_ckpt}')
    ckpt_to_canonical=[labels_ckpt.index(l) for l in LABELS]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    report(f'MIL heads on {device}; cached embeddings {orig.shape}; fold ids {np.unique(folds).tolist()}')
    class Head(nn.Module):
        def __init__(self,hidden_dim):
            super().__init__()
            reduce_dim=config.get('agg_reduce_dim',512)
            d=hidden_dim if reduce_dim in (None,hidden_dim) else int(reduce_dim)
            self.proj=nn.Identity() if d==hidden_dim else nn.Linear(hidden_dim,d)
            self.mlp=nn.Sequential(nn.Linear(d,int(config['head_hidden'])),nn.GELU(),nn.Dropout(float(config['dropout'])),nn.Linear(int(config['head_hidden']),len(labels_ckpt)*2))
            self.softplus=nn.Softplus()
        def forward(self,x):
            out=self.mlp(self.proj(x.float()))
            mu,v=out.chunk(2,dim=-1)
            if config.get('use_softplus',True):mu=self.softplus(mu)
            v=self.softplus(v)+1e-6
            return mu.sum(1),v.sum(1)
    N=len(inp['paths']);mu_out=np.full((N,5),np.nan);var_out=np.full((N,5),np.nan)
    amp_enabled=device.type=='cuda'
    # Test+train heads for each fold are *only* evaluated on their fold's OOF images.
    for f in np.unique(folds):
        f=int(f);inds=np.where(folds==f)[0]
        paths=fold_weight_paths(mil_dir,f)
        m1=np.zeros((len(inds),5),dtype=np.float64)
        m2=np.zeros((len(inds),5),dtype=np.float64)
        components=0
        for wp in paths:
            head=Head(orig.shape[-1]).to(device)
            try:sd=torch.load(wp,map_location='cpu',weights_only=True)
            except TypeError:sd=torch.load(wp,map_location='cpu')
            head.load_state_dict(sd,strict=True);head.eval()
            for X in ([orig,flip] if flip is not None and config.get('use_flip_tta',True) else [orig]):
                means=[];vars=[]
                with torch.no_grad():
                    for ix in range(0,len(inds),batch):
                        xt=torch.from_numpy(X[inds[ix:ix+batch]]).to(device)
                        # Config in supplied notebook has feat_standardize=False.
                        if config.get('feat_standardize',False):
                            # Fit statistics on original TRAIN features for other folds.
                            tr=orig[folds!=f].reshape(-1,orig.shape[-1])
                            fmean=tr.mean(0);fstd=tr.std(0)+1e-6
                            xt=(xt-torch.from_numpy(fmean).to(device)[None,None,:]) / torch.from_numpy(fstd).to(device)[None,None,:]
                        mu,v=head(xt)
                        means.append(mu.cpu().numpy());vars.append(v.cpu().numpy())
                z=np.concatenate(means,axis=0).astype(float);v=np.concatenate(vars,axis=0).astype(float)
                m1+=z;m2+=v+z*z;components+=1
            del head
        mu=m1/components
        var=np.maximum(m2/components-mu*mu,1e-12)
        mu_out[inds]=mu[:,ckpt_to_canonical]
        var_out[inds]=var[:,ckpt_to_canonical]
        report(f'MIL fold {f}: {len(inds)} held-out images, {len(paths)} heads, {components} predictions per image')
    if not np.isfinite(var_out).all():raise ValueError('Missing MIL uncertainty results')
    return mu_out,var_out,folds,('orig+hflip' if flip is not None else 'orig_only')


def variance_table(inp,path):
    path=Path(path)
    data=pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path)
    if 'image_path' not in data:raise ValueError('Variance table needs image_path')
    cols=[f'{t}_var' for t in LABELS]
    if not set(cols).issubset(data):raise ValueError(f'Variance table missing {[c for c in cols if c not in data]}')
    var=from_path('provided_variance',data.image_path,data[cols].to_numpy(float),inp['paths'])
    if np.any(var<=0):raise ValueError('Uncertainty variances must be positive')
    pred=inp['preds'][:,0,:]
    return pred,var,np.full(len(pred),-1),'external_variance_table_UNVERIFIED_FOLD_ORIGIN'


def score_uncertainty(y,mu,var):
    sig=np.sqrt(np.maximum(var,1e-12))
    rows=[]
    for k,t in enumerate(LABELS):
        er=y[:,k]-mu[:,k]
        ae=np.abs(er)
        r=spearmanr(sig[:,k],ae)
        z=er/sig[:,k]
        rows.append({'target':t,'n':len(y),'mean_sigma_g':float(np.mean(sig[:,k])),
                     'mae_g':float(ae.mean()),'rmse_g':float(np.sqrt(np.mean(er*er))),
                     'spearman_sigma_absolute_error':float(r.statistic),
                     'spearman_p_value_exploratory':float(r.pvalue),
                     'gaussian_nll_nats':float(np.mean(.5*(np.log(2*np.pi*var[:,k])+er*er/var[:,k]))),
                     'coverage_68_27':float(np.mean(np.abs(z)<=1)),
                     'coverage_95':float(np.mean(np.abs(z)<=norm.ppf(.975))),
                     'mean_standardized_residual':float(z.mean()),
                     'standardized_residual_rmse':float(np.sqrt((z*z).mean()))})
    return pd.DataFrame(rows)


def experiment2(inp,out,orig_cache=None,flip_cache=None,variance_path=None):
    out.mkdir(parents=True,exist_ok=True)
    if variance_path:
        report(f'Using supplied held-out uncertainty table {variance_path}; provenance is NOT independently verified.')
        mu,var,fold,mode=variance_table(inp,variance_path)
    else:
        p=Path(orig_cache) if orig_cache else discover_npz(inp,'orig')
        q=Path(flip_cache) if flip_cache else discover_npz(inp,'flip')
        if p is None:
            reason=('Cannot perform Experiment 2: no saved TRAIN DINOv3-7B 18-tile embedding NPZ. '
                    'The existing MIL OOF parquet contains MEANS ONLY. Attach original train tile caches '
                    '(orig and preferably hflip) and specify --orig-cache / --flip-cache. '
                    'Without caches, extracting them requires an additional DINOv3-7B backbone pass.')
            (out/'experiment_2_BLOCKED.txt').write_text(reason+'\n')
            report('\n'+reason)
            return None
        mu,var,fold,mode=predict_mil_oof(inp,p,q)
        diff=np.abs(mu-inp['preds'][:,0,:])
        report(f"MIL reconstructed OOF means vs saved MIL OOF means: MAE={diff.mean():.4f} g, max={diff.max():.4f} g (check original training TTA).")
        if diff.mean()>0.5:
            report('WARNING: Reconstructed MIL means differ substantially from existing OOF means; review checkpoint/cache/augmentation provenance before manuscript claims.')
    if not np.isfinite(mu).all() or not np.isfinite(var).all() or np.any(var<=0):raise ValueError('Invalid predictive means or variances')
    y=inp['y']
    metrics=score_uncertainty(y,mu,var)
    metrics.to_csv(out/'mil_uncertainty_metrics.csv',index=False)
    detail={'image_path':inp['paths'],'fold':fold,'inference_views':mode}
    for j,t in enumerate(LABELS):
        detail[f'{t}_true']=y[:,j]
        detail[f'{t}_mean']=mu[:,j]
        detail[f'{t}_var']=var[:,j]
        detail[f'{t}_sigma']=np.sqrt(var[:,j])
        detail[f'{t}_abs_error']=np.abs(y[:,j]-mu[:,j])
    pd.DataFrame(detail).to_csv(out/'mil_uncertainty_oof.csv',index=False)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for j,t in enumerate(LABELS):
            er=np.abs(y[:,j]-mu[:,j]); sig=np.sqrt(var[:,j])
            fig,ax=plt.subplots(figsize=(6,4))
            ax.scatter(sig,er,alpha=0.55,s=18)
            ax.set(xlabel='Predicted standard deviation (g)',ylabel='Absolute prediction error (g)',title=f'{t}: held-out uncertainty vs error')
            fig.tight_layout();fig.savefig(out/f'uncertainty_error_{t}.png',dpi=180);plt.close(fig)
            levels=np.linspace(.1,.99,20)
            empirical=np.array([np.mean(np.abs(y[:,j]-mu[:,j])<=norm.ppf((1+c)/2)*sig) for c in levels])
            fig,ax=plt.subplots(figsize=(5.4,4.3))
            ax.plot(levels,levels,'--',label='ideal');ax.plot(levels,empirical,'o-',label='observed')
            ax.set(xlabel='Nominal Gaussian interval coverage',ylabel='Observed held-out coverage',title=t,xlim=(0,1),ylim=(0,1));ax.legend()
            fig.tight_layout();fig.savefig(out/f'coverage_{t}.png',dpi=180);plt.close(fig)
            orders=np.argsort(sig)
            cover=np.arange(max(5,int(len(y)*.1)),len(y)+1,max(1,len(y)//20))
            if len(cover)==0 or cover[-1]!=len(y): cover=np.r_[cover,len(y)]
            selective=np.array([er[orders[:z]].mean() for z in cover])
            fig,ax=plt.subplots(figsize=(5.4,4.3))
            ax.plot(cover/len(y),selective,'o-')
            ax.set(xlabel='Fraction of lowest-uncertainty images retained',ylabel='Mean absolute error (g)',title=f'{t}: selective prediction')
            fig.tight_layout();fig.savefig(out/f'risk_coverage_{t}.png',dpi=180);plt.close(fig)
    except ImportError:report('matplotlib unavailable: metrics saved, charts skipped')
    (out/'uncertainty_provenance.json').write_text(json.dumps({'view_mode':mode,'n':len(y),'heldout_fold_from_mil_folds_csv':variance_path is None,'warning':'These are raw uncalibrated model variances. Do not interpret coverage as calibrated or uncertainty improvement as established.'},indent=2))
    report('\nMIL OOF UNCERTAINTY AUDIT:\n'+metrics[['target','spearman_sigma_absolute_error','gaussian_nll_nats','coverage_68_27','coverage_95']].to_string(index=False,float_format=lambda n:f'{n:.4f}'))
    return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run',choices=['both','ensemble','uncertainty'],default='both')
    p.add_argument('--s5-dir',default=None,help='Folder with df_model_input_multiscale.csv etc.')
    p.add_argument('--mil-dir',default=None,help='Folder with model_config.json, MIL fold weights and oof_predictions.parquet')
    p.add_argument('--orig-cache',default=None,help='Original TRAIN 18-tile DINOv3-7B features .npz (X + image_paths)')
    p.add_argument('--flip-cache',default=None,help='Horizontally flipped TRAIN 18-tile features .npz')
    p.add_argument('--variance-table',default=None,help='Optional externally precomputed MIL HELD-OUT variances CSV/parquet with <target>_var and image_path')
    p.add_argument('--n-meta-folds',type=int,default=5)
    p.add_argument('--output',default='/kaggle/working/csiro_audit' if Path('/kaggle/working').exists() else '/mnt/data/csiro_audit')
    args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    s5=find_dir(args.s5_dir,'/kaggle/input/final-ensemble-weights','oof_preds_multiscale.npy')
    mil=find_dir(args.mil_dir,'/kaggle/input/weights-tiles3x6-off-raw-mil-deep3-hfliptta/content/weights_tiles3x6_off_raw_MIL_deep3_hflipTTA','model_config.json')
    report(f'S5 directory: {s5}\nMIL directory: {mil}\nOutput: {out}')
    inp=load_inputs(s5,mil)
    if args.run in ('ensemble','both'):experiment1(inp,out,args.n_meta_folds)
    if args.run in ('uncertainty','both'):experiment2(inp,out,args.orig_cache,args.flip_cache,args.variance_table)
    report(f'Files written under {out}')

if __name__=='__main__':main()
