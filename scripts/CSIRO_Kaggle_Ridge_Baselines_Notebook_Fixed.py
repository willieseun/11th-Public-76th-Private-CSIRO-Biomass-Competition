#!/usr/bin/env python3
"""Low-cost OOF Ridge baselines/feature ablations for CSIRO Image2Biomass.

Uses PRECOMPUTED multi-scale DINOv3 / SigLIP feature CSV files already present
in the user's Kaggle dataset. Does NOT load/retrain the vision encoders.

The 'coarse 2x2 proxy' is NOT a full-image DINOv3 baseline. To claim a true
full-image baseline, extract full-image embeddings separately.
"""
from pathlib import Path
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

TARGETS=['Dry_Clover_g','Dry_Dead_g','Dry_Green_g','Dry_Total_g','GDM_g']
WEIGHTS=np.array([0.1,0.1,0.1,0.5,0.2],dtype=float)

def official_r2(y,p):
    # One common WEIGHTED mean of all 5*N observations, as in the official competition.
    w=np.broadcast_to(WEIGHTS,(len(y),5)); ym=np.sum(w*y)/np.sum(w)
    return 1.-np.sum(w*(y-p)**2)/np.sum(w*(y-ym)**2)

def macro_r2(y,p):
    t=np.array([r2_score(y[:,i],p[:,i]) for i in range(5)])
    return np.dot(WEIGHTS,t)/np.sum(WEIGHTS)

def locate(name,explicit):
    if explicit and Path(explicit).exists(): return Path(explicit)
    paths=sorted(Path('/kaggle/input').glob('**/'+name)) if Path('/kaggle/input').exists() else []
    if not paths: raise FileNotFoundError(f'Attach your final-ensemble-weights dataset; missing {name}')
    return paths[0]

def load(path, expected_features):
    df=pd.read_csv(path)
    req=['image_path','group_id',*TARGETS]
    missing=[c for c in req if c not in df]
    if missing: raise ValueError(f'{path} missing {missing}')
    feature_cols=[c for c in df.columns if c not in req]
    if len(feature_cols)!=expected_features:
        raise ValueError(f'{path}: got {len(feature_cols)} features, expected {expected_features}. Inspect extraction layout first.')
    if set(feature_cols)==set(map(str,range(expected_features))):
        feature_cols=list(map(str,range(expected_features)))
    if df['image_path'].duplicated().any(): raise ValueError('Duplicate image paths')
    return df,df[feature_cols].to_numpy(dtype=np.float32)

def features(raw, variant):
    n=len(raw)
    if variant.startswith('DINO-SigLIP'):
        z=raw.reshape(n,13,1293)
        dino=z[:,:,:1280]; sig=z[:,:,1280:1291]; rgb=z[:,:,1291:]
    else:
        z=raw.reshape(n,13,1282)
        dino=z[:,:,:1280]; rgb=z[:,:,1280:];sig=None
    if 'coarse 2x2' in variant:
        return np.nanmean(dino[:,9:13,:],axis=1)
    if 'pooled DINO+RGB+Sem' in variant:
        v=np.concatenate([dino,sig,rgb],axis=2)
    elif 'pooled DINO+RGB' in variant:
        v=np.concatenate([dino,rgb],axis=2)
    elif 'pooled DINO only' in variant:
        v=dino
    else:
        raise ValueError(variant)
    return np.concatenate([np.nanmean(v,axis=1),np.nanstd(v,axis=1)],axis=1)

def fit_predict_cv(X,y,groups,alphas):
    out=np.full_like(y,np.nan,dtype=float); chosen=[]
    outer=GroupKFold(n_splits=3)
    for f,(tr,va) in enumerate(outer.split(X,y,groups)):
        # Inner CV selects alpha using ONLY outer-training labels.
        inner=GroupKFold(n_splits=3)
        best_score=-np.inf;alpha_best=None
        for alpha in alphas:
            inner_pred=np.full_like(y[tr],np.nan,dtype=float)
            for itr,iva in inner.split(X[tr],y[tr],groups[tr]):
                pipe=make_pipeline(SimpleImputer(strategy='mean'),StandardScaler(),
                                   Ridge(alpha=alpha,solver='lsqr',tol=1e-4,max_iter=800))
                pipe.fit(X[tr][itr],y[tr][itr]); inner_pred[iva]=pipe.predict(X[tr][iva])
            score=official_r2(y[tr],inner_pred)
            if score>best_score: best_score=score;alpha_best=alpha
        pipe=make_pipeline(SimpleImputer(strategy='mean'),StandardScaler(),
                           Ridge(alpha=alpha_best,solver='lsqr',tol=1e-4,max_iter=800))
        pipe.fit(X[tr],y[tr]);out[va]=pipe.predict(X[va]);chosen.append({'fold':f,'alpha':alpha_best,'n_train':len(tr),'n_val':len(va)})
    assert np.isfinite(out).all()
    return out,chosen

def run(args):
    dino=locate('df_model_input_multiscale.csv',args.dino_csv)
    sem=locate('df_model_input_siglip.csv',args.siglip_csv)
    a,xa=load(dino,13*1282)
    b,xb=load(sem,13*1293)
    # Align all variants on precisely the same images and target values.
    order_a=np.argsort(a['image_path'].astype(str).to_numpy())
    order_b=np.argsort(b['image_path'].astype(str).to_numpy())
    a=a.iloc[order_a].reset_index(drop=True); xa=xa[order_a]
    b=b.iloc[order_b].reset_index(drop=True); xb=xb[order_b]
    if a.image_path.tolist()!=b.image_path.tolist():
        raise ValueError('Input CSV image sets differ; align them before this analysis')
    if not np.allclose(a[TARGETS],b[TARGETS],atol=1e-5,rtol=0): raise ValueError('Ground truth differs across CSVs')
    y=a[TARGETS].to_numpy(float)
    groups=a['group_id'].astype(str).to_numpy()
    print('n_images',len(a),'unique_group_ids',len(np.unique(groups)), '\nNOTE group_id may just be image ID; not a geographic/paddock leakage guard.')
    variants=[
        ('S5-DINO','DINO pooled DINO only'),
        ('S5-DINO','DINO pooled DINO+RGB'),
        ('S5-DINO','DINO coarse 2x2'),
        ('DINO-SigLIP','DINO-SigLIP pooled DINO only'),
        ('DINO-SigLIP','DINO-SigLIP pooled DINO+RGB'),
        ('DINO-SigLIP','DINO-SigLIP pooled DINO+RGB+Sem'),
    ]
    rows=[]; preds=[]; alphas=[float(x) for x in args.alphas.split(',')]
    for source,name in variants:
        X=features(xa if source=='S5-DINO' else xb,name)
        pred,folds=fit_predict_cv(X,y,groups,alphas)
        m={'variant':name,'n':len(y),'official_global_R2':official_r2(y,pred),'weighted_targetwise_R2':macro_r2(y,pred),
           'alpha_by_fold':str([x['alpha'] for x in folds])}
        for i,t in enumerate(TARGETS):
            m['MAE_'+t]=float(np.mean(np.abs(y[:,i]-pred[:,i])))
            m['RMSE_'+t]=float(np.sqrt(np.mean((y[:,i]-pred[:,i])**2)))
            m['R2_'+t]=float(r2_score(y[:,i],pred[:,i]))
        rows.append(m)
        q=pd.DataFrame({'image_path':a.image_path,'group_id':groups,'variant':name})
        for i,t in enumerate(TARGETS): q['true_'+t]=y[:,i];q['pred_'+t]=pred[:,i]
        preds.append(q)
        print(name,round(m['official_global_R2'],5),round(m['weighted_targetwise_R2'],5))
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'ridge_baseline_scores.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(out/'ridge_baseline_oof.csv',index=False)
    print('Results saved to',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dino-csv',default='')
    parser.add_argument('--siglip-csv',default='')
    parser.add_argument('--alphas',default='1,10,100')
    parser.add_argument('--out',default='/kaggle/working/csiro_ridge_baselines')
    # Kaggle/Jupyter injects kernel arguments (for example, -f kernel.json).
    # Ignore those only when invoked inside a notebook; retain strict CLI
    # argument checking for normal `python script.py --flags ...` usage.
    args = parser.parse_args([] if 'ipykernel' in sys.modules else None)
    run(args)
