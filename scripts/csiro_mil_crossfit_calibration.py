#!/usr/bin/env python3
"""Cross-fitted calibration of CSIRO MIL uncertainty OOF predictions.

Input: csiro_experiments_1_2_results.zip with mil_uncertainty_oof.csv and
crossfit_predictions.csv. Works on CPU, without models or feature extraction.

Methodology:
 - five image-disjoint meta-folds from existing Experiment 1, used as held-out
   evaluation sets for each target's calibration constants;
 - Gaussian 'variance temperature' c = sqrt(mean((y-mu)^2/var)) on calibration
   images (MLE for a Gaussian scale parameter with fixed mu);
 - normalized split-conformal intervals q * sigma, with q the split-conformal
   quantile of |y-mu|/sigma, estimated separately for 68.27% and 95%;
 - absolute-residual split-conformal intervals as a scale-free comparator.

Caveats:
 - Preds are held-out OOF predictions from different, overlapping base model
   training folds, not a conventional fixed predictor on independent calibration
   samples; reported results are exploratory cross-fitted diagnostics rather
   than a formal finite-sample conformal guarantee.
 - The uncertainty reconstruction uses original-view embeddings only.
   Calibration factors should NOT be applied uncritically to full flip-TTA
   uncertainty, whose distribution differs.
"""
from __future__ import annotations
import argparse
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

TARGETS = ('Dry_Clover_g','Dry_Dead_g','Dry_Green_g','Dry_Total_g','GDM_g')
P_LEVELS = (0.6827, 0.95)
Z_LEVELS = (1.0, 1.959963984540054)
SIGMA_MIN = 1e-8


def load(source: Path) -> tuple[pd.DataFrame,pd.DataFrame,dict]:
    if source.is_dir():
        unc = pd.read_csv(source / 'mil_uncertainty_oof.csv')
        folds = pd.read_csv(source / 'crossfit_predictions.csv')
        p = source / 'uncertainty_provenance.json'
        provenance = json.loads(p.read_text()) if p.exists() else {}
    elif source.suffix.lower() == '.zip':
        with ZipFile(source) as z:
            unc = pd.read_csv(io.BytesIO(z.read('mil_uncertainty_oof.csv')))
            folds = pd.read_csv(io.BytesIO(z.read('crossfit_predictions.csv')))
            provenance = json.loads(z.read('uncertainty_provenance.json')) if 'uncertainty_provenance.json' in z.namelist() else {}
    else:
        raise ValueError('Input must be the results ZIP or an extracted results directory')
    if unc.image_path.duplicated().any() or folds.image_path.duplicated().any():
        raise ValueError('Duplicate image_path: cannot align OOF records safely')
    if set(unc.image_path) != set(folds.image_path):
        raise ValueError('Image sets differ between uncertainty and ensemble results')
    if 'meta_fold' not in folds:
        raise ValueError('crossfit_predictions.csv lacks meta_fold')
    fold_info = folds[['image_path','meta_fold']].copy()
    if 'group_id' in folds:
        fold_info['group_id'] = folds['group_id']
    merged = unc.merge(fold_info, on='image_path', how='left', validate='one_to_one')
    if merged.meta_fold.isna().any():
        raise ValueError('Missing evaluation-fold assignments')
    if 'group_id' in merged and merged.groupby('group_id').meta_fold.nunique().gt(1).any():
        raise ValueError('Some groups split across evaluation folds')
    if len(merged.meta_fold.unique()) != 5:
        raise ValueError('Expect five distinct meta folds')
    for target in TARGETS:
        for suffix in ('true','mean','sigma'):
            if f'{target}_{suffix}' not in merged:
                raise ValueError(f'Missing {target}_{suffix}')
    return merged, folds, provenance


def quantile_conformal(scores: np.ndarray, coverage: float) -> float:
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        raise ValueError('No finite calibration scores')
    kth = min(n, math.ceil((n + 1) * coverage))
    return float(np.partition(scores, kth-1)[kth-1])


def gaussian_nll(y, mu, sigma):
    sigma = np.maximum(sigma, SIGMA_MIN)
    return float(np.mean(0.5*np.log(2*np.pi*sigma*sigma)+0.5*((y-mu)/sigma)**2))


def metrics(y, mu, lo, hi):
    assert y.shape == mu.shape == lo.shape == hi.shape
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi-lo)), float(np.median(hi-lo))


def calibrate(source: Path, out: Path) -> dict:
    out.mkdir(parents=True,exist_ok=True)
    df, _, provenance = load(source)
    records=[]
    fold_records=[]
    for target in TARGETS:
        y=df[f'{target}_true'].to_numpy(dtype=float)
        mu=df[f'{target}_mean'].to_numpy(dtype=float)
        sigma=df[f'{target}_sigma'].to_numpy(dtype=float)
        if not (np.isfinite(y).all() and np.isfinite(mu).all() and np.isfinite(sigma).all()):
            raise ValueError(f'Nonfinite uncertainty data: {target}')
        if (sigma < 0).any():
            raise ValueError(f'Negative sigma: {target}')
        sigma=np.maximum(sigma,SIGMA_MIN)
        fold=df.meta_fold.to_numpy(dtype=int)
        errors=np.abs(y-mu)
        z=errors/sigma
        n=len(y)
        cf={key:np.full(n,np.nan) for key in [
            'gauss_sigma','norm_hw_68','norm_hw_95','abs_hw_68','abs_hw_95']}
        for f in sorted(np.unique(fold)):
            cal=fold!=f
            ev=fold==f
            if np.count_nonzero(cal)<20 or np.count_nonzero(ev)<10:
                raise ValueError('Insufficient fold size')
            # Closed-form Gaussian NLL-optimal variance multiplier on calibration set.
            temp=float(np.sqrt(np.mean(z[cal]**2)))
            cf['gauss_sigma'][ev]=temp*sigma[ev]
            one={'target':target,'meta_fold':int(f),'n_calibration':int(cal.sum()),'n_evaluation':int(ev.sum()),'gaussian_temperature':temp}
            for p,label in zip(P_LEVELS,('68','95')):
                q_norm=quantile_conformal(z[cal],p)
                q_abs=quantile_conformal(errors[cal],p)
                cf[f'norm_hw_{label}'][ev]=q_norm*sigma[ev]
                cf[f'abs_hw_{label}'][ev]=q_abs
                one[f'q_normalized_{label}']=q_norm
                one[f'q_absolute_g_{label}']=q_abs
            fold_records.append(one)
        for key,values in cf.items():
            if not np.isfinite(values).all():
                raise ValueError(f'Incomplete predictions: {target}/{key}')
        for i in range(n):
            records.append(dict(image_path=df.image_path.iloc[i],meta_fold=int(fold[i]),target=target,
                observed_g=float(y[i]),predicted_g=float(mu[i]),raw_sigma_g=float(sigma[i]),
                gaussian_calibrated_sigma_g=float(cf['gauss_sigma'][i]),
                normalized_halfwidth_68_g=float(cf['norm_hw_68'][i]),
                normalized_halfwidth_95_g=float(cf['norm_hw_95'][i]),
                absolute_halfwidth_68_g=float(cf['abs_hw_68'][i]),
                absolute_halfwidth_95_g=float(cf['abs_hw_95'][i])))
    tab=pd.DataFrame.from_records(records)
    tab.to_csv(out/'crossfit_calibrated_intervals.csv',index=False)
    pd.DataFrame(fold_records).to_csv(out/'calibration_fold_parameters.csv',index=False)
    reports=[]
    methods=['Uncalibrated Gaussian','Gaussian variance scaling','Normalized conformal','Absolute residual conformal']
    for target in TARGETS:
        subset=tab[tab.target==target].copy()
        y=subset.observed_g.to_numpy()
        mu=subset.predicted_g.to_numpy()
        raw=subset.raw_sigma_g.to_numpy()
        temp=subset.gaussian_calibrated_sigma_g.to_numpy()
        for method in methods:
            if method=='Uncalibrated Gaussian':
                hw68=Z_LEVELS[0]*raw;hw95=Z_LEVELS[1]*raw
                nll=gaussian_nll(y,mu,raw)
            elif method=='Gaussian variance scaling':
                hw68=Z_LEVELS[0]*temp;hw95=Z_LEVELS[1]*temp
                nll=gaussian_nll(y,mu,temp)
            elif method=='Normalized conformal':
                hw68=subset.normalized_halfwidth_68_g.to_numpy()
                hw95=subset.normalized_halfwidth_95_g.to_numpy()
                nll=np.nan
            else:
                hw68=subset.absolute_halfwidth_68_g.to_numpy()
                hw95=subset.absolute_halfwidth_95_g.to_numpy()
                nll=np.nan
            cov68,width68,median68=metrics(y,mu,mu-hw68,mu+hw68)
            cov95,width95,median95=metrics(y,mu,mu-hw95,mu+hw95)
            reports.append({'target':target,'method':method,'n':len(y),'coverage_68':cov68,'coverage_95':cov95,
                            'mean_width_68_g':width68,'mean_width_95_g':width95,
                            'median_width_68_g':median68,'median_width_95_g':median95,
                            'gaussian_nll_nats':nll})
    results=pd.DataFrame(reports)
    results.to_csv(out/'calibration_comparison.csv',index=False)
    # Fit one deployment-time set of parameters from all OOF labels, strictly
    # separate from the cross-fitted evaluation metrics above.
    deploy=[]
    for target in TARGETS:
        sub=tab[tab.target==target]
        e=np.abs(sub.observed_g.to_numpy()-sub.predicted_g.to_numpy())
        sigma=np.maximum(sub.raw_sigma_g.to_numpy(),SIGMA_MIN)
        z=e/sigma
        deploy.append({'target':target,'n_reference':len(sub),
              'gaussian_variance_scale':float(np.mean(z*z)),
              'gaussian_sigma_temperature':float(np.sqrt(np.mean(z*z))),
              'normalized_q68':quantile_conformal(z,P_LEVELS[0]),
              'normalized_q95':quantile_conformal(z,P_LEVELS[1]),
              'absolute_halfwidth68_g':quantile_conformal(e,P_LEVELS[0]),
              'absolute_halfwidth95_g':quantile_conformal(e,P_LEVELS[1])})
    deploy_data={'reference_inference_view':provenance.get('view_mode','unknown'),
      'warning':'Calibration fitted to original-view OOF MIL reconstruction. Different inference pipeline (e.g. flip-TTA or final heterogeneous blend) requires recalibration and separate validation. OOF base predictors share training samples; no formal conformal coverage guarantee is claimed.',
      'per_target':deploy}
    (out/'full_oof_reference_factors.json').write_text(json.dumps(deploy_data,indent=2))
    (out/'calibration_provenance.json').write_text(json.dumps({'source':str(source),'uncertainty_provenance':provenance,
      'evaluation':'Five meta-fold cross-fit; calibration constants estimated only on other four folds',
      'folds':sorted(df.meta_fold.unique().tolist()),'n':len(df),
      'caveat':'Uses original-view MIL reconstructed OOF results. OOF base models have overlapping training sets, so classical split-conformal exchangeability conditions need not hold.'},indent=2))

    # Compact graphic suitable for a paper draft.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(13,4.5))
        labels=[k.replace('Dry_','').replace('_g','') for k in TARGETS]
        xx=np.arange(len(TARGETS))
        colors={'Uncalibrated Gaussian':'#9B9B9B','Gaussian variance scaling':'#DD8F2D',
                'Normalized conformal':'#3169AB','Absolute residual conformal':'#43A078'}
        width=.19
        for k,m in enumerate(methods):
            vals=[results.loc[(results.target==t)&(results.method==m),'coverage_95'].iloc[0] for t in TARGETS]
            axes[0].bar(xx+(k-1.5)*width, vals,width,label=m,color=colors[m])
        axes[0].axhline(.95,color='black',linestyle='--',linewidth=1,label='Nominal 95%')
        axes[0].set_xticks(xx,labels)
        axes[0].set_ylim(0,1.05)
        axes[0].set_ylabel('Empirical 95% interval coverage')
        axes[0].set_title('Out-of-fold uncertainty calibration')
        for k,m in enumerate(methods):
            vals=[results.loc[(results.target==t)&(results.method==m),'mean_width_95_g'].iloc[0] for t in TARGETS]
            axes[1].bar(xx+(k-1.5)*width, vals,width,color=colors[m],label=m)
        axes[1].set_xticks(xx,labels)
        axes[1].set_ylabel('Mean 95% interval width (g)')
        axes[1].set_yscale('symlog',linthresh=2)
        axes[1].set_title('Coverage–width tradeoff (symlog scale)')
        axes[1].legend(loc='upper left',fontsize=7)
        fig.tight_layout()
        fig.savefig(out/'calibration_coverage_width.png',dpi=200,bbox_inches='tight')
        plt.close(fig)
    except ImportError:
        pass

    summary=[]
    summary.append('# CSIRO MIL uncertainty calibration — cross-fitted evaluation')
    summary.append('')
    summary.append(f"Dataset: {len(df)} OOF pasture images. Reconstructed MIL view mode: **{provenance.get('view_mode','unknown')}**. Each image belongs to one of five meta-evaluation folds; per-target scale factors are fitted on other folds only.")
    summary.append('')
    summary.append('## 95% prediction intervals: empirical coverage / mean full width (g)')
    summary.append('')
    cols=['Target','Raw Gaussian','Gaussian scaled','Normalized conformal','Absolute conformal']
    summary.append('| '+' | '.join(cols)+' |')
    summary.append('|'+'|'.join(['---']*len(cols))+'|')
    for t in TARGETS:
        v=[t]
        for m in methods:
            r=results[(results.target==t)&(results.method==m)].iloc[0]
            v.append(f"{r.coverage_95:.1%} / {r.mean_width_95_g:.1f}")
        summary.append('| '+' | '.join(v)+' |')
    summary.append('')
    summary.append('## Interpretation')
    summary.append('')
    summary.append('- Separate **coverage** and **interval width**. Better coverage is trivial if intervals become excessively wide.')
    summary.append('- Gaussian variance scaling is fit with NLL-optimal temperature on each calibration split, but extreme near-zero variance outliers can cause very large temperatures (notably clover).')
    summary.append('- Normalized conformal uses calibration quantiles of `abs(y-mu) / max(sigma,1e-8)`; absolute conformal uses `abs(y-mu)` and discards the uncertainty model ranking.')
    summary.append('- These are cross-fitted empirical diagnostics on the saved original-view OOF MIL reconstruction. Do not claim distribution-free future coverage: base models are trained on overlapping folds and the full horizontal-flip inference pipeline has not been recalibrated.')
    summary.append('- The full-data factors in `full_oof_reference_factors.json` are **reference estimates only**, not independent validation or safe drop-in corrections for the flip-TTA/final three-model ensemble.')
    summary.append('')
    (out/'calibration_report.md').write_text('\n'.join(summary)+'\n')
    return {'report':results,'summary':'\n'.join(summary),'n':len(df)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,default=Path('/mnt/data/csiro_experiments_1_2_results.zip'))
    ap.add_argument('--output',type=Path,default=Path('/mnt/data/CSIRO_MIL_Calibration'))
    args=ap.parse_args()
    o=calibrate(args.input,args.output)
    print(o['summary'])
    print('\nOutputs saved to',args.output)

if __name__=='__main__':main()
