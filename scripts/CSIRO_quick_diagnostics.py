#!/usr/bin/env python3
"""Compute paper-ready, CPU-only diagnostics from the saved CSIRO results.

Does not train a model, modify the original OOF predictions, or infer unseen data.
Requires pandas, numpy, scipy and matplotlib.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TARGETS=['Dry_Clover_g','Dry_Dead_g','Dry_Green_g','Dry_Total_g','GDM_g']
MODELS=['MIL','S5-DINO','S5-SigLIP','Simple mean','Per-target + constraints']

def analyze(predfile,uncfile,calfile,out):
    out.mkdir(parents=True, exist_ok=True)
    P=pd.read_csv(predfile)
    U=pd.read_csv(uncfile)
    rows=[]; folds=[]
    for m in MODELS:
        for target in TARGETS:
            y=P['true_'+target].to_numpy(dtype=float)
            yh=P[m+'__'+target].to_numpy(dtype=float)
            mae=np.mean(np.abs(y-yh)); rmse=np.sqrt(np.mean((y-yh)**2))
            rows.append({'model':m,'target':target,'n':len(y),'MAE_g':mae,'RMSE_g':rmse})
            for f,part in P.groupby('meta_fold'):
                yf=part['true_'+target].to_numpy(float)
                pred=part[m+'__'+target].to_numpy(float)
                folds.append({'model':m,'target':target,'meta_fold':int(f),'MAE_g':np.mean(np.abs(yf-pred)),'RMSE_g':np.sqrt(np.mean((yf-pred)**2))})
    pd.DataFrame(rows).to_csv(out/'target_MAE_RMSE.csv', index=False)
    pd.DataFrame(folds).to_csv(out/'meta_fold_MAE_RMSE.csv',index=False)
    # Selective prediction based on ORIGINAL-VIEW MIL uncertainty (not ensemble TTA)
    risk=[]; corr=[]
    N=len(U)
    for t in TARGETS:
        sig=U[t+'_sigma'].to_numpy(float)
        true=U[t+'_true'].to_numpy(float)
        pred=U[t+'_mean'].to_numpy(float)
        err=np.abs(true-pred)
        rho,pval=spearmanr(sig,err)
        corr.append({'target':t,'n':N,'Spearman_rho':rho,'exploratory_p_value':pval})
        sorted_idx=np.argsort(sig,kind='mergesort')
        for frac in np.linspace(.1,1.,19):
            n=max(1,int(np.ceil(N*frac)))
            mae_selected=err[sorted_idx[:n]].mean()
            risk.append({'target':t,'retained_fraction':frac,'n_retained':n,'uncertainty_selected_MAE_g':mae_selected,'all_images_MAE_g':err.mean(),'oracle_lower_bound_MAE_g':np.sort(err)[:n].mean()})
    pd.DataFrame(risk).to_csv(out/'selective_risk_curve.csv',index=False)
    pd.DataFrame(corr).to_csv(out/'uncertainty_error_correlations.csv',index=False)
    # Build visuals
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,t in zip(axs.flat,TARGETS):
        true=U[t+'_true'].to_numpy(float)
        pred=U[t+'_mean'].to_numpy(float)
        sig=U[t+'_sigma'].to_numpy(float)
        c=ax.scatter(true,pred,c=np.log1p(np.maximum(sig,0)),cmap='viridis',s=11,alpha=.7)
        lim=max(np.max(true),np.max(pred))*1.04
        ax.plot([0,lim],[0,lim],linestyle='--',linewidth=1,color='black')
        ax.set_xlim(0,lim);ax.set_ylim(0,lim)
        ax.set_title(t.replace('Dry_','').replace('_g',''))
        ax.set_xlabel('Observed biomass (g)');ax.set_ylabel('MIL prediction (g)')
    axs.flat[-1].axis('off')
    fig.suptitle('Original-view held-out MIL predictions; colour = log(1 + predicted SD)',fontsize=13)
    fig.savefig(out/'MIL_scatter_by_uncertainty.png',dpi=220,bbox_inches='tight')
    plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    riskdf=pd.DataFrame(risk)
    for ax,t in zip(axs.flat,TARGETS):
        sub=riskdf[riskdf.target==t]
        x=100*sub.retained_fraction.to_numpy()
        ax.plot(x,sub.uncertainty_selected_MAE_g,label='Lowest predicted SD')
        ax.plot(x,sub.all_images_MAE_g,label='Full-data MAE (reference)',linestyle='--')
        ax.plot(x,sub.oracle_lower_bound_MAE_g,label='Oracle (lower bound)',linestyle=':')
        ax.set_title(t.replace('Dry_','').replace('_g',''))
        ax.set_xlabel('Images retained (%)');ax.set_ylabel('Mean absolute error (g)')
    axs.flat[-1].axis('off');axs.flat[0].legend(loc='best',fontsize=8)
    fig.suptitle('Selective-prediction risk from held-out original-view MIL uncertainty',fontsize=13)
    fig.savefig(out/'MIL_selective_risk_curves.png',dpi=220,bbox_inches='tight');plt.close(fig)
    C=pd.read_csv(calfile)
    C.to_csv(out/'calibration_comparison_including_68pct.csv',index=False)
    print('Target metrics, correlations, selective risk, figures saved to',out)
    print(pd.DataFrame(rows).query('model=="Simple mean" or model=="Per-target + constraints"').round(3).to_string(index=False))
    print('At retained fraction 0.8:')
    print(riskdf[np.isclose(riskdf.retained_fraction,.8)].round(3).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',default='/mnt/data/csiro_analysis_extracted/crossfit_predictions.csv')
    p.add_argument('--uncertainty',default='/mnt/data/csiro_analysis_extracted/mil_uncertainty_oof.csv')
    p.add_argument('--calibration',default='/mnt/data/CSIRO_MIL_Calibration/calibration_comparison.csv')
    p.add_argument('--output',default='/mnt/data/CSIRO_Quick_Results')
    a=p.parse_args()
    analyze(Path(a.predictions),Path(a.uncertainty),Path(a.calibration),Path(a.output))
