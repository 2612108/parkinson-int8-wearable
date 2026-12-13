import pandas as pd, numpy as np, sys
from scipy.stats import spearmanr
U='/mnt/user-data/uploads/PARKINSON/reports/'
runs=sys.argv[1:] or ['p56n0','p56n1','p56d0','p56d1']
lg=lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
out=[]
for r in runs:
    s=pd.read_csv(U+f'{r}/strat_sat.csv',dtype={'sid':str})
    d=pd.read_csv(U+f'{r}/patient_preds_PD_vs_HC_raw.csv',dtype={'Unnamed: 0':str}).rename(columns={'Unnamed: 0':'sid'})
    d['sid']=d.sid.astype(str).str.zfill(3); s['sid']=s.sid.astype(str).str.zfill(3)
    s=s.merge(d[['sid','clean|fp32']],on='sid'); s['dlogit']=lg(s.p)-lg(s['clean|fp32'])
    s['fam']=s.variant.str.replace(r'_\d+$','',regex=True); s['run']=r; out.append(s)
S=pd.concat(out)
pd_=S[S.y==1].copy()
pd_['tert']=pd_.groupby(['run','variant']).tremor_ratio.transform(lambda v: pd.qcut(v,3,labels=['low','mid','high']))
for fam in ['ptq','qat','ptqd300','ptqcb300','ptqd2k','ptqcb2k']:
    x=pd_[pd_.fam==fam]
    if not len(x): continue
    rho_s=spearmanr(x.tremor_ratio,x.sat_mean).correlation; rho_d=spearmanr(x.tremor_ratio,x.dlogit).correlation
    g=x.groupby('tert',observed=True).agg(sat=('sat_mean','mean'),satmax=('sat_max_layer','mean'),dlog=('dlogit','mean'),absd=('dlogit',lambda v: np.mean(np.abs(v))))
    print(f"{fam:9s} n={len(x)} rho(tremor,sat)={rho_s:+.2f} rho(tremor,dlogit)={rho_d:+.2f}")
    print(g.round(4).to_string())
S.to_csv('/home/claude/rev1/r7_sat_'+'_'.join(runs)+'.csv',index=False)
