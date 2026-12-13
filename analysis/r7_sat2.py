import pandas as pd, numpy as np, sys
from scipy.stats import spearmanr
f=sys.argv[1]
S=pd.read_csv(f,dtype={'sid':str})
g=S.groupby(['run','variant','fold'])
S['rq']=g.p.rank(pct=True); S['rf']=g['clean|fp32'].rank(pct=True); S['drank']=S.rq-S.rf
P=S[S.y==1].copy(); P['tert']=P.groupby(['run','variant']).tremor_ratio.transform(lambda v: pd.qcut(v,3,labels=['low','mid','high']))
P['fam']=P.variant.str.replace(r'_\d+$','',regex=True)
print('FP32 median p by tertile', P[P.variant=='ptq'].groupby('tert',observed=True)['clean|fp32'].median().round(4).to_dict())
for fam in ['ptq','ptqd300','ptqcb300','ptqd2k','ptqcb2k','qat']:
    x=P[P.fam==fam]
    if not len(x): continue
    G=x.groupby('tert',observed=True)
    print(f"{fam:9s} rho(tremor,sat)={spearmanr(x.tremor_ratio,x.sat_mean).correlation:+.2f} rho(tremor,drank)={spearmanr(x.tremor_ratio,x.drank).correlation:+.2f}",
      'sat% low/mid/high', (G.sat_mean.mean()*100).round(3).tolist(), 'maxlayer%', (G.sat_max_layer.mean()*100).round(3).tolist(),
      'drank', G.drank.mean().round(4).tolist(), '|drank|', G.drank.apply(lambda v: v.abs().mean()).round(4).tolist(), 'p>=.996 share', round((x.p>=0.996).mean(),3))
