import pandas as pd, numpy as np, re
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
from folds import P
U='/mnt/user-data/uploads/PARKINSON/reports/'
sex=dict(zip(P.id.astype(int),P.gender))
rows=[]
for r in ['p56w0','p56w1','p56w2','p56y0','p56y1']:
    d=pd.read_csv(U+f'{r}/patient_preds_PD_vs_HC_raw.csv').rename(columns={'Unnamed: 0':'id'})
    f=d['meta|fold'].values; y=d.y.values; sx=d.id.map(sex).values
    cols=[c for c in d.columns if c.startswith('clean|')]
    R={}
    for c in cols:
        p=d[c].values; rn=np.zeros(len(p))
        for k in range(5): m=f==k; rn[m]=(rankdata(p[m])-0.5)/m.sum()
        R[c[6:]]=rn
    for g in ['female','male']:
        m=sx==g; base=A(y[m],R['fp32'][m])
        for v,rn in R.items():
            fam=re.sub(r'_\d+$','',v)
            rows.append(dict(run=r,sex=g,variant=v,fam=fam,auc=A(y[m],rn[m]),loss=A(y[m],rn[m])-base,n=int(m.sum()),n_hc=int((y[m]==0).sum())))
D=pd.DataFrame(rows)
print(D.groupby('sex')[['n','n_hc']].first())
print('FP32 AUROC by sex', D[D.variant=='fp32'].groupby('sex').auc.agg(['min','max','mean']).round(3).to_dict())
for fam in ['ptq','ptqd300','ptqcb300','ptqd2k','ptqcb2k','ptqk300','ptqk2k','qat','ptq_a16']:
    x=D[D.fam==fam]
    if not len(x): continue
    s=x.groupby('sex').loss.agg(mean='mean',worst='min',share=lambda v: np.mean(v<-0.05)).round(3)
    piv=x.pivot_table(index=['run','variant'],columns='sex',values='loss'); diff=piv.female-piv.male
    print(f"{fam:9s} F mean {s.loc['female','mean']:+.3f} >0.05 {s.loc['female','share']*100:4.0f}% worst {s.loc['female','worst']:+.3f} | M mean {s.loc['male','mean']:+.3f} >0.05 {s.loc['male','share']*100:4.0f}% worst {s.loc['male','worst']:+.3f} | F-M {diff.mean():+.3f} (F worse in {int((diff<0).sum())}/{len(diff)})")
D.to_csv('/home/claude/rev1/r7_sex.csv',index=False)
