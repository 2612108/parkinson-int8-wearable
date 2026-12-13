import pandas as pd, numpy as np, re, json
from sklearn.metrics import roc_auc_score as A
from scipy.stats import wilcoxon
U='/mnt/user-data/uploads/PARKINSON/reports/'
rows=[]
for r,arch in [('p56n0','cnn1d_b'),('p56n1','cnn1d_b'),('p56d0','ds_cnn_b'),('p56d1','ds_cnn_b')]:
    d=pd.read_csv(U+f'{r}/patient_preds_PD_vs_HC_raw.csv')
    f=d['meta|fold'].values; y=d.y.values
    for k in range(5):
        m=f==k; base=A(y[m],d.loc[m,'clean|fp32'])
        for c in d.columns:
            if not c.startswith('clean|'): continue
            v=c[6:]; fam=re.sub(r'_\d+$','',v)
            rows.append(dict(run=r,arch=arch,fold=k,variant=v,fam=fam,fp32=base,loss=A(y[m],d.loc[m,c])-base))
D=pd.DataFrame(rows); D.to_csv('/home/claude/rev1/r7_arch.csv',index=False)
for a in ['cnn1d_b','ds_cnn_b']:
    X=D[D.arch==a]; print('==',a,'FP32 within-fold AUROC mean %.3f range %.3f-%.3f'%(X[X.fam=='fp32'].fp32.mean(),X[X.fam=='fp32'].fp32.min(),X[X.fam=='fp32'].fp32.max()))
    for fam in ['ptq','ptqd300','ptqd2k','ptqc300','ptqc2k','ptqcb300','ptqcb2k','ptq_a16','qat']:
        x=X[X.fam==fam]; print(f"{fam:9s} n={len(x):3d} mean {x.loss.mean():+.3f} >0.05 {np.mean(x.loss<-0.05)*100:5.1f}% worst {x.loss.min():+.3f}")
    for sz in ['300','2k']:
        pm=X.groupby(['run','fold','fam']).loss.mean().unstack()
        for c in ['ptqc','ptqcb']:
            dd=pm[c+sz]-pm['ptqd'+sz]; print(f"  {c}{sz} vs minmax: better in {(dd>0).sum()}/{len(dd)} models, wilcoxon p={wilcoxon(dd).pvalue:.4f}")
