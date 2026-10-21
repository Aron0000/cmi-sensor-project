# -*- coding: utf-8 -*-
"""End-to-end: predict orientation (LightGBM, subject-grouped OOF) then decode
with the orientation-bucket + exact-quota decoder. Compares against Quota-OT
on identical posteriors / folds / metric."""
import json, numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score
exec(open('E:/cmi-detect/verify_champion_constraint.py').read().split('def main()')[0])

classes = json.load(open(S2C/'tf42_classes.json'))
y = np.load(S2C/'tf42_y.npy'); groups = np.load(S2C/'tf42_groups.npy',allow_pickle=True).astype(str)
ids = list(np.load(S2C/'chan_clean.npz',allow_pickle=True)['ids'])
df = pd.read_parquet(ROOT/'outputs/stage1/train_cache.parquet')
df = df[~df['subject'].astype(str).isin(BAD)]
seq = df.groupby('sequence_id',observed=True).agg(
    subject=('subject','first'),gesture=('gesture','first'),
    orientation=('orientation','first')).reset_index()
seq = seq.set_index('sequence_id').loc[ids].reset_index()
ori_true = seq['orientation'].to_numpy()

imu=['acc_x','acc_y','acc_z','rot_w','rot_x','rot_y','rot_z']
g = df.groupby('sequence_id',observed=True)
X = g[imu].agg(['mean','std','min','max']); X.columns=['_'.join(c) for c in X.columns]
for c in imu: X[c+'_first']=g[c].first(); X[c+'_last']=g[c].last()
X = X.loc[ids]
yo = seq['orientation'].astype('category')
skf = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
oof = np.empty(len(X),dtype=object)
for tr,va in skf.split(X, yo.cat.codes, groups=groups):
    m = lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=31,verbose=-1,random_state=42)
    m.fit(X.iloc[tr].astype(np.float32), yo.cat.codes.iloc[tr])
    oof[va] = np.array(yo.cat.categories)[m.predict(X.iloc[va].astype(np.float32))]
ori_pred = oof.astype(str)
print('orientation OOF accuracy = %.4f' % accuracy_score(ori_true, ori_pred))

W={'cnn_hier':0.55,'m43':0.20,'gbt_s':0.15,'m44':0.10,'tf42':0.10,'m42':0.05}; tot=sum(W.values())
P = sum((W[k]/tot)*np.load(S2C/f) for k,f in [('cnn_hier','cnn_hier_oof_full.npy'),('m42','m42_oof_full.npy'),('m43','m43_oof_full.npy'),('m44','m44_oof_full.npy'),('tf42','tf42_oof_full.npy')])
P += (W['gbt_s']/tot)*np.load(S2E/'gbt_slevel_oof.npy'); L=-np.log(np.clip(P,1e-7,1.0))
strat=np.array([1 if classes[i] in TARGET else 0 for i in y])
folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(np.arange(len(y)),strat,groups=groups))
K=len(classes)
cell = seq.assign(subject=groups).groupby(['subject','gesture','orientation'],observed=True).size()

def bucket_exact(L,groups,folds,ori):
    pred=L.argmax(1).copy()
    for _,va in folds:
        trsub=set(groups[np.setdiff1d(np.arange(len(y)),va)])
        c2={}
        for (s,gg,o),v in cell.items():
            if s in trsub: c2[(gg,o)]=c2.get((gg,o),0)+v/max(1,len(trsub))
        for s in np.unique(groups[va]):
            idx=np.intersect1d(np.where(groups==s)[0],va)
            for o in np.unique(ori[idx]):
                b=idx[ori[idx]==o]
                q=np.array([int(round(c2.get((classes[i],o),0))) for i in range(K)])
                if q.sum()==0: pred[b]=L[np.ix_(b,np.arange(K))].argmin(1); continue
                q=scale_quota(q,len(b))
                if q.sum()!=len(b): q[np.argmax(q)]+=len(b)-int(q.sum())
                cols=np.repeat(np.arange(K),q)
                if len(cols)<len(b): pred[b]=L[np.ix_(b,np.arange(K))].argmin(1); continue
                r,c=linear_sum_assignment(L[np.ix_(b,np.arange(K))][:,cols]); lab=np.empty(len(b),dtype=np.int64); lab[r]=cols[c]; pred[b]=lab
    return pred

qvec=np.array([8 if c in TARGET+['Text on phone'] else (6 if c in ['Pull air toward your face','Wave hello','Write name in air'] else 2) for c in classes])
rows=[('argmax',P.argmax(1)),
      ('Quota-OT (paper)',decode_gesture_quota(L,groups,folds,qvec)),
      ('Ori-bucket + exact quota, TRUE orientation',bucket_exact(L,groups,folds,ori_true)),
      ('Ori-bucket + exact quota, PREDICTED orientation',bucket_exact(L,groups,folds,ori_pred))]
print('\n%-48s %9s %9s %9s'%('decoder','H-F1','binary','macro9'))
for k,p in rows:
    h,b,m = hf1(y,p); print('%-48s %9.6f %9.4f %9.4f'%(k,h,b,m))

def bucket_cap(L,groups,folds,ori,cap=2):
    K=L.shape[1]; pred=L.argmax(1).copy(); cols=np.repeat(np.arange(K),cap)
    for _,va in folds:
        for s in np.unique(groups[va]):
            idx=np.intersect1d(np.where(groups==s)[0],va)
            for o in np.unique(ori[idx]):
                b=idx[ori[idx]==o]
                if len(b)<2 or len(b)>len(cols): pred[b]=L[np.ix_(b,np.arange(K))].argmin(1); continue
                r,c=linear_sum_assignment(L[np.ix_(b,np.arange(K))][:,cols])
                lab=np.empty(len(b),dtype=np.int64); lab[r]=cols[c]; pred[b]=lab
    return pred
print()
for cap in (2,3):
    for tag,o in [('TRUE',ori_true),('PREDICTED',ori_pred)]:
        h,b,m = hf1(y, bucket_cap(L,groups,folds,o,cap))
        print('ori-bucket cap=%d  %-9s orientation -> H-F1=%.6f'%(cap,tag,h))
