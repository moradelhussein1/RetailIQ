"""Train independent experts, calibrators, gate, and freeze validation thresholds."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,brier_score_loss,log_loss,roc_curve,confusion_matrix)
from src.features import ROOT,SNAPSHOT,FEATURES,HORIZON
from src.router import probability,train_calibrator,gate_data,route_predictions
SEED=42
N=50000

def pipeline(kind):
    model=LogisticRegression(max_iter=2000,class_weight='balanced',random_state=SEED) if kind=='lr' else SVC(C=1,gamma='scale',class_weight='balanced',cache_size=768,random_state=SEED)
    return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler()),('model',model)])

def gate_pipeline():
    return Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler()),('model',LogisticRegression(max_iter=2000,random_state=SEED))])

def split(d):
    selected,_=train_test_split(d.index,train_size=N,random_state=SEED,stratify=d.Inactive)
    dev,test=train_test_split(selected,test_size=10000,stratify=d.loc[selected,'Inactive'],random_state=SEED)
    pool,held=train_test_split(dev,test_size=10000,stratify=d.loc[dev,'Inactive'],random_state=SEED)
    cal,remaining=train_test_split(held,train_size=3000,stratify=d.loc[held,'Inactive'],random_state=SEED)
    gate,val=train_test_split(remaining,train_size=4000,stratify=d.loc[remaining,'Inactive'],random_state=SEED)
    parts=dict(expert_pool=pool,calibration=cal,router=gate,validation=val,test=test)
    assert len(set().union(*map(set,parts.values())))==N
    ra,rb=train_test_split(pool,test_size=15000,stratify=d.loc[pool,'Inactive'],random_state=SEED)
    # Fixed specialization: lower order history first, then shorter observed tenure.
    # No target is used. Shuffling first breaks exact feature ties reproducibly.
    ordered=d.loc[pool].sample(frac=1,random_state=SEED).sort_values(['Orders','Tenure'],kind='stable').index
    sa,sb=ordered[:15000],ordered[15000:]
    for a,b in [(ra,rb),(sa,sb)]:
        assert len(set(a)&set(b))==0 and set(a)|set(b)==set(pool)
    return parts,{'Random':(ra,rb),'Specialized':(sa,sb)}

def threshold(y,p):
    fpr,tpr,t=roc_curve(y,p)
    return float(t[np.argmax(tpr-fpr)]) if np.isfinite(t[np.argmax(tpr-fpr)]) else .5

def metrics(y,p,t):
    pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(Threshold=float(t),Accuracy=accuracy_score(y,pred),BalancedAccuracy=balanced_accuracy_score(y,pred),Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred,zero_division=0),F1=f1_score(y,pred,zero_division=0),ActiveF1=f1_score(y,pred,pos_label=0,zero_division=0),ROC_AUC=roc_auc_score(y,p),AveragePrecision=average_precision_score(y,p),Brier=brier_score_loss(y,p),LogLoss=log_loss(y,p),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))

def main():
    d=pd.read_csv(SNAPSHOT,dtype={'CustomerID':'string'})
    assert d.CustomerID.is_unique and len(d)>=N
    x=d[FEATURES]; y=d.Inactive
    parts,pairs=split(d)
    pool,cal,gate,val,test=[parts[k] for k in ['expert_pool','calibration','router','validation','test']]
    manifest=[]
    for name,idx in parts.items():
        manifest.append(d.loc[idx,['CustomerID','Inactive']].assign(Split=name))
    pd.concat(manifest).to_csv(ROOT/'results/split_manifest.csv.gz',index=False,compression='gzip')
    profile=[]
    for mode,(a,b) in pairs.items():
        for kind,idx in [('LR',a),('SVM',b)]:
            profile.append(dict(Design=mode,Expert=kind,Customers=len(idx),InactiveRate=y.loc[idx].mean(),MeanOrders=x.loc[idx,'Orders'].mean(),MeanTenure=x.loc[idx,'Tenure'].mean(),MeanRecency=x.loc[idx,'Recency'].mean()))
            d.loc[idx,['CustomerID','Inactive']].assign(Expert=kind).to_csv(ROOT/f'results/{mode.lower()}_{kind.lower()}_training.csv.gz',index=False,compression='gzip')
    pd.DataFrame(profile).to_csv(ROOT/'results/expert_profiles.csv',index=False)
    print('SPLITS',[(k,len(idx),round(y.loc[idx].mean(),4)) for k,idx in parts.items()],flush=True)
    print(pd.DataFrame(profile).to_string(index=False),flush=True)
    dev_idx=np.concatenate([gate,val])
    z={}
    times=[]
    def fit(kind,idx,name):
        begin=time.monotonic()
        e=pipeline(kind).fit(x.loc[idx],y.loc[idx])
        c=train_calibrator(e,x.loc[cal],y.loc[cal])
        p=probability(e,c,x.loc[dev_idx])
        times.append(dict(Model=name,TrainAndDevSeconds=round(time.monotonic()-begin,3),TrainingCustomers=len(idx)))
        print('FIT',name,times[-1],flush=True)
        return e,c,p
    for kind,name in [('lr','Standalone LR'),('svm','Standalone SVM')]:
        e,c,p=fit(kind,pool,name); z[name]={'expert':e,'cal':c,'dev':p[len(gate):]}
    bundles={}
    for mode,(a,b) in pairs.items():
        lr,lc,lp=fit('lr',a,mode+' LR')
        svm,sc,sp=fit('svm',b,mode+' SVM')
        target,weights=gate_data(y.loc[gate],lp[:len(gate)],sp[:len(gate)])
        gp=gate_pipeline().fit(x.loc[gate],target,model__sample_weight=weights)
        g=gp.predict_proba(x.loc[val])[:,1]
        hard,soft=route_predictions(lp[len(gate):],sp[len(gate):],g)
        bundle=dict(lr=lr,lr_cal=lc,svm=svm,svm_cal=sc,gate=gp)
        bundles[mode]=bundle
        for k,p in [('LR',lp[len(gate):]),('SVM',sp[len(gate):]),('Hard MoE',hard),('Soft MoE',soft)]:
            z[f'{mode} {k}']={'dev':p,'mode':mode,'kind':k}
        print('GATE',mode,'SVM winner fraction',target.mean(),'SVM routed fraction', (g>=.5).mean(),flush=True)
    rows=[]
    for name,entry in z.items():
        p=entry['dev']; t=threshold(y.loc[val],p);entry['threshold']=t
        rows.append(dict(Model=name,**metrics(y.loc[val],p,t)))
    validation=pd.DataFrame(rows).sort_values('BalancedAccuracy',ascending=False)
    validation.to_csv(ROOT/'results/validation_metrics.csv',index=False)
    print('VALIDATION\n',validation[['Model','BalancedAccuracy','ROC_AUC','ActiveF1','F1']].to_string(index=False),flush=True)
    # Select before any test scores are computed; keep all comparisons transparent.
    best_router=validation[validation.Model.str.contains('MoE')].iloc[0].Model
    best_overall=validation.iloc[0].Model
    config={'best_router_validation':best_router,'best_overall_validation':best_overall,'selection_metric':'BalancedAccuracy','thresholds':{n:v['threshold'] for n,v in z.items()},'horizon_days':HORIZON,'sample_size':N,'seed':SEED,'features':FEATURES}
    (ROOT/'results/config.json').write_text(json.dumps(config,indent=2))
    print('FROZEN',best_router,best_overall,flush=True)
    test_probs={}; gate_outputs={}
    for name,entry in z.items():
        if 'expert' in entry:
            test_probs[name]=probability(entry['expert'],entry['cal'],x.loc[test])
    for mode,bundle in bundles.items():
        lp=probability(bundle['lr'],bundle['lr_cal'],x.loc[test])
        sp=probability(bundle['svm'],bundle['svm_cal'],x.loc[test])
        g=bundle['gate'].predict_proba(x.loc[test])[:,1]
        h,s=route_predictions(lp,sp,g)
        for k,p in [('LR',lp),('SVM',sp),('Hard MoE',h),('Soft MoE',s)]: test_probs[f'{mode} {k}']=p
        gate_outputs[mode]=g
    test_metrics=pd.DataFrame([dict(Model=name,**metrics(y.loc[test],p,z[name]['threshold'])) for name,p in test_probs.items()])
    test_metrics.to_csv(ROOT/'results/test_metrics.csv',index=False)
    predictions=d.loc[test,['CustomerID','Inactive']].reset_index(drop=True)
    for name,p in test_probs.items(): predictions[name]=p
    for mode,g in gate_outputs.items(): predictions[f'{mode} Gate SVM']=g
    predictions.to_csv(ROOT/'results/test_predictions.csv.gz',index=False,compression='gzip')
    pd.DataFrame(times).to_csv(ROOT/'results/training_times.csv',index=False)
    joblib.dump({'bundles':bundles,'baselines':{n:{k:v[k] for k in ('expert','cal')} for n,v in z.items() if 'expert' in v},'config':config},ROOT/'models/retailiq_v4.joblib',compress=3)
    print('TEST\n',test_metrics[['Model','BalancedAccuracy','ROC_AUC','ActiveF1','F1']].to_string(index=False),flush=True)
    print('COMPLETE',flush=True)

if __name__=='__main__': main()
