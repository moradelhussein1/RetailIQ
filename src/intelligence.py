"""Unsupervised segmentation, descriptive explanations and retention scenarios.

All fitting uses the expert-training pool. Validation selects segment count;
held-out customer outcomes are never used in segmentation or campaign planning.
"""
import json, time
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, roc_auc_score
from src.features import ROOT, SNAPSHOT, FEATURES
from src.router import probability, predict_pair
RFM=['Recency','Orders','Monetary']
SEED=42
ARTIFACT=ROOT/'models/customer_intelligence.joblib'
def segment_input(x):
    return np.log1p(x[RFM].clip(lower=0))
def segment_assign(bundle,x,algorithm=None):
    algorithm=algorithm or bundle['selected']
    model=bundle['models'][algorithm]
    z=bundle['pre'].transform(segment_input(x))
    labels=model.predict(z)
    confidence=model.predict_proba(z).max(axis=1) if algorithm=='GMM' else np.full(len(x),np.nan)
    return labels,confidence
def risk(bundle,x,mode='soft'):
    if mode=='hard':return predict_pair(bundle,x,diagnostics=False)['hard']
    g=bundle['gate'].predict_proba(x)[:,1]
    lr=probability(bundle['lr'],bundle['lr_cal'],x)
    svm=probability(bundle['svm'],bundle['svm_cal'],x)
    return (1-g)*lr+g*svm

def explain_risk(router_bundle, medians, x,mode='soft'):
    """One-at-a-time training-median substitutions; may be off-manifold."""
    original=float(risk(router_bundle,x,mode)[0])
    rows=pd.concat([x]*len(FEATURES),ignore_index=True)
    for i,f in enumerate(FEATURES): rows.loc[i,f]=medians[f]
    pp=risk(router_bundle,rows,mode)
    items=[{'feature':f,'reference':float(medians[f]) if pd.notna(medians[f]) else None,
            'customer_value':float(x.iloc[0][f]) if pd.notna(x.iloc[0][f]) else None,
            'risk_difference_pp':float((original-p)*100)} for f,p in zip(FEATURES,pp)]
    return sorted(items,key=lambda o:abs(o['risk_difference_pp']),reverse=True)

def profile_name(row,pool):
    recency='Recent' if row.Recency<=pool.Recency.median() else 'Older'
    frequency='frequent' if row.Orders>=3 else ('repeat' if row.Orders>=1.5 else 'mostly single-order')
    value='high-value' if row.Monetary>=pool.Monetary.quantile(.75) else ('mid-value' if row.Monetary>=pool.Monetary.median() else 'lower-value')
    return f'{recency} / {frequency} / {value}'

def recommendation(profile, x, p, threshold):
    """Illustrative rules on observed history; not a learned uplift model."""
    r=float(x['Recency']) if pd.notna(x['Recency']) else None
    n=float(x['Orders']) if pd.notna(x['Orders']) else None
    if p < threshold:
        return {'priority':'Monitor','action':'Regular engagement','reason':'Predicted risk is below the selected validation threshold.'}
    if n is not None and n<=1:
        return {'priority':'Target','action':'Second-purchase onboarding','reason':'At-risk profile with only one observed order.'}
    if r is not None and r>=profile['recency_p75']:
        return {'priority':'Target','action':'Win-back outreach','reason':'At-risk profile with a long observed time since purchase.'}
    if pd.notna(x['Monetary']) and float(x['Monetary'])>=profile['monetary_p75']:
        return {'priority':'Target','action':'Personalized loyalty offer','reason':'At-risk profile with high historical observed spend.'}
    return {'priority':'Target','action':'Relevant product reminder','reason':'At-risk repeat customer; offer relevance should be tested.'}

def simulate_campaign(candidates,budget,cost,success,profit,mode='threshold'):
    vals=[budget,cost,success,profit]
    if not all(np.isfinite(vals)) or not 0<=budget<=1e12 or not 0<cost<=1e12 or not 0<=success<=1 or not 0<=profit<=1e12:
        raise ValueError('Use budget/profit in [0,1e12], contact cost in (0,1e12], success in [0,1].')
    if mode not in ['threshold','top_risk']: raise ValueError('Unknown strategy')
    eligible=candidates[candidates.Eligible] if mode=='threshold' else candidates
    ranked=eligible.sort_values(['Risk','CustomerID'],ascending=[False,True])
    capacity=len(ranked) if budget/cost>=len(ranked) else int(np.floor(budget/cost+1e-10))
    selected=ranked.head(capacity)
    spend=len(selected)*cost
    expected_inactive=float(selected.Risk.sum())
    saved=expected_inactive*success
    gross=saved*profit
    net=gross-spend
    by_segment={str(k):int(v) for k,v in selected.Segment.value_counts().items()}
    return {'eligible':len(eligible),'targeted':len(selected),'cost':spend,'expected_inactive':expected_inactive,
            'expected_saved':saved,'gross_benefit':gross,'net_benefit':net,'roi_percent':100*net/spend if spend else None,
            'break_even_success':spend/(expected_inactive*profit) if expected_inactive*profit else None,
            'by_segment':by_segment,'by_action':{str(k):int(v) for k,v in selected.Action.value_counts().items()},'strategy':mode,
            'assumptions':'Scenario only: risk estimates and user-supplied intervention effect/contribution; not observed causal or financial results.'}

def main():
    d=pd.read_csv(SNAPSHOT,dtype={'CustomerID':'string'}).set_index('CustomerID')
    m=pd.read_csv(ROOT/'results/split_manifest.csv.gz',dtype={'CustomerID':'string'})
    pool=d.loc[m.loc[m.Split=='expert_pool','CustomerID']]
    val=d.loc[m.loc[m.Split=='validation','CustomerID']]
    test=d.loc[m.loc[m.Split=='test','CustomerID']]
    pre=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    z=pre.fit_transform(segment_input(pool)); vz=pre.transform(segment_input(val))
    fits={}; scores=[]
    for algo in ['K-means','GMM']:
        for k in range(2,7):
            est=KMeans(n_clusters=k,n_init=15,random_state=SEED) if algo=='K-means' else GaussianMixture(n_components=k,covariance_type='diag',n_init=3,random_state=SEED,reg_covar=1e-5)
            start=time.monotonic();est.fit(z); labels=est.predict(vz)
            fractions=pd.Series(labels).value_counts(normalize=True)
            valid=len(fractions)==k and fractions.min()>=.02
            score=float(silhouette_score(vz,labels)) if len(fractions)>1 else -1.
            row={'Algorithm':algo,'K':k,'ValidationSilhouette':score,'ValidationMinShare':float(fractions.min()),'Eligible':bool(valid),
                 'ValidationDaviesBouldin':float(davies_bouldin_score(vz,labels)) if len(fractions)>1 else None,
                 'ValidationCalinskiHarabasz':float(calinski_harabasz_score(vz,labels)) if len(fractions)>1 else None,
                 'TrainingBIC':float(est.bic(z)) if algo=='GMM' else None,
                 'TrainSeconds':time.monotonic()-start}
            scores.append(row);fits[(algo,k)]=est
            print(algo,k,round(score,4),valid,flush=True)
    comparison=pd.DataFrame(scores)
    chosen={};selected_rows=[]
    for algo in ['K-means','GMM']:
        e=comparison[(comparison.Algorithm==algo)&comparison.Eligible]
        if e.empty:raise RuntimeError('No eligible clustering result: '+algo)
        row=e.sort_values(['ValidationSilhouette','K'],ascending=[False,True]).iloc[0]
        chosen[algo]=fits[(algo,int(row.K))]; selected_rows.append(json.loads(pd.DataFrame([row]).to_json(orient="records"))[0])
    selected=max(selected_rows,key=lambda r:r['ValidationSilhouette'])['Algorithm']
    bundle={'pre':pre,'models':chosen,'selected':selected,
            'medians':pool[FEATURES].median().to_dict(),
            'recency_p75':float(pool.Recency.quantile(.75)),
            'monetary_p75':float(pool.Monetary.quantile(.75))}
    profiles=[]; assignments={}
    for algo in chosen:
        train_labels,_=segment_assign(bundle,pool,algo)
        test_labels,confidence=segment_assign(bundle,test,algo)
        tp=pool[RFM].assign(Segment=train_labels).groupby('Segment').agg(Customers=('Orders','size'),Recency=('Recency','median'),Orders=('Orders','mean'),Monetary=('Monetary','median'))
        for k,row in tp.iterrows():
            mask=test_labels==k
            name=profile_name(row,pool)
            profiles.append({'Algorithm':algo,'Segment':int(k),'Name':name,'TrainingCustomers':int(row.Customers),'MedianRecency':float(row.Recency),'MeanOrders':float(row.Orders),'MedianMonetary':float(row.Monetary),'TestCustomers':int(mask.sum()),
              'TestHistoricalInactiveRate':float(test.Inactive.iloc[np.flatnonzero(mask)].mean()) if mask.any() else None,
              'TestMeanConfidence':float(np.nanmean(confidence[mask])) if algo=='GMM' and mask.any() else None})
        assignments[algo]=test_labels
    bundle['profiles']=profiles
    joblib.dump(bundle,ARTIFACT,compress=3)
    comparison.to_csv(ROOT/'results/segmentation_comparison.csv',index=False)
    pd.DataFrame(profiles).to_csv(ROOT/'results/segment_profiles.csv',index=False)
    saved=joblib.load(ROOT/'models/retailiq_v4.joblib')
    config=saved['config']; selection=config['best_router_validation']
    design,mode,_=selection.split()
    mode=mode.lower();rb=saved['bundles'][design]
    # Descriptive permutation importance on a deterministic validation subset.
    sample=val.sample(n=min(1200,len(val)),random_state=SEED)
    x=sample[FEATURES].reset_index(drop=True); yy=sample.Inactive.to_numpy(); original=risk(rb,x,mode)
    baseline=roc_auc_score(yy,original)
    rng=np.random.default_rng(SEED); perturb=[]
    for f in FEATURES:
        a=x.copy();a[f]=rng.permutation(a[f].to_numpy());perturb.append(a)
    preds=risk(rb,pd.concat(perturb,ignore_index=True),mode).reshape(len(FEATURES),len(x))
    importance=pd.DataFrame([{'Feature':f,'AUCDecrease':float(baseline-roc_auc_score(yy,p))} for f,p in zip(FEATURES,preds)]).sort_values('AUCDecrease',ascending=False)
    importance.to_csv(ROOT/'results/permutation_importance.csv',index=False)
    # Campaign uses the already-frozen test prediction scores, never true Inactive labels.
    preds=pd.read_csv(ROOT/'results/test_predictions.csv.gz',dtype={'CustomerID':'string'}).set_index('CustomerID')
    p=preds.loc[test.index,selection].to_numpy()
    threshold=config['thresholds'][selection]
    selected_labels=assignments[selected]
    campaign=pd.DataFrame({'CustomerID':test.index,'Risk':p,'Eligible':p>=threshold,'Segment':selected_labels})
    recs=[recommendation(bundle,row,float(prob),threshold) for (_,row),prob in zip(test.iterrows(),p)]
    campaign['Action']=[r['action'] for r in recs]
    campaign.to_csv(ROOT/'results/campaign_candidates.csv.gz',index=False,compression='gzip')
    meta={'selected_algorithm':selected,'selected_configurations':selected_rows,'permutation_baseline_auc':baseline,
          'permutation_rows':len(sample),'campaign_model':selection,'campaign_threshold':threshold,'campaign_customers':len(campaign)}
    (ROOT/'results/intelligence_config.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
    print('COMPLETE',selected,selection,'campaign',len(campaign),flush=True)
if __name__=='__main__':main()
