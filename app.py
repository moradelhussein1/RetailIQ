"""Local dashboard and inference API: python -m uvicorn app:app"""
from pathlib import Path
import json
from functools import lru_cache
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from src.features import ROOT,FEATURES,SNAPSHOT,HORIZON
from src.router import predict_pair,gate_explanation
from src.intelligence import segment_assign, explain_risk, recommendation, simulate_campaign
app=FastAPI(title='RetailIQ Complete',version='5.0')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')

@lru_cache(maxsize=1)
def assets():
    path=ROOT/'models/retailiq_v4.joblib'
    if not path.exists(): raise HTTPException(503,'Train models first: python -m src.train')
    model=joblib.load(path)
    data=pd.read_csv(SNAPSHOT,dtype={'CustomerID':'string'}).set_index('CustomerID')
    preds=pd.read_csv(ROOT/'results/test_predictions.csv.gz',dtype={'CustomerID':'string'})
    return model,data,preds

@lru_cache(maxsize=1)
def intelligence_assets():
    results=ROOT/'results'
    bundle=joblib.load(ROOT/'models/customer_intelligence.joblib')
    meta=json.loads((results/'intelligence_config.json').read_text())
    candidates=pd.read_csv(results/'campaign_candidates.csv.gz',dtype={'CustomerID':'string'})
    return bundle,meta,candidates

def records(path):
    return json.loads(pd.read_csv(path).to_json(orient='records'))

@app.get('/api/intelligence')
def intelligence():
    bundle,meta,candidates=intelligence_assets()
    results=ROOT/'results'
    return dict(config=meta,profiles=records(results/'segment_profiles.csv'),
                comparison=records(results/'segmentation_comparison.csv'),
                importance=records(results/'permutation_importance.csv'))

@app.post('/api/campaign')
def campaign(payload:dict):
    _,_,candidates=intelligence_assets()
    try:
        return simulate_campaign(candidates, float(payload['budget']),float(payload['cost']),
            float(payload['success']),float(payload['profit']),payload.get('strategy','threshold'))
    except (KeyError,TypeError,ValueError,OverflowError) as e:
        raise HTTPException(400,str(e))

@app.get('/')
def index(): return FileResponse(ROOT/'static/index.html')

@app.get('/api/overview')
def overview():
    model,data,preds=assets()
    config=model['config']
    results=ROOT/'results'
    return dict(config=config,audit=json.loads((results/'data_audit.json').read_text()),
                validation=pd.read_csv(results/'validation_metrics.csv').to_dict('records'),
                test=pd.read_csv(results/'test_metrics.csv').to_dict('records'),
                profiles=pd.read_csv(results/'expert_profiles.csv').to_dict('records'),
                sample_count=len(preds),
                route_counts={m:{'SVM':int((preds[f'{m} Gate SVM']>=.5).sum()),'LR':int((preds[f'{m} Gate SVM']<.5).sum())} for m in model['bundles']})

@app.get('/api/sample')
def sample(index:int=0):
    model,data,preds=assets()
    if not 0<=index<len(preds): raise HTTPException(400,'Index outside holdout')
    row=preds.iloc[index]
    f=data.loc[row.CustomerID,FEATURES]
    return dict(customer_id=str(row.CustomerID),actual=int(row.Inactive),features={k:None if pd.isna(v) else float(v) for k,v in f.items()})

@app.post('/api/predict')
def predict(payload:dict):
    model,_,_=assets()
    mode=payload.get('design','Specialized')
    if mode not in model['bundles']: raise HTTPException(400,'Invalid expert design')
    fields=payload.get('features')
    if not isinstance(fields,dict) or set(fields)!=set(FEATURES): raise HTTPException(400,'Provide all 16 feature names')
    try: vals={k:float(v) if v is not None else np.nan for k,v in fields.items()}
    except (TypeError,ValueError): raise HTTPException(400,'Features must be numeric or null')
    if any(not np.isnan(v) and (not np.isfinite(v) or v<0) for v in vals.values()): raise HTTPException(400,'Values must be finite and non-negative')
    x=pd.DataFrame([vals],columns=FEATURES)
    bundle=model['bundles'][mode]
    pred=predict_pair(bundle,x,diagnostics=True)
    config=model['config']
    result={k:float(pred[k][0]) for k in ['lr','svm','hard','soft','gate_svm']}
    result['route']=str(pred['route'][0])
    for kind in ['hard','soft']:
        t=config['thresholds'][f'{mode} {kind.title()} MoE']
        result[kind+'_threshold']=t
        result[kind+'_prediction']=int(result[kind]>=t)
    result['explanation']=gate_explanation(bundle,x).head(5).to_dict('records')
    segment_bundle,_,_=intelligence_assets()
    risk_mode=payload.get('risk_mode','soft')
    if risk_mode not in ('hard','soft'): raise HTTPException(400,'Invalid risk mode')
    segments={}
    for algorithm in segment_bundle['models']:
        labels,confidence=segment_assign(segment_bundle,x,algorithm)
        profile=next(p for p in segment_bundle['profiles'] if p['Algorithm']==algorithm and p['Segment']==int(labels[0]))
        segments[algorithm]=dict(profile,confidence=float(confidence[0]) if np.isfinite(confidence[0]) else None)
    result['segments']=segments
    result['risk_mode']=risk_mode
    result['recommendation']=recommendation(segment_bundle, x.iloc[0],result[risk_mode],result[risk_mode+'_threshold'])
    result['risk_explanation']=explain_risk(bundle,segment_bundle['medians'],x,risk_mode)[:5]
    return result
