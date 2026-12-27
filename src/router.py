"""Calibrated experts and a gate operating on customer features alone."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

def probability(expert, calibrator, x):
    score=expert.decision_function(x).reshape(-1,1)
    return calibrator.predict_proba(score)[:,1]

def train_calibrator(expert,x,y):
    return LogisticRegression(max_iter=1000).fit(expert.decision_function(x).reshape(-1,1),y)

def gate_data(y,p_lr,p_svm):
    """Which expert had lower log loss? Weight by magnitude of advantage."""
    y=np.asarray(y)
    def loss(p):
        p=np.clip(p,1e-6,1-1e-6)
        return -(y*np.log(p)+(1-y)*np.log1p(-p))
    diff=loss(p_lr)-loss(p_svm)
    return (diff>0).astype(int),np.maximum(abs(diff),1e-6)

def predict_pair(bundle,x,diagnostics=False):
    """Hard mode only calls the selected expert unless diagnostics are requested."""
    g=bundle['gate'].predict_proba(x)[:,1]
    route=g>=0.5
    hard=np.empty(len(x),dtype=float)
    for key,mask in [('lr',~route),('svm',route)]:
        if mask.any():
            hard[mask]=probability(bundle[key],bundle[key+'_cal'],x.iloc[np.flatnonzero(mask)])
    out={'gate_svm':g,'route':np.where(route,'SVM','Logistic Regression'),'hard':hard}
    if diagnostics:
        lr=probability(bundle['lr'],bundle['lr_cal'],x)
        svm=probability(bundle['svm'],bundle['svm_cal'],x)
        out.update(lr=lr,svm=svm,soft=(1-g)*lr+g*svm)
    return out

def gate_explanation(bundle,x):
    pipe=bundle['gate']; pre=pipe[:-1]
    values=pre.transform(x)[0]
    features=pre.get_feature_names_out(x.columns)
    coef=pipe.named_steps['model'].coef_[0]
    impact=values*coef
    return pd.DataFrame({'feature':features,'gate_logit_contribution':impact}).sort_values('gate_logit_contribution',key=abs,ascending=False)

def route_predictions(p_lr,p_svm,g):
    return np.where(g>=.5,p_svm,p_lr),(1-g)*p_lr+g*p_svm
