"""Prepare a customer snapshot using only past events; label using the future window."""
from pathlib import Path
import json, urllib.request
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/purchases.csv.gz'
SNAPSHOT=ROOT/'data/processed/customer_snapshot.csv.gz'
SOURCE='https://data.rees46.com/datasets/electronics-purchases/purchases.csv.gz'
CUTOFF=pd.Timestamp('2020-08-01',tz='UTC')
HORIZON=90
FEATURES=['Recency','Tenure','Orders','Items','ProductDiversity','CategoryDiversity','BrandDiversity','Monetary','AverageOrderValue','AverageItemValue','OrdersLast30','OrdersLast60','SpendLast30','SpendLast60','OrderInterval','IsRepeatCustomer']

def download():
    RAW.parent.mkdir(parents=True,exist_ok=True)
    if not RAW.exists():
        print('Downloading REES46 data...',flush=True)
        urllib.request.urlretrieve(SOURCE,RAW)
    return RAW

def build(raw):
    cols=['event_time','order_id','product_id','category_id','price','user_id','brand']
    d=pd.read_csv(raw,usecols=cols,dtype={c:'string' for c in ['user_id','order_id','product_id','category_id','brand']},low_memory=False)
    audit={'raw_rows':len(d),'raw_missing_user_id':int(d.user_id.isna().sum()),'exact_duplicate_rows':int(d.duplicated().sum())}
    d=d.drop_duplicates()
    d['event_time']=pd.to_datetime(d.event_time,format='%Y-%m-%d %H:%M:%S UTC',errors='coerce',utc=True)
    d=d.dropna(subset=['user_id','order_id','event_time'])
    d=d[d.event_time.between(pd.Timestamp('2020-04-01',tz='UTC'),pd.Timestamp('2020-12-01',tz='UTC'),inclusive='left')].copy()
    d['price']=pd.to_numeric(d.price,errors='coerce').where(lambda x:x>=0)
    audit.update(clean_rows=len(d),unique_customers=int(d.user_id.nunique()),first_date=str(d.event_time.min()),last_date=str(d.event_time.max()))
    past=d[d.event_time<CUTOFF].copy()
    # Customer transactions and amounts: a missing price is not a zero-price purchase.
    agg=past.groupby('user_id').agg(Orders=('order_id','nunique'),Items=('product_id','size'),ProductDiversity=('product_id','nunique'),CategoryDiversity=('category_id','nunique'),BrandDiversity=('brand','nunique'),First=('event_time','min'),Last=('event_time','max'),AverageItemValue=('price','mean'))
    agg['Monetary']=past.groupby('user_id').price.sum(min_count=1)
    agg['Recency']=(CUTOFF-agg.Last).dt.total_seconds()/86400
    agg['Tenure']=(CUTOFF-agg.First).dt.total_seconds()/86400
    agg['AverageOrderValue']=agg.Monetary/agg.Orders
    for days in [30,60]:
        recent=past[past.event_time>=CUTOFF-pd.Timedelta(days=days)]
        agg[f'OrdersLast{days}']=recent.groupby('user_id').order_id.nunique().reindex(agg.index,fill_value=0)
        amounts=recent.groupby('user_id').price.sum(min_count=1).reindex(agg.index)
        agg[f'SpendLast{days}']=amounts.where(agg[f'OrdersLast{days}']>0,0)
    agg['OrderInterval']=((agg.Last-agg.First).dt.total_seconds()/86400/(agg.Orders-1).replace(0,np.nan))
    agg['IsRepeatCustomer']=(agg.Orders>1).astype(int)
    for h in [30,60,90]:
        end=CUTOFF+pd.Timedelta(days=h)
        assert end<=d.event_time.max(), 'Incomplete future observation'
        active=d.loc[(d.event_time>=CUTOFF)&(d.event_time<end),'user_id'].unique()
        labels=(~agg.index.isin(active)).astype(int)
        audit[f'inactivity_{h}_days']={'customers':len(labels),'inactive':int(labels.sum()),'rate':float(labels.mean())}
        if h==HORIZON: agg['Inactive']=labels
    agg=agg[FEATURES+['Inactive']].reset_index().rename(columns={'user_id':'CustomerID'})
    audit.update(snapshot_date=str(CUTOFF),horizon_days=HORIZON,features=FEATURES,missing_features=agg[FEATURES].isna().sum().to_dict())
    assert agg.CustomerID.is_unique
    SNAPSHOT.parent.mkdir(parents=True,exist_ok=True)
    agg.to_csv(SNAPSHOT,index=False,compression='gzip')
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results/data_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)
    return agg

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--raw',type=Path);a=p.parse_args()
    build(a.raw or download())
