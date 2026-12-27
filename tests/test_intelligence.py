import unittest
import json
import numpy as np
import pandas as pd
from src.features import ROOT,FEATURES
from src.intelligence import simulate_campaign,segment_assign
import app

class IntelligenceTests(unittest.TestCase):
    def test_segments_and_explanation(self):
        x=app.sample(0)['features']
        r=app.predict({'design':'Random','features':x,'risk_mode':'hard'})
        self.assertEqual(set(r['segments']),{'GMM','K-means'})
        self.assertIsNone(r['segments']['K-means']['confidence'])
        self.assertGreaterEqual(r['segments']['GMM']['confidence'],0)
        self.assertLessEqual(r['segments']['GMM']['confidence'],1)
        self.assertEqual(len(r['risk_explanation']),5)
        self.assertTrue(all(abs(f['risk_difference_pp'])<=100 for f in r['risk_explanation']))
        self.assertEqual(r['risk_mode'],'hard')
        json.dumps(r,allow_nan=False)
    def test_metadata(self):
        d=app.intelligence()
        self.assertEqual(d['config']['selected_algorithm'],'K-means')
        self.assertEqual(len(d['comparison']),10)
        self.assertEqual(len(d['importance']),len(FEATURES))
        json.dumps(d,allow_nan=False)
    def test_campaign_math(self):
        d=pd.DataFrame({'CustomerID':['1','2','3'],'Risk':[.9,.7,.4],'Eligible':[True,True,False],'Segment':[0,1,0],'Action':['A','B','C']})
        r=simulate_campaign(d,30,10,.5,100)
        self.assertEqual(r['targeted'],2)
        self.assertAlmostEqual(r['expected_saved'],.8)
        self.assertAlmostEqual(r['net_benefit'],60)
        self.assertEqual(r['by_action'],{'A':1,'B':1})
        self.assertEqual(simulate_campaign(d,5,10,1,100)['targeted'],0)
        with self.assertRaises(ValueError):simulate_campaign(d,30,0,.5,100)
    def test_campaign_holdout_only(self):
        _,_,c=app.intelligence_assets()
        m=pd.read_csv(ROOT/'results/split_manifest.csv.gz',dtype={'CustomerID':'string'})
        self.assertEqual(set(c.CustomerID),set(m.loc[m.Split=='test','CustomerID']))
        self.assertNotIn('Inactive',c.columns)
        r=app.campaign(dict(budget=30000,cost=25,success=.3,profit=250,strategy='threshold'))
        self.assertLessEqual(r['cost'],30000)
        self.assertEqual(sum(r['by_segment'].values()),r['targeted'])
        json.dumps(r,allow_nan=False)
if __name__=='__main__':unittest.main()
