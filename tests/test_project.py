import unittest
import numpy as np
import pandas as pd
from src.features import ROOT,FEATURES,SNAPSHOT
from src.router import route_predictions,gate_data
import app

class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.overview=app.overview()
        cls.manifest=pd.read_csv(ROOT/'results/split_manifest.csv.gz',dtype={'CustomerID':'string'})
    def test_split_manifest(self):
        self.assertEqual(len(self.manifest),50000)
        self.assertTrue(self.manifest.CustomerID.is_unique)
        self.assertEqual(self.manifest.Split.value_counts().to_dict(),{'expert_pool':30000,'test':10000,'router':4000,'calibration':3000,'validation':3000})
    def test_independent_experts(self):
        pool=set(self.manifest.loc[self.manifest.Split=='expert_pool','CustomerID'])
        for mode in ['random','specialized']:
            a=set(pd.read_csv(ROOT/f'results/{mode}_lr_training.csv.gz',dtype={'CustomerID':'string'}).CustomerID)
            b=set(pd.read_csv(ROOT/f'results/{mode}_svm_training.csv.gz',dtype={'CustomerID':'string'}).CustomerID)
            self.assertEqual(len(a),15000);self.assertEqual(len(b),15000)
            self.assertFalse(a&b);self.assertEqual(a|b,pool)
    def test_gate_math(self):
        a=np.array([.2,.8]);b=np.array([.7,.4]);g=np.array([.1,.9])
        h,s=route_predictions(a,b,g)
        np.testing.assert_allclose(h,[.2,.4]);np.testing.assert_allclose(s,[.25,.44])
        t,w=gate_data([0,1],a,b)
        np.testing.assert_array_equal(t,[0,0]);self.assertTrue((w>0).all())
    def test_prediction_matches_saved_test(self):
        _,_,preds=app.assets()
        for i in [0,23,177]:
            sample=app.sample(i)
            self.assertEqual(set(sample['features']),set(FEATURES))
            for design in ['Random','Specialized']:
                r=app.predict({'design':design,'features':sample['features']})
                self.assertAlmostEqual(r['hard'],preds.iloc[i][design+' Hard MoE'],places=8)
                self.assertAlmostEqual(r['soft'],preds.iloc[i][design+' Soft MoE'],places=8)
                self.assertAlmostEqual(r['hard'],r['svm'] if r['gate_svm']>=.5 else r['lr'],places=8)
                self.assertTrue(0<=r['soft']<=1)
    def test_snapshot_unique(self):
        d=pd.read_csv(SNAPSHOT,dtype={'CustomerID':'string'})
        self.assertTrue(d.CustomerID.is_unique)
        self.assertEqual(len(d),83934)
        self.assertEqual(set(d.Inactive),{0,1})

if __name__=='__main__': unittest.main()
