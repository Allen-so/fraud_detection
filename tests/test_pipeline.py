"""Deterministic contract tests — synthetic test fixtures, NOT benchmark claims."""
import copy,unittest,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from src.pipeline import (FEATURES,DEFAULT,Studio,read_dataset,audit_dataset,temporal_split,transform_raw,fit_features,choose_threshold,metric_block,validate_config,curves)
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42)
        cls.df=pd.DataFrame(rng.normal(size=(300,30)),columns=FEATURES)
        cls.df["Time"]=np.repeat(np.arange(100),3)
        cls.df["Amount"]=abs(cls.df.Amount)*100
        cls.df["Class"]=np.arange(300)%7==0
        cls.df["Class"]=cls.df.Class.astype(int)
    def test_real_benchmark_contract(self):
        p=Path("data/creditcard.parquet")
        if not p.exists():self.skipTest("Download benchmark")
        d=read_dataset(p)
        self.assertEqual((len(d),int(d.Class.sum()),len(d.columns)),(284807,492,31))
    def test_cleaning_is_deterministic(self):
        d=pd.concat([self.df,self.df.iloc[:3]])
        cleaned,r=audit_dataset(d)
        self.assertEqual(r["duplicates_removed"],3);self.assertEqual(len(cleaned),300)
    def test_temporal_groups_are_disjoint(self):
        clean,_=audit_dataset(self.df)
        p,s=temporal_split(clean)
        self.assertLess(p["train"].Time.max(),p["validation"].Time.min())
        self.assertLess(p["validation"].Time.max(),p["test"].Time.min())
    def test_scaler_fitted_only_on_training(self):
        p,_=temporal_split(audit_dataset(self.df)[0])
        s,n,x=fit_features(p)
        np.testing.assert_allclose(s.mean_,transform_raw(p["train"]).mean().values)
        self.assertNotIn("test",x)
    def test_labels_never_features(self):
        self.assertNotIn("Class",transform_raw(self.df).columns)
    def test_invalid_input_missing_column(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"bad.csv";self.df.drop(columns="V2").to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,"Missing required"):read_dataset(p)
    def test_invalid_nan_rejected_without_zero_fill(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"bad.csv";d=self.df.copy();d.loc[1,"V1"]=np.nan;d.to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,"Missing, non-numeric"):read_dataset(p)
    def test_unlabelled_inference_contract(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"batch.csv";self.df[FEATURES].to_csv(p,index=False)
            self.assertEqual(list(read_dataset(p,False)),FEATURES)
    def test_threshold_on_validation(self):
        y=np.array([0,0,1,1]);s=np.array([.1,.2,.4,.9])
        self.assertEqual(choose_threshold(y,s),.4)
        self.assertEqual(metric_block(y,s,.4)["true_positive"],2)
    def test_bad_split_refused(self):
        with self.assertRaises(ValueError):temporal_split(self.df,.9,.2)
    def test_edit_invalidates_dependent_only(self):
        ws=Studio();ws.status={k:"done" for k in ws.status};cfg=copy.deepcopy(DEFAULT);cfg["models"]["rf"]["n_estimators"]=10
        ws.configure(cfg);self.assertEqual(ws.status["features"],"done");self.assertEqual(ws.status["training"],"stale");self.assertEqual(ws.status["evaluation"],"stale")
    def test_precision_recall_head_is_preserved(self):
        y=np.r_[np.zeros(10000),[1,1,1]]
        score=np.r_[np.linspace(0,.5,10000),[.8,.9,1.0]]
        a=curves(y,score)["pr"]
        self.assertTrue(any(p==1 and r>0.6 for r,p in a))
    def test_new_configuration_rotates_experiment_id(self):
        ws=Studio();ws.file="fixture";old=ws.run_id
        cfg=copy.deepcopy(DEFAULT);cfg["review_threshold"]=0.2
        ws.configure(cfg);self.assertNotEqual(ws.run_id,old)
    def test_config_bad_model(self):
        d=copy.deepcopy(DEFAULT);d["selected_model"]="fake"
        with self.assertRaises(ValueError):validate_config(d)
if __name__=="__main__":unittest.main()
