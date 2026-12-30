"""Regression coverage for user-approved interactive research workflows."""
import copy, tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.pipeline import (Studio,DEFAULT,FEATURES,audit_dataset,temporal_split,
    fit_imputation,apply_imputation,fit_features,transform_raw,read_dataset,validate_config)
class InteractiveWorkflowTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(3)
        self.df=pd.DataFrame(rng.normal(size=(300,30)),columns=FEATURES)
        self.df["Time"]=np.arange(300)
        self.df["Amount"]=abs(self.df.Amount)*100
        self.df["Class"]=(np.arange(300)%7==0).astype(int)
        self.cfg=copy.deepcopy(DEFAULT)
    def test_allow_missing_only_in_feature_fields(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"test.csv";d=self.df.copy();d.loc[1,"V1"]=np.nan;d.to_csv(f,index=False)
            self.assertEqual(read_dataset(f,allow_missing=True).V1.isna().sum(),1)
            d.loc[2,"Class"]=np.nan;d.to_csv(f,index=False)
            with self.assertRaisesRegex(ValueError,"Class"):read_dataset(f,allow_missing=True)
            d=self.df.copy();d["V1"]=d.V1.astype(object);d.loc[2,"V1"]="not numeric";d.to_csv(f,index=False)
            with self.assertRaisesRegex(ValueError,"Non-numeric"):read_dataset(f,allow_missing=True)
    def test_each_missing_strategy_train_only(self):
        d=self.df.copy();d["V1"]=99999.;d.loc[:179,"V1"]=5.;d.loc[:29,"V1"]=3.;d.loc[1,"V1"]=np.nan;d.loc[200,"V1"]=np.nan
        self.cfg["missing_overrides"]={"V1":{"method":"mean"}}
        parts,_=temporal_split(audit_dataset(d,config=self.cfg)[0])
        for method,expected in [("mean",parts["train"].V1.mean()),("median",5.),("mode",5.),("constant",12.)]:
            self.cfg["missing_overrides"]["V1"]={"method":method,"value":12.}
            fills=fit_imputation(parts["train"],self.cfg);self.assertAlmostEqual(fills["V1"],expected)
            self.assertEqual(apply_imputation(parts["validation"],fills).loc[200,"V1"],expected)
        self.cfg["missing_overrides"]["V1"]={"method":"drop"}
        clean,r=audit_dataset(d,config=self.cfg)
        self.assertEqual(r["missing_rows_removed"],2);self.assertEqual(len(clean),298)
        self.cfg["missing_overrides"]["V1"]={"method":"error"}
        with self.assertRaisesRegex(ValueError,"V1"):audit_dataset(d,config=self.cfg)
    def test_timestamp_missing_dropped_not_imputed(self):
        d=self.df.copy();d.loc[10,"Time"]=np.nan
        clean,r=audit_dataset(d,config=self.cfg)
        self.assertEqual(r["missing_rows_removed"],1)
        self.assertTrue(clean.Time.notna().all())
    def test_per_column_custom_values_and_validation(self):
        self.cfg["missing_default"]="constant";self.cfg["missing_constant"]=1
        self.cfg["missing_overrides"]={"V1":{"method":"constant","value":12.5},"V2":{"method":"constant","value":-4}}
        cfg=validate_config(self.cfg);fills=fit_imputation(self.df,cfg)
        self.assertEqual((fills["V1"],fills["V2"],fills["V3"]),(12.5,-4,1))
        cfg["missing_overrides"]["Amount"]={"method":"constant","value":-1}
        with self.assertRaises(ValueError):validate_config(cfg)
    def test_all_feature_transforms_and_scalers(self):
        parts,_=temporal_split(self.df);self.cfg["selected_features"]=["V1","Amount","Time"]
        for amount in ["log","raw"]:
            for temporal in ["cycle","raw","omit"]:
                for scaling in ["standard","minmax","robust","none"]:
                    cfg={**self.cfg,"amount_transform":amount,"time_transform":temporal,"scaling":scaling}
                    scaler,n,x=fit_features(parts,config=cfg)
                    self.assertEqual(len(n),2+{"cycle":2,"raw":1,"omit":0}[temporal])
                    self.assertIn("log_amount" if amount=="log" else "Amount",n)
                    self.assertNotIn("Class",n);self.assertNotIn("test",x)
                    self.assertTrue(np.isfinite(x["validation"]).all())
                    if scaling=="standard":np.testing.assert_allclose(x["train"].mean(axis=0),0,atol=2e-5)
                    if scaling=="minmax":np.testing.assert_allclose(x["train"].min(axis=0),0,atol=2e-5)
                    if scaling=="none":np.testing.assert_allclose(x["train"],transform_raw(parts["train"],config=cfg).values,atol=1e-5)
    def test_feature_selection_rejects_empty_and_label(self):
        for fields in [[],["Class"],["Time"]]:
            c={**self.cfg,"selected_features":fields,"time_transform":"omit"}
            with self.assertRaises(ValueError):validate_config(c)
    def test_new_experiment_has_no_downstream_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"sample.csv";self.df.to_csv(f,index=False)
            s=Studio();s.load(f,"test","local");s.run_stage("audit");s.run_stage("split");s.run_stage("features")
            old_id=s.run_id;s.test_seen.add(s.digest);s.new_experiment()
            self.assertNotEqual(s.run_id,old_id);self.assertEqual(set(s.outputs),{"import"})
            self.assertEqual(s.status["import"],"done");self.assertTrue(all(s.status[k]=="pending" for k in s.status if k!="import"))
            self.assertTrue(s.snapshot()["test_seen"])
            s.load(f,"test","local");self.assertEqual(set(s.outputs),{"import"})
    def test_feature_invalidation_but_audit_retained(self):
        s=Studio();s.status={k:"done" for k in s.status};c=copy.deepcopy(s.config);c["scaling"]="robust";s.configure(c)
        self.assertEqual(s.status["split"],"done");self.assertEqual(s.status["features"],"stale")
        c=copy.deepcopy(s.config);c["missing_default"]="mean";s.configure(c);self.assertEqual(s.status["audit"],"stale")
if __name__=="__main__":unittest.main()
