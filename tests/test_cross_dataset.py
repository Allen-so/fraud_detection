"""Schema adaptation and leak-proof categorical training tests."""
import copy,tempfile,unittest
from pathlib import Path
import pandas as pd,numpy as np
from src.pipeline import (Studio,read_dataset,adapt_source,fit_imputation,fit_categories,fit_features,transform_raw,apply_imputation,input_columns,DEFAULT)
class CrossDatasetTests(unittest.TestCase):
    def test_banksim_mapping_no_identity_or_demographics(self):
        d=pd.DataFrame({"step":[0,1,2,3],"amount":[2,3,4,5],"category":["'food'","'food'","'travel'","'travel'"],"customer":["a","b","c","d"],"merchant":["m"]*4,"gender":["'F'"]*4,"fraud":[0,1,0,1]})
        out=adapt_source(d,True)
        self.assertEqual(input_columns(out),["Time","Amount","Category"])
        self.assertEqual(out.Time.tolist(),[0,86400,172800,259200])
        self.assertNotIn("customer",out);self.assertNotIn("gender",out)
        self.assertEqual(out.Category.tolist(),["food","food","travel","travel"])
    def test_sparkov_timestamp_dist_and_label(self):
        d=pd.DataFrame({"trans_date_trans_time":["2020-06-21 12:14:25","2020-06-21 12:20:25"],"amt":[2,8],"category":["grocery","travel"],"lat":[0.,0.],"long":[0.,0.],"merch_lat":[0.,0.],"merch_long":[1.,0.],"first":["test","test"],"cc_num":[1,2],"is_fraud":[0,1]})
        out=adapt_source(d,True)
        self.assertEqual(out.Time.tolist(),[1592741665.,1592742025.])
        self.assertAlmostEqual(out.Distance_km.iloc[0],111.195,places=2)
        self.assertNotIn("cc_num",out);self.assertNotIn("first",out)
        self.assertNotIn("is_fraud",out)
    def test_category_vocab_fit_train_only_and_unseen(self):
        train=pd.DataFrame({"Time":[1,2,3],"Amount":[1.,2.,3.],"Category":["food","food","travel"]})
        validation=pd.DataFrame({"Time":[4,5],"Amount":[4.,5.],"Category":["new",None]})
        cfg={**DEFAULT,"selected_features":["Time","Amount","Category"],"time_transform":"omit","scaling":"none"}
        fills=fit_imputation(train,cfg);levels=fit_categories(train,cfg,fills)
        self.assertEqual(fills["Category"],"food");self.assertEqual(levels,["food","travel"])
        scaler,n,x=fit_features({"train":train,"validation":validation},config=cfg,fills=fills,categories=levels)
        self.assertIn("Category=<unseen>",n);self.assertNotIn("Category=new",n)
        self.assertEqual(x["validation"][0,n.index("Category=<unseen>")],1)
        self.assertEqual(x["validation"][1,n.index("Category=food")],1)
    def test_unknown_source_rejected(self):
        with self.assertRaisesRegex(ValueError,"unknown schema"):adapt_source(pd.DataFrame({"time":[1],"amount":[2],"fraud":[0]}),True)
    def test_real_downloaded_sources(self):
        for name,rows,fraud,cols in [("banksim",594643,7200,3),("sparkov",555719,2145,4)]:
            p=Path("data/cross-dataset/"+name+".csv")
            if not p.exists():self.skipTest("Download both research datasets")
            s=Studio();s.load(p,p.name,name);self.assertEqual(s.profile,name)
            self.assertEqual((len(s.df),int(s.df.Class.sum()),len(s.input_features)),(rows,fraud,cols))
            for st in ("audit","split","features"):s.run_stage(st)
            self.assertNotIn("Class",s.features);self.assertTrue(any(x.startswith("Category=") for x in s.features))
            self.assertTrue(np.isfinite(s.xs["train"]).all())
if __name__=="__main__":unittest.main()
