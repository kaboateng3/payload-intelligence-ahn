"""Run: python -m unittest -v test_engine"""
import unittest
from io import BytesIO
import numpy as np
import pandas as pd
from openpyxl import Workbook
from engine import *

class Tests(unittest.TestCase):
    def flat(self):
        return pd.DataFrame({"Date":["2026-12-18"]*7,"Shift":["N"]*7,"Time Start":pd.date_range("2026-12-18",periods=7,freq="1h"),"Time Finish":pd.date_range("2026-12-18 00:30",periods=7,freq="1h"),"Truck":["T1"]*7,"Loading Unit":["L1"]*7,"Loader Operator":["A"]*7,"Hauler Operator":["B"]*7,"Material Description":["PRIMARY ROCK"]*7,"Payload Weight Wet":[72.7,72.8,100.1,100.2,109.2,109.3,2.1],"Nominal Weight Wet":[74.6]*7,"Loads":[1]*7})
    def test_boundaries(self):
        r,_=parse_report(self.flat().to_csv(index=False).encode(),"test.csv")
        a=assess(r)
        self.assertEqual(a.Classification.tolist(),["Underload","Within range","Within range","Overload","Overload","Critical overload","Underload"])
        self.assertEqual(a["Very low payload"].sum(),1)
        self.assertEqual(a["Nominal mismatch"].sum(),7)
        self.assertEqual(assess(r,exclude_very_low=True).Excluded.sum(),1)
        s=summary(a)
        self.assertEqual(s["Cycles"],7)
        self.assertFalse(s["Policy pass"])
        self.assertFalse(s["KPI pass"])
        self.assertAlmostEqual(s["Above 110%"],300/7)
        for width in [1,2,2.5,5,10]:
            bars,_,_=histogram(a,width)
            self.assertEqual(bars["count"].sum(),7)
            for cat,count in a.Classification.value_counts().items():
                self.assertEqual(bars.loc[bars["class"]==cat,"count"].sum(),count)
    def test_duplicate_invalid(self):
        df=self.flat(); df=pd.concat([df,df.iloc[[0]]],ignore_index=True)
        df.loc[1,"Payload Weight Wet"]=0
        df.loc[2,"Material Description"]="unknown"
        r,_=parse_report(df.to_csv(index=False).encode(),"test.csv")
        a=assess(r)
        self.assertEqual(a.Excluded.sum(),3)
        self.assertEqual(a.Duplicate.sum(),1)
    def test_mpr_layout(self):
        w=Workbook();s=w.active;s.title="MPR007"
        s.append(["metadata"]);s.append(["Date","Shift","Time Start","Time Finish","Loading Unit","Loader Operator","Truck","Hauler Operator","Material Description","Nominal Weight",None,"Payload Weight",None,"Reported Weight","Loads"])
        s.append([None]*9+["Dry","Wet","Dry","Wet","Tonnes","Count"])
        s.append(["2026-12-18","N","2026-12-18 08:00","2026-12-18 08:30","L1","A","T1","B","SAPROLITE SOIL (OXIDES)",74.6,74.6,85,88,87,1])
        s.append(["2026-12-18"]);s.append(["Total"])
        f=BytesIO();w.save(f)
        r,m=parse_report(f.getvalue(),"test.xlsx")
        self.assertEqual(len(r),1)
        self.assertEqual(m["header_row"],2)
        self.assertEqual(r.Material.iloc[0],"Saprolite")
        self.assertEqual(assess(r)["Payload (t)"].iloc[0],88)
        self.assertEqual(assess(r,"Dry payload")["Payload (t)"].iloc[0],85)
        self.assertEqual(assess(r,"Reported weight")["Payload (t)"].iloc[0],87)
    def test_policy_independent(self):
        a=pd.DataFrame({"Payload (t)":[70.0]*20,"Classification":["Underload"]*20})
        self.assertTrue(summary(a)["Policy pass"])
        self.assertFalse(summary(a)["KPI pass"])

if __name__=="__main__": unittest.main()
