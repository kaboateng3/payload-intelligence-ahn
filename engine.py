"""Independent, deterministic MPR007 parsing and payload analytics."""
from dataclasses import dataclass
from io import BytesIO
import csv
import re
import numpy as np
import pandas as pd

TARGET = 91.0
LOW, HIGH, CRITICAL = 72.8, 100.1, 109.2
KPI = 95.0
CATEGORIES = ["Underload", "Within range", "Overload", "Critical overload"]
MATERIALS = ["Saprolite", "Primary"]
PAYLOAD_FIELDS = ["Wet payload", "Dry payload", "Reported weight"]
ALIASES = {
    "Production date": ["date", "production date"],
    "Shift": ["shift"],
    "Cycle start": ["time start", "cycle start", "start time"],
    "Cycle end": ["time finish", "cycle end", "end time"],
    "Cycle duration (s)": ["total duration", "cycle duration (s)", "cycle time"],
    "Loader": ["loading unit", "loader", "loader id"],
    "Loader operator": ["loader operator", "loader operator name"],
    "Truck": ["truck", "truck id"],
    "Truck operator": ["hauler operator", "truck operator", "truck operator name"],
    "Source": ["origin", "source"],
    "Material code": ["material", "material code"],
    "Material description": ["material description", "material category", "material type"],
    "Destination": ["destination"],
    "Nominal wet": ["nominal weight wet", "nominal wet"],
    "Wet payload": ["payload weight wet", "wet payload", "actual payload", "payload (t)"],
    "Dry payload": ["payload weight dry", "dry payload"],
    "Reported weight": ["reported weight"],
    "Loads": ["loads", "load count"],
    "Loading duration (s)": ["loading duration", "loading duration (s)", "loading time"],
}
REQUIRED = ["Production date", "Shift", "Loader", "Loader operator", "Truck", "Material description"]

def norm(value):
    return re.sub(r"\s+", " ", str(value).strip().lower().replace("_", " "))

def raw_frames(blob, filename):
    suffix = filename.lower().rsplit(".", 1)[-1]
    if suffix == "csv":
        try:
            text=blob.decode("utf-8-sig")
        except UnicodeDecodeError:
            text=blob.decode("cp1252")
        try:
            dialect=csv.Sniffer().sniff(text[:8192], delimiters=",;\t")
        except csv.Error:
            dialect=csv.excel
        rows=list(csv.reader(text.splitlines(),dialect))
        return {"CSV": pd.DataFrame(rows)}
    if suffix in ("xlsx", "xls"):
        return pd.read_excel(BytesIO(blob), sheet_name=None, header=None, dtype=object, engine="openpyxl" if suffix=="xlsx" else "xlrd")
    raise ValueError("Upload an .xlsx, .xls or .csv file.")

def map_header(raw, i):
    h = [norm(v) if pd.notna(v) else "" for v in raw.iloc[i]]
    labels = list(h)
    # Merge parent headers with Dry/Wet subheaders without assuming fixed column positions.
    for j, parent in enumerate(h):
        if parent not in ("payload weight", "nominal weight"):
            continue
        end = next((k for k in range(j+1,len(h)) if h[k]),len(h))
        for k in range(j,end):
            for row in range(i+1,min(i+4,len(raw))):
                v = norm(raw.iat[row,k])
                if v in ("wet","dry"):
                    labels[k] = parent+" "+v
                    break
    mapping = {}
    for field, aliases in ALIASES.items():
        for j, label in enumerate(labels):
            if label in aliases:
                mapping[field] = j
                break
    return mapping

def parse_report(blob, filename):
    for sheet, raw in raw_frames(blob, filename).items():
        for i in range(min(100,len(raw))):
            mapping=map_header(raw,i)
            if not set(REQUIRED).issubset(mapping) or not any(f in mapping for f in PAYLOAD_FIELDS):
                continue
            df=pd.DataFrame({k:raw.iloc[i+1:,j] for k,j in mapping.items()})
            df["Report row"]=df.index+1
            # Recognise actual cycle rows, not totals or merged headers.
            date = pd.to_datetime(df["Production date"],errors="coerce",format="mixed")
            dates_valid = date.notna()
            truck_present=df["Truck"].notna() & df["Truck"].astype(str).str.strip().ne("")
            # Keep suspicious rows with a truck and a genuine cycle timestamp, even if date absent.
            timestamps=pd.to_datetime(df.get("Cycle start",pd.Series(index=df.index,dtype=object)),errors="coerce",format="mixed").notna()
            loader_present=df["Loader"].notna() & df["Loader"].astype(str).str.strip().ne("")
            rows=(dates_valid & (truck_present | timestamps | loader_present)) | (truck_present & timestamps)
            df=df.loc[rows].copy()
            if df.empty:
                continue
            df["Production date"]=date.loc[rows].dt.normalize()
            for field in ALIASES:
                if field not in df:
                    df[field]=pd.NA
            for field in ["Cycle start","Cycle end"]:
                df[field]=pd.to_datetime(df[field],errors="coerce",format="mixed")
            for field in PAYLOAD_FIELDS+["Nominal wet","Loads","Cycle duration (s)","Loading duration (s)"]:
                df[field]=pd.to_numeric(df[field].astype(str).str.replace(",","",regex=False),errors="coerce")
            for field in ["Shift","Loader","Loader operator","Truck","Truck operator","Material description","Material code","Source","Destination"]:
                df[field]=df[field].astype("string").str.strip().replace("",pd.NA)
            df["Material"]=df["Material description"].str.upper().map({"SAPROLITE SOIL (OXIDES)":"Saprolite","SAPROLITE":"Saprolite","PRIMARY ROCK":"Primary","PRIMARY":"Primary"})
            df["Shift"]=df["Shift"].str.upper().replace({"D":"Day","N":"Night","DAY":"Day","NIGHT":"Night"})
            return df.reset_index(drop=True), {"sheet":sheet,"header_row":i+1,"mapped":list(mapping),"filename":filename}
    raise ValueError("No recognised cycle table. Expected MPR007 or a flat CSV with Date, Shift, Loading Unit, Loader Operator, Truck, Material Description and a payload column.")

def classify(payload):
    return np.select([payload<LOW,payload<=HIGH,payload<=CRITICAL],CATEGORIES[:3],default=CATEGORIES[3])

def assess(df, payload_field="Wet payload", low_flag=20.0, exclude_very_low=False):
    if payload_field not in PAYLOAD_FIELDS: raise ValueError("Unknown payload measurement.")
    d=df.copy()
    d["Payload (t)"]=d[payload_field]
    finite=np.isfinite(d["Payload (t)"])
    d["Invalid payload"]=~finite | (d["Payload (t)"]<=0)
    d["Very low payload"]=(finite & (d["Payload (t)"]>0) & (d["Payload (t)"]<low_flag))
    d["Nominal mismatch"]=d["Nominal wet"].notna() & ~np.isclose(d["Nominal wet"],TARGET,atol=.01)
    d["Unknown material"]=~d["Material"].isin(MATERIALS)
    d["Missing identity"]=d[["Truck","Loader","Loader operator","Truck operator"]].isna().any(axis=1)
    d["Missing date"]=d["Production date"].isna()
    d["Missing cycle key"]=d[["Truck","Cycle start","Cycle end"]].isna().any(axis=1)
    key_ok=~d["Missing cycle key"]
    d["Duplicate"]=False
    d.loc[key_ok,"Duplicate"]=d.loc[key_ok].duplicated(["Truck","Cycle start","Cycle end"],keep="first")
    d["Invalid load count"]=d["Loads"].notna() & (d["Loads"]!=1)
    d["Excluded"]=d[["Invalid payload","Unknown material","Duplicate","Invalid load count","Missing date"]].any(axis=1) | d["Truck"].isna()
    if exclude_very_low: d["Excluded"] |= d["Very low payload"]
    d["Classification"]="Excluded"
    valid=~d["Excluded"]
    d.loc[valid,"Classification"]=classify(d.loc[valid,"Payload (t)"])
    d["Variance (t)"]=d["Payload (t)"]-TARGET
    return d

def summary(d):
    n=len(d)
    counts=d["Classification"].value_counts()
    u,c,o,x=[int(counts.get(k,0)) for k in CATEGORIES]
    mean=float(d["Payload (t)"].mean()) if n else np.nan
    return {"Cycles":n,"Average (t)":mean,"Underloads":u,"Within range":c,"Overloads":o,"Critical overloads":x,
            "Underload %":100*u/n if n else np.nan,"Compliance %":100*c/n if n else np.nan,
            "Overload %":100*o/n if n else np.nan,"Critical %":100*x/n if n else np.nan,
            "Above 110%":100*(o+x)/n if n else np.nan,
            "KPI pass":bool(n and 100*c/n>=KPI),
            "Policy pass":bool(n and mean<=TARGET and (o+x)/n<=.1 and x==0),
            "Underload shortfall (t)":float((TARGET-d.loc[d["Classification"]=="Underload","Payload (t)"]).sum())}

def grouped(d, keys, minimum=20):
    records=[]
    for key, g in d.groupby(keys,dropna=False,sort=False):
        if not isinstance(key,tuple): key=(key,)
        s=summary(g)
        records.append({**dict(zip(keys,key)),**s,"Sample": "Below minimum" if len(g)<minimum else "Eligible"})
    result=pd.DataFrame(records)
    return result.sort_values(["Sample","Compliance %"],ascending=[False,True]) if not result.empty else result

def histogram(d, width=2.5):
    """Threshold-split intervals; bar height is counts per nominal bin width."""
    p=d["Payload (t)"].to_numpy(float)
    if not len(p): return pd.DataFrame(), np.array([]),np.array([])
    left=max(0,np.floor(min(p.min(),LOW)/width)*width)
    right=np.ceil(max(p.max(),CRITICAL)/width)*width+width
    regular=np.arange(left,right+width/2,width)
    # remove edges nearly identical to thresholds.
    edges=np.sort(np.r_[regular[~np.any(np.isclose(regular[:,None],[LOW,HIGH,CRITICAL]),axis=1)],LOW,HIGH,CRITICAL])
    # Exact boundary values belong to their specified class.
    counts=np.zeros(len(edges)-1,dtype=int)
    for v in p:
        idx=np.searchsorted(edges,v,side="right")-1
        if v==HIGH or v==CRITICAL: idx-=1
        counts[min(max(idx,0),len(counts)-1)]+=1
    widths=np.diff(edges)
    centers=(edges[:-1]+edges[1:])/2
    bars=pd.DataFrame({"left":edges[:-1],"right":edges[1:],"center":centers,"width":widths,"count":counts,"height":counts/widths*width,"class":classify(centers)})
    mean=p.mean(); sd=p.std()
    xs=np.linspace(left,right,500)
    ys=len(p)*width/(sd*np.sqrt(2*np.pi))*np.exp(-.5*((xs-mean)/sd)**2) if sd>0 else np.zeros_like(xs)
    return bars,xs,ys
