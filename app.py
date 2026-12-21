from io import BytesIO
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from engine import *

st.set_page_config(page_title="Payload Intelligence – AHN",page_icon="🚚",layout="wide")
COLORS={"Underload":"#E8B866","Within range":"#30C780","Overload":"#FD9F38","Critical overload":"#F65B83"}
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#081C2D;}
[data-testid="stHeader"] {background:#081C2D;}
[data-testid="stSidebar"] {background:#102C43;}
[data-testid="stMetric"] {background:#102C43;border:1px solid #29465C;border-radius:12px;padding:16px;}
[data-testid="stMetricLabel"] {color:#A9C5D8;}
h1,h2,h3 {letter-spacing:-.025em;}
.block-container {padding-top:2rem;padding-bottom:2rem;max-width:1450px;}
</style>
""",unsafe_allow_html=True)

def demo_blob():
    rng=np.random.default_rng(27); n=240
    material=rng.choice(["PRIMARY ROCK","SAPROLITE SOIL (OXIDES)"],n)
    truck=rng.choice(["DEMO-01","DEMO-02","DEMO-03","DEMO-04"],n)
    op=rng.choice(["Demo A","Demo B","Demo C","Demo D"],n)
    payload=np.round(rng.normal(np.where(material=="PRIMARY ROCK",91,84),7)-np.where(truck=="DEMO-01",4,0),1)
    begin=pd.date_range("2026-01-01",periods=n,freq="30min")
    return pd.DataFrame({"Date":begin.date,"Shift":np.where(begin.hour<12,"D","N"),"Time Start":begin,"Time Finish":begin+pd.Timedelta(minutes=20),"Truck":truck,"Loading Unit":rng.choice(["DEMO-L1","DEMO-L2"],n),"Loader Operator":op,"Hauler Operator":"Demo driver","Material Description":material,"Payload Weight Wet":payload,"Payload Weight Dry":payload,"Reported Weight":payload,"Nominal Weight Wet":91,"Loads":1}).to_csv(index=False).encode()

def download(data, name, label):
    # Escape formula-like text in downloaded CSV (Excel interprets leading =,+,-,@).
    safe=data.copy()
    for col in safe.select_dtypes(include=["object","string"]).columns:
        safe[col]=safe[col].map(lambda v:"'"+v if isinstance(v,str) and v.startswith(("=","+","-","@","\t","\r")) else v)
    st.download_button(label,safe.to_csv(index=False).encode("utf-8-sig"),name,"text/csv",key=name)

def table(df, key, name):
    if df.empty: st.info("No matching records."); return
    fmt={k:st.column_config.NumberColumn(format="%.2f") for k in df.columns if k.endswith("%") or k in ["Average (t)","Above 110%","Underload shortfall (t)"]}
    st.dataframe(df,hide_index=True,width="stretch",column_config=fmt,key=key)
    download(df,name,"Download table (CSV)")

def status(flag):
    return "PASS" if flag else "FAIL"

def plot_distribution(d, width):
    bars,xs,ys=histogram(d,width)
    fig=go.Figure()
    for category,color in COLORS.items():
        b=bars[bars["class"]==category]
        fig.add_bar(x=b.center,y=b.height,width=b.width*.95,name=category,marker_color=color,
                    customdata=np.c_[b.left,b.right,b["count"]],
                    hovertemplate="%{customdata[0]:.1f}–%{customdata[1]:.1f} t<br>Actual cycles: %{customdata[2]:.0f}<br>Normalised height: %{y:.1f}<extra>"+category+"</extra>")
    sd=d["Payload (t)"].std(ddof=0)
    if sd>0:
        fig.add_scatter(x=xs,y=ys,name=f"Normal fit · μ {d['Payload (t)'].mean():.2f}, σ {sd:.2f}",mode="lines",line=dict(color="#E5F2FB",width=2.7),hovertemplate="Payload %{x:.1f} t<br>Expected height %{y:.1f}<extra>Normal fit</extra>")
    for value,label,color,y in [(LOW,"Lower 72.8",COLORS["Underload"],1.02),(TARGET,"Rated 91","#F4F8FB",1.10),(HIGH,"Upper 100.1",COLORS["Overload"],1.02),(CRITICAL,"Critical 109.2",COLORS["Critical overload"],1.10)]:
        fig.add_vline(x=value,line_color=color,line_dash="solid" if value==TARGET else "dash",line_width=2)
        fig.add_annotation(x=value,y=y,yref="paper",text=label,showarrow=False,font=dict(color=color,size=11))
    fig.update_layout(template="plotly_dark",paper_bgcolor="#102C43",plot_bgcolor="#102C43",height=510,margin=dict(l=60,r=30,t=65,b=70),barmode="overlay",xaxis_title="Payload (tonnes)",yaxis_title=f"Cycles per {width:g} t (normalised)",legend=dict(orientation="h",y=-.23),font=dict(color="#D8E7F1"),hovermode="closest")
    fig.update_xaxes(gridcolor="#24475D",zeroline=False)
    fig.update_yaxes(gridcolor="#24475D",rangemode="tozero")
    return fig

st.title("Payload Intelligence – AHN")
st.caption("Dispatch analytics  ·  Truck Payload Task Force  ·  Local prototype")
with st.sidebar:
    st.header("Data & filters")
    uploaded=st.file_uploader("Upload original MPR007 report",type=["xlsx","xls","csv"],help="The report is processed in memory on this computer.")
    demo=st.checkbox("Use synthetic demonstration",value=False,disabled=uploaded is not None)
    st.caption("91 t rated payload • 95% within-range KPI")
    if uploaded is None and not demo:
        st.info("Upload a report or enable the demonstration.")
        st.stop()
    try:
        raw,meta=parse_report(uploaded.getvalue() if uploaded else demo_blob(),uploaded.name if uploaded else "synthetic.csv")
    except Exception as e:
        st.error(f"Could not read the report: {e}")
        st.stop()
    available=[k for k in PAYLOAD_FIELDS if k in meta["mapped"]]
    measurement=st.selectbox("Payload measurement",available,help="Wet payload is provisional; confirm with the site's FMS owner.")
    low_flag=st.number_input("Very low payload flag (t)",min_value=0.0,max_value=LOW,value=20.0,step=1.0)
    exclude_low=st.checkbox("Exclude flagged very low payloads",help="Off by default. Enable only following an approved data-quality review.")
    all_rows=assess(raw,measurement,low_flag,exclude_low)
    valid=all_rows[~all_rows.Excluded].copy()
    page=st.radio("View",["Executive & distribution","Loader operators","Trucks","Diagnostic matrix","Trends & cycles","Data quality"])
    mats=st.multiselect("Material",MATERIALS,default=MATERIALS)
    d=valid[valid.Material.isin(mats)].copy()
    if not valid.empty:
        min_date=valid["Production date"].min().date();max_date=valid["Production date"].max().date()
        dates=st.date_input("Production date range",(min_date,max_date),min_value=min_date,max_value=max_date)
        if isinstance(dates,(list,tuple)) and len(dates)==2:
            d=d[d["Production date"].dt.date.between(*dates)]
        elif isinstance(dates,(list,tuple)) and len(dates)==1:
            d=d[d["Production date"].dt.date==dates[0]]
        for field in ["Shift","Loader","Truck","Loader operator"]:
            opts=sorted(valid[field].dropna().unique().tolist())
            selected=st.multiselect(field,opts,placeholder="All")
            if selected: d=d[d[field].isin(selected)]
    minimum=st.number_input("Minimum cycles for comparisons",min_value=1,value=20,step=1)
    st.caption("Comparisons flag small samples; no automatic blame or root-cause attribution.")

if uploaded is None: st.warning("SYNTHETIC DEMONSTRATION — not actual AHN performance.")
else: st.caption(f"Source: {meta['filename']} • {meta['sheet']} • Header row {meta['header_row']} • {len(raw):,} extracted cycle rows")
if exclude_low: st.warning(f"Very low payload exclusion active: positive payloads below {low_flag:g} t removed.")
st.caption(f"Measurement: {measurement} | {len(d):,} valid cycles in current filters | {int(all_rows.Excluded.sum()):,} excluded file-wide")

if page=="Data quality":
    st.header("Data quality & extraction audit")
    st.caption("File-wide audit: not affected by the dashboard filters. Flags can overlap.")
    flags=["Invalid payload","Very low payload","Nominal mismatch","Unknown material","Missing identity","Missing date","Missing cycle key","Duplicate","Invalid load count","Excluded"]
    st.dataframe(pd.DataFrame({"Check":flags,"Rows flagged":[int(all_rows[f].sum()) for f in flags]}),hide_index=True,width="stretch")
    if all_rows["Nominal mismatch"].any():
        weights=sorted(all_rows.loc[all_rows["Nominal mismatch"],"Nominal wet"].unique())
        st.warning(f"FMS nominal wet differs from configured 91 t: {', '.join(f'{x:g} t' for x in weights)}. Confirm with FMS owner; nominal weight does not override the target.")
    if all_rows["Very low payload"].any(): st.warning("Very low records require investigation; positive records remain included by default.")
    flag=st.selectbox("Inspect flagged records",["Any flag"]+flags)
    flagged=all_rows[all_rows[flags].any(axis=1) if flag=="Any flag" else all_rows[flag]]
    cols=["Report row","Production date","Truck","Loader","Loader operator","Material description","Payload (t)","Nominal wet","Classification"]+flags
    table(flagged[cols],"flags","data_quality.csv")
    st.write("Mapped columns:",", ".join(meta["mapped"]))
    with st.expander("Exclusion methodology"):
        st.write("Excluded: non-positive/non-finite payload, unknown material, duplicate complete cycle key, invalid provided load count, missing production date or truck, and optionally very-low flagged payloads. Missing operators or partial keys are flagged but not excluded. Duplicate keys retain the first record; investigate conflicting measurements.")
    st.stop()

if d.empty:
    st.info("No valid cycles match these filters. Adjust the filters or open Data quality.")
    st.stop()

s=summary(d)
if page=="Executive & distribution":
    st.header("Payload performance")
    a,b,c,e=st.columns(4)
    a.metric("Valid cycles",f"{s['Cycles']:,}")
    b.metric("Average payload",f"{s['Average (t)']:.2f} t",f"{s['Average (t)']-TARGET:+.2f} t vs target",delta_color="off")
    c.metric("Within-range compliance",f"{s['Compliance %']:.2f}%",f"{s['Compliance %']-KPI:+.2f} pp vs 95%")
    e.metric("10/10/20 policy",status(s["Policy pass"]))
    st.subheader("Payload compliance chart")
    cards=st.columns(4)
    for col,category,count,pct,limit in zip(cards,CATEGORIES,[s["Underloads"],s["Within range"],s["Overloads"],s["Critical overloads"]],[s["Underload %"],s["Compliance %"],s["Overload %"],s["Critical %"]],["Below 72.8 t","72.8–100.1 t","Above 100.1–109.2 t","Above 109.2 t"]):
        with col:
            st.markdown(f"<div style='border-top:3px solid {COLORS[category]};background:#102C43;border-radius:8px;padding:14px'><div style='font-size:26px;font-weight:650'>{pct:.2f}%</div><div style='color:{COLORS[category]}'>{category}</div><small>{count:,} loads · {limit}</small></div>",unsafe_allow_html=True)
    width=st.select_slider("Histogram nominal bin width (t)",[1,2,2.5,5,10],value=2.5)
    st.plotly_chart(plot_distribution(d,width),width="stretch",config={"displaylogo":False,"toImageButtonOptions":{"format":"png","filename":"payload_distribution","scale":2}})
    st.caption("Bars split at policy boundaries; height is normalised to the nominal bin width. Hover for exact cycle counts. White curve is the fitted normal reference, not a claim of normality. Plot toolbar exports PNG.")
    st.subheader("Separate benchmark checks")
    checks=pd.DataFrame([
        ["Site within-range KPI ≥95%",f"{s['Compliance %']:.2f}%",status(s["KPI pass"])],
        ["10/10/20: mean ≤91 t",f"{s['Average (t)']:.2f} t",status(s["Average (t)"]<=TARGET)],
        ["10/10/20: ≤10% above 100.1 t",f"{s['Above 110%']:.2f}%",status(s["Above 110%"]<=10)],
        ["10/10/20: zero above 109.2 t",str(s["Critical overloads"]),status(s["Critical overloads"]==0)]],columns=["Check","Result","Status"])
    st.dataframe(checks,hide_index=True,width="stretch")
    st.subheader("Material comparison")
    table(grouped(d,["Material"],minimum),"material","material_summary.csv")
    st.caption(f"Underload shortfall: {s['Underload shortfall (t)']:,.1f} t relative to 91 t — theoretical, not guaranteed recoverable production.")
elif page in ["Loader operators","Trucks"]:
    entity="Loader operator" if page=="Loader operators" else "Truck"
    st.header(f"{page} · material-specific performance")
    by=grouped(d,[entity,"Material"],minimum)
    st.caption("Rates use valid cycles within each material and current filter. Above 110% includes critical overloads.")
    metric=st.selectbox("Sort by",["Compliance %","Underload %","Above 110%","Critical overloads","Cycles"])
    lowfirst=metric=="Compliance %"
    by=by.sort_values(metric,ascending=lowfirst)
    eligible_only=st.checkbox("Show eligible samples only")
    if eligible_only: by=by[by.Sample=="Eligible"]
    table(by,"entity",("loader_operator" if entity=="Loader operator" else "truck")+"_summary.csv")
    options=sorted(d[entity].dropna().unique())
    if options:
        selected=st.selectbox("Investigate an individual",options)
        focus=d[d[entity]==selected]
        st.plotly_chart(plot_distribution(focus,2.5),width="stretch")
        table(grouped(focus,["Material","Truck" if entity=="Loader operator" else "Loader operator","Loader"],minimum),"detail","diagnostic_detail.csv")
elif page=="Diagnostic matrix":
    st.header("Operator × truck diagnostic matrix")
    mat=st.selectbox("Material for matrix",sorted(d.Material.unique()))
    focus=d[d.Material==mat]
    metric=st.selectbox("Metric",["Compliance %","Underload %","Above 110%","Critical %"])
    g=grouped(focus,["Loader operator","Truck"],minimum)
    g["Loader operator"]=g["Loader operator"].fillna("Unknown")
    values=g.pivot(index="Loader operator",columns="Truck",values=metric)
    n=g.pivot(index="Loader operator",columns="Truck",values="Cycles").reindex_like(values)
    shown=values.where(n>=minimum)
    fig=go.Figure(go.Heatmap(z=shown.to_numpy(),x=shown.columns.tolist(),y=shown.index.tolist(),customdata=n.to_numpy(),zmin=0,zmax=100,colorscale="RdYlGn" if metric=="Compliance %" else "RdYlGn_r",texttemplate="%{z:.1f}",hovertemplate="%{y} / %{x}<br>Rate %{z:.2f}%<br>Cycles %{customdata:.0f}<extra></extra>"))
    fig.update_layout(template="plotly_dark",paper_bgcolor="#102C43",plot_bgcolor="#102C43",height=max(400,45*len(shown)+130),margin=dict(l=40,t=30,b=40))
    st.plotly_chart(fig,width="stretch")
    st.caption("Blank cells have no data or fewer than the configured minimum cycles. Repeated patterns are investigation leads, not proof of operator or equipment fault.")
    table(g,"matrix","operator_truck_matrix.csv")
else:
    st.header("Performance trends & individual cycles")
    period=st.selectbox("Reporting period",["Daily","Weekly (Monday–Sunday)","Monthly"])
    trend=d.copy()
    trend["Period"]=trend["Production date"].dt.to_period({"Daily":"D","Weekly (Monday–Sunday)":"W-SUN","Monthly":"M"}[period]).dt.start_time
    t=grouped(trend,["Period","Material"],minimum).sort_values("Period")
    fig=go.Figure()
    for mat,g in t.groupby("Material"):
        fig.add_scatter(x=g.Period,y=g["Compliance %"],mode="lines+markers",name=mat,customdata=g.Cycles,hovertemplate="%{y:.2f}% • %{customdata} cycles<extra></extra>")
    fig.add_hline(y=KPI,line_dash="dash",annotation_text="95% KPI")
    fig.update_layout(template="plotly_dark",paper_bgcolor="#102C43",plot_bgcolor="#102C43",yaxis=dict(range=[0,105],title="Within-range compliance (%)"))
    st.plotly_chart(fig,width="stretch")
    table(t,"trend","performance_trends.csv")
    st.subheader("Cycle investigation")
    classes=st.multiselect("Classification",CATEGORIES,default=CATEGORIES)
    view=d[d.Classification.isin(classes)][["Production date","Shift","Cycle start","Cycle end","Truck","Truck operator","Loader","Loader operator","Material","Source","Destination","Payload (t)","Variance (t)","Classification","Cycle duration (s)","Loading duration (s)"]]
    table(view,"cycle","filtered_cycles.csv")
