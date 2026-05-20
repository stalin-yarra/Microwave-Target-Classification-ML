"""
app.py  --  OELP Unified Dashboard
Run:  streamlit run app.py
"""

import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import streamlit as st
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings("ignore")

st.set_page_config(page_title="OELP Classifier", page_icon="📡",
                   layout="wide", initial_sidebar_state="collapsed")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600;700&display=swap');
html,body,[class*="css"]{font-family:'Barlow',sans-serif;background-color:#0a0e14!important;color:#cdd9e5!important;}
#MainMenu,footer,header{visibility:hidden;}
.stTabs [data-baseweb="tab-list"]{gap:6px;background:#111820;border-radius:10px;padding:6px 8px;border:1px solid #1e2d3d;}
.stTabs [data-baseweb="tab"]{border-radius:8px;padding:8px 30px;font-family:'Share Tech Mono',monospace;font-size:0.85rem;letter-spacing:0.06em;color:#4a5568;}
.stTabs [aria-selected="true"]{background:#1e2d3d;color:#00e5ff!important;box-shadow:0 0 12px rgba(0,229,255,0.15);}
[data-testid="stFileUploader"]{background:#111820;border:1px dashed #1e2d3d;border-radius:10px;padding:1rem;}
div[data-testid="metric-container"]{background:#111820;border:1px solid #1e2d3d;border-radius:10px;padding:14px 18px;}
div[data-testid="metric-container"] label{color:#4a5568!important;font-size:0.75rem!important;}
div[data-testid="metric-container"] div[data-testid="metric-value"]{color:#00e5ff!important;font-family:'Share Tech Mono',monospace;}
.stDataFrame{border:1px solid #1e2d3d;border-radius:8px;}
hr{border-color:#1e2d3d!important;}
.pred-card{background:#111820;border:1px solid #1e2d3d;border-radius:12px;padding:1.4rem 1.2rem 1.2rem;text-align:center;}
.pred-task-label{font-family:'Share Tech Mono',monospace;font-size:0.62rem;letter-spacing:0.18em;text-transform:uppercase;color:#4a5568;margin-bottom:0.6rem;}
.pred-value{font-family:'Share Tech Mono',monospace;font-size:1.55rem;font-weight:700;margin:0.3rem 0;}
.pred-conf{font-size:0.72rem;color:#4a5568;margin-top:0.4rem;}
.conf-track{background:#1e2d3d;border-radius:4px;height:5px;margin:6px 0 10px;overflow:hidden;}
.conf-fill{height:5px;border-radius:4px;}
.top-row{display:flex;justify-content:space-between;align-items:center;font-size:0.75rem;margin:2px 0;padding:3px 0;border-bottom:1px solid #1e2d3d;}
.section-title{font-family:'Share Tech Mono',monospace;font-size:0.68rem;letter-spacing:0.16em;text-transform:uppercase;color:#4a5568;margin:2rem 0 0.8rem;border-bottom:1px solid #1e2d3d;padding-bottom:0.4rem;}
.hero{background:#111820;border:1px solid #1e2d3d;border-radius:10px;padding:1.4rem;text-align:center;}
.hero-task{font-family:'Share Tech Mono',monospace;font-size:0.62rem;letter-spacing:0.15em;color:#4a5568;text-transform:uppercase;}
.hero-model{font-family:'Share Tech Mono',monospace;font-size:1rem;margin:0.4rem 0;}
.hero-acc{font-size:2.1rem;font-weight:700;margin:0;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
FIXED_LEN = 200
TASKS     = ["Material", "Shape", "Size"]
TASK_CFG  = {
    "Shape":    {"model":"model_shape.pkl",    "scaler":"scaler_shape.pkl",    "color":"#00e5ff","emoji":"🔷"},
    "Material": {"model":"model_material.pkl", "scaler":"scaler_material.pkl", "color":"#00ff9d","emoji":"🧱"},
    "Size":     {"model":"model_size.pkl",     "scaler":"scaler_size.pkl",     "color":"#ffb300","emoji":"📐"},
}
TASK_COLORS = {"Material":"#00ff9d","Shape":"#00e5ff","Size":"#ffb300"}
TASK_ICONS  = {"Material":"⚙️","Shape":"🔷","Size":"📏"}


@st.cache_resource(show_spinner=False)
def load_pkl(fname):
    path = os.path.join(MODEL_DIR, fname)
    return joblib.load(path) if os.path.exists(path) else None

@st.cache_data(show_spinner=False)
def load_comparison():
    path = os.path.join(MODEL_DIR, "comparison_results.json")
    if not os.path.exists(path): return None
    with open(path) as f: return json.load(f)

def add_features_array(X):
    extra = []
    for row in X:
        mn=row.mean();std=row.std();mn_=row.min();mx=row.max();rng=mx-mn_
        idx_min=int(np.argmin(row));bw=int((row<mn).sum())
        s=pd.Series(row);skew=float(s.skew());kurt=float(s.kurt())
        e1=float(np.sum(row[:100]**2));e2=float(np.sum(row[100:]**2))
        d1=np.diff(row);d2=np.diff(d1)
        max_d1,min_d1,std_d1=d1.max(),d1.min(),d1.std()
        max_d2,min_d2=d2.max(),d2.min()
        fft=np.abs(np.fft.rfft(row))
        fft_mean=float(fft.mean());fft_std=float(fft.std())
        fft_dom=float(np.argmax(fft));fft_e=float(np.sum(fft**2))
        segs=np.array_split(row,4)
        seg_means=[float(sg.mean()) for sg in segs]
        seg_stds=[float(sg.std()) for sg in segs]
        seg_mins=[float(sg.min()) for sg in segs]
        extra.append([mn,std,mn_,mx,rng,idx_min,bw,skew,kurt,e1,e2,
                      max_d1,min_d1,std_d1,max_d2,min_d2,
                      fft_mean,fft_std,fft_dom,fft_e,
                      *seg_means,*seg_stds,*seg_mins])
    return np.hstack((X, np.array(extra)))

def parse_txt(content):
    vals=[]
    for line in content.splitlines():
        line=line.strip()
        if not line or line.startswith("#"): continue
        parts=line.split()
        if len(parts)>=2:
            try: vals.append(float(parts[1]))
            except ValueError: pass
    if not vals: return None
    arr=np.array(vals,dtype=float)
    return np.interp(np.linspace(0,1,FIXED_LEN),np.linspace(0,1,len(arr)),arr)

def predict_task(raw, task_name):
    cfg=TASK_CFG[task_name]
    model=load_pkl(cfg["model"]);scaler=load_pkl(cfg["scaler"])
    if model is None or scaler is None: return None,None,None
    X_feat=add_features_array(raw.reshape(1,-1))
    X_s=scaler.transform(X_feat)
    pred=model.predict(X_s)[0]
    classes,probs=None,None
    if hasattr(model,"predict_proba"):
        probs=model.predict_proba(X_s)[0];classes=model.classes_
    return pred,classes,probs

def acc_color(v):
    if v>=80: return "#00ff9d"
    if v>=60: return "#ffb300"
    return "#ff3d57"

def acc_bg(v):
    if v>=80: return "rgba(0,255,157,0.10)"
    if v>=60: return "rgba(255,179,0,0.10)"
    return "rgba(255,61,87,0.10)"

def dark_ax(ax):
    ax.set_facecolor("#111820")
    ax.grid(axis="y",color="#1e2d3d",linewidth=0.6,alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_edgecolor("#1e2d3d")
    ax.tick_params(colors="#4a5568")

# HEADER
st.markdown("""
<div style="padding:1.2rem 0 0.8rem;border-bottom:1px solid #1e2d3d;margin-bottom:1.2rem;">
  <span style="font-family:'Share Tech Mono',monospace;font-size:1.55rem;color:#00e5ff;letter-spacing:0.08em;">📡 OELP OBJECT CLASSIFIER</span>
  <p style="color:#4a5568;font-size:0.8rem;margin-top:0.3rem;margin-bottom:0;">
    Electromagnetic Signature Analysis &nbsp;&middot;&nbsp; Shape &nbsp;&middot;&nbsp; Material &nbsp;&middot;&nbsp; Size &nbsp;&middot;&nbsp; LOOCV Validated
  </p>
</div>""", unsafe_allow_html=True)

tab1, tab2 = st.tabs([" PREDICT", " MODEL COMPARISON"])

# ═══════════════════════════ TAB 1 — PREDICT ═══════════════════════════════════
with tab1:
    missing=[t for t,cfg in TASK_CFG.items()
             if not os.path.exists(os.path.join(MODEL_DIR,cfg["model"]))]
    if missing:
        st.error(f"❌ Model files not found for: {", ".join(missing)}. Place all .pkl files beside app.py.")
        st.stop()

    uploaded=st.file_uploader("Upload a magnitude .txt file",type=["txt"],
                               help="Two-column space-separated — second column = magnitude")

    if uploaded is None:
        st.markdown("""<div style="margin:2.5rem 0 1.5rem;text-align:center;color:#4a5568;
            font-family:'Share Tech Mono',monospace;font-size:0.78rem;letter-spacing:0.12em;">
            ↑ UPLOAD A .TXT FILE TO BEGIN CLASSIFICATION</div>""", unsafe_allow_html=True)
        ph=st.columns(3)
        for col,(tname,cfg) in zip(ph,TASK_CFG.items()):
            col.markdown(f"""<div class="pred-card" style="border-color:{cfg['color']}22;">
              <div class="pred-task-label">{cfg['emoji']} {tname}</div>
              <div class="pred-value" style="color:{cfg['color']};opacity:0.25;">—</div>
              <div class="pred-conf">Awaiting input</div></div>""", unsafe_allow_html=True)
    else:
        raw=parse_txt(uploaded.read().decode("utf-8",errors="replace"))
        if raw is None:
            st.error("Could not parse values. Check file format."); st.stop()

        with st.expander("📈 Signal preview", expanded=True):
            fig,ax=plt.subplots(figsize=(11,2.8))
            fig.patch.set_facecolor("#0a0e14"); ax.set_facecolor("#111820")
            ax.plot(raw,lw=1.3,color="#00e5ff",alpha=0.9)
            ax.fill_between(range(len(raw)),raw,alpha=0.07,color="#00e5ff")
            ax.set_xlabel("Sample index",color="#4a5568",fontsize=9)
            ax.set_ylabel("Magnitude",color="#4a5568",fontsize=9)
            ax.set_title("Resampled signal — 200 pts",color="#cdd9e5",fontsize=10,pad=8)
            ax.grid(alpha=0.15,linestyle="--",color="#1e2d3d"); ax.tick_params(colors="#4a5568")
            for sp in ax.spines.values(): sp.set_edgecolor("#1e2d3d")
            plt.tight_layout(); st.pyplot(fig,use_container_width=True); plt.close(fig)

        st.markdown('<div class="section-title">🔍 Classification Results</div>',unsafe_allow_html=True)
        pred_cols=st.columns(3); all_preds={}

        for col,(task_name,cfg) in zip(pred_cols,TASK_CFG.items()):
            with col:
                with st.spinner(""): pred,classes,probs=predict_task(raw,task_name)
                all_preds[task_name]=pred
                if pred is None:
                    st.markdown(f"""<div class="pred-card">
                      <div class="pred-task-label">{cfg['emoji']} {task_name}</div>
                      <div class="pred-value" style="color:#ff3d57;">MODEL ERROR</div>
                      <div class="pred-conf">Check .pkl files</div></div>""",unsafe_allow_html=True)
                    continue
                conf=float(max(probs)) if probs is not None else None
                conf_pct=int(conf*100) if conf else 0
                top_html=""
                if probs is not None and classes is not None:
                    for idx in np.argsort(probs)[::-1][:3]:
                        lbl=classes[idx]; pct=probs[idx]*100
                        bold="font-weight:700;" if lbl==pred else "opacity:0.55;"
                        c=cfg["color"] if lbl==pred else "#4a5568"
                        top_html+=f"""<div class="top-row">
                          <span style="color:#cdd9e5;{bold}">{lbl}</span>
                          <span style="font-family:'Share Tech Mono',monospace;color:{c};font-size:0.75rem;">{pct:.1f}%</span>
                        </div>"""
                st.markdown(f"""<div class="pred-card" style="border-color:{cfg['color']}44;">
                  <div class="pred-task-label">{cfg['emoji']} {task_name}</div>
                  <div class="pred-value" style="color:{cfg['color']};">{pred}</div>
                  <div class="conf-track"><div class="conf-fill" style="width:{conf_pct}%;background:{cfg['color']}"></div></div>
                  <div class="pred-conf">Confidence &nbsp;{conf_pct}%</div>
                  <div style="margin-top:0.9rem;">{top_html}</div>
                </div>""",unsafe_allow_html=True)

        st.markdown('<div class="section-title"> Summary</div>',unsafe_allow_html=True)
        sc=st.columns(3)
        for col,(task_name,cfg) in zip(sc,TASK_CFG.items()):
            col.metric(f"{cfg['emoji']} {task_name}", all_preds.get(task_name,"—"))


# ═══════════════════════ TAB 2 — MODEL COMPARISON ════════════════════════════
with tab2:
    results=load_comparison()
    if results is None:
        st.markdown("""<div style="background:#111820;border:1px solid #1e2d3d;border-radius:10px;
            padding:3rem;text-align:center;margin-top:2rem;">
          <div style="font-size:3rem;margin-bottom:1rem;"></div>
          <div style="font-family:'Share Tech Mono',monospace;font-size:1.1rem;color:#00e5ff;">comparison_results.json NOT FOUND</div>
          <p style="color:#4a5568;margin-top:0.8rem;line-height:1.8;">
            Run the Colab notebook · Download comparison_results.json · Place it beside app.py
          </p></div>""",unsafe_allow_html=True)
        st.stop()

    # Parse JSON — supports BOTH structures
    # Structure A (compare.py): results[task][model_name] = {accuracy, train_time_s, y_true, y_pred}
    # Structure B (new notebook): results["Task__SHORT"]  = {accuracy, elapsed_s, ...}
    rows=[]
    if any(t in results for t in TASKS):
        for task in TASKS:
            for model,r in results.get(task,{}).items():
                rows.append({"Model":model,"Task":task,
                             "Accuracy":r.get("accuracy",0),
                             "Time_s":r.get("train_time_s",r.get("elapsed_s",0))})
    else:
        S2N={"KNN":"K-Nearest Neighbors","DT":"Decision Tree","GNB":"Gaussian Naive Bayes",
             "LR":"Logistic Regression","SVM":"SVM (RBF)","RF":"Random Forest",
             "ET":"Extra Trees","GBM":"Gradient Boosting","HGBM":"HistGradient Boosting",
             "MLP":"MLP Neural Network","VOTE":"Voting Ensemble"}
        for key,r in results.items():
            parts=key.split("__")
            if len(parts)!=2: continue
            task,short=parts
            rows.append({"Model":S2N.get(short,short),"Task":task,
                         "Accuracy":r.get("accuracy",0),
                         "Time_s":r.get("elapsed_s",r.get("train_time_s",0))})

    if not rows:
        st.error("comparison_results.json is empty or has an unexpected structure."); st.stop()

    df=pd.DataFrame(rows)
    present_models=df["Model"].unique().tolist()

    # HERO CARDS
    st.markdown('<div class="section-title">Best Model Per Task</div>',unsafe_allow_html=True)
    hc=st.columns(3)
    for i,task in enumerate(TASKS):
        sub=df[df["Task"]==task]
        if sub.empty: continue
        best=sub.loc[sub["Accuracy"].idxmax()]; c=TASK_COLORS[task]
        with hc[i]:
            st.markdown(f"""<div class="hero" style="border-color:{c}44;">
              <div class="hero-task">{TASK_ICONS[task]} {task}</div>
              <div class="hero-model" style="color:{c};">{best['Model']}</div>
              <div class="hero-acc"   style="color:{c};">{best['Accuracy']:.1f}%</div>
              <div style="font-size:0.72rem;color:#4a5568;margin-top:0.4rem;">⏱ {best['Time_s']:.1f}s training</div>
            </div>""",unsafe_allow_html=True)

    # GROUPED BAR
    st.markdown('<div class="section-title">All Models × All Tasks</div>',unsafe_allow_html=True)
    fig,ax=plt.subplots(figsize=(14,5)); fig.patch.set_facecolor("#0a0e14"); dark_ax(ax)
    x=np.arange(len(present_models)); w=0.26
    for ti,task in enumerate(TASKS):
        vals=[]
        for m in present_models:
            sub=df[(df["Model"]==m)&(df["Task"]==task)]
            vals.append(float(sub["Accuracy"].values[0]) if len(sub) else 0)
        bars=ax.bar(x+(ti-1)*w,vals,w,label=task,color=TASK_COLORS[task],alpha=0.85,edgecolor="#0a0e14",linewidth=0.5)
        for bar,v in zip(bars,vals):
            if v>0: ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.5,f"{v:.0f}",ha="center",va="bottom",fontsize=6.5,color="#cdd9e5")
    ax.set_xticks(x); ax.set_xticklabels(present_models,rotation=35,ha="right",fontsize=8,color="#cdd9e5")
    ax.set_ylabel("Accuracy (%)",color="#4a5568",fontsize=9); ax.set_ylim(0,112)
    ax.axhline(80,color="#00ff9d",linewidth=0.6,linestyle="--",alpha=0.4)
    ax.axhline(60,color="#ffb300",linewidth=0.6,linestyle="--",alpha=0.4)
    ax.legend(fontsize=8,framealpha=0.3,labelcolor="#cdd9e5",facecolor="#111820",edgecolor="#1e2d3d")
    plt.tight_layout(pad=1.2); st.pyplot(fig,use_container_width=True); plt.close(fig)

    # PER-TASK + SCATTER
    st.markdown('<div class="section-title"> Per-Task Rankings & Speed</div>',unsafe_allow_html=True)
    lc,rc=st.columns([1.6,1])
    with lc:
        rt1,rt2,rt3=st.tabs([" Material"," Shape","Size"])
        for tab,task in zip([rt1,rt2,rt3],TASKS):
            with tab:
                sub=df[df["Task"]==task].sort_values("Accuracy",ascending=True)
                fig2,ax2=plt.subplots(figsize=(7,max(3.5,len(sub)*0.45)))
                fig2.patch.set_facecolor("#0a0e14"); ax2.set_facecolor("#111820")
                bars2=ax2.barh(sub["Model"],sub["Accuracy"],color=[acc_color(v) for v in sub["Accuracy"]],alpha=0.85,edgecolor="#0a0e14",height=0.6)
                for bar,v in zip(bars2,sub["Accuracy"]):
                    ax2.text(bar.get_width()+0.5,bar.get_y()+bar.get_height()/2,f"{v:.1f}%",va="center",fontsize=8,color="#cdd9e5")
                ax2.set_xlim(0,115)
                ax2.axvline(80,color="#00ff9d",linewidth=0.7,linestyle="--",alpha=0.5)
                ax2.axvline(60,color="#ffb300",linewidth=0.7,linestyle="--",alpha=0.5)
                ax2.tick_params(colors="#4a5568",labelsize=8)
                ax2.set_xlabel("Accuracy (%)",color="#4a5568",fontsize=9)
                for sp in ax2.spines.values(): sp.set_edgecolor("#1e2d3d")
                fig2.tight_layout(pad=1); st.pyplot(fig2,use_container_width=True); plt.close(fig2)
    with rc:
        fig3,ax3=plt.subplots(figsize=(5.5,4.5)); fig3.patch.set_facecolor("#0a0e14"); ax3.set_facecolor("#111820")
        ax3.grid(color="#1e2d3d",linewidth=0.5,alpha=0.7); ax3.set_axisbelow(True)
        for task in TASKS:
            sub=df[df["Task"]==task]
            ax3.scatter(sub["Time_s"],sub["Accuracy"],label=task,color=TASK_COLORS[task],s=65,alpha=0.85,edgecolors="#0a0e14",linewidths=0.5)
            for _,row in sub.iterrows():
                ax3.annotate(str(row["Model"])[:7],(row["Time_s"],row["Accuracy"]),fontsize=5.5,color="#4a5568",xytext=(3,2),textcoords="offset points")
        ax3.set_xlabel("Training Time (s)",color="#4a5568",fontsize=9)
        ax3.set_ylabel("Accuracy (%)",color="#4a5568",fontsize=9)
        ax3.tick_params(colors="#4a5568",labelsize=7)
        for sp in ax3.spines.values(): sp.set_edgecolor("#1e2d3d")
        ax3.legend(fontsize=7,framealpha=0.3,labelcolor="#cdd9e5",facecolor="#111820",edgecolor="#1e2d3d")
        fig3.tight_layout(pad=1); st.pyplot(fig3,use_container_width=True); plt.close(fig3)

    # FULL TABLE
    st.markdown('<div class="section-title">Full Results Table</div>',unsafe_allow_html=True)
    pivot=df.pivot_table(index="Model",columns="Task",values="Accuracy",aggfunc="first")
    pt=[t for t in TASKS if t in pivot.columns]
    pivot["Average"]=pivot[pt].mean(axis=1).round(2)
    pivot["Best Task"]=pivot[pt].idxmax(axis=1)
    pivot=pivot.sort_values("Average",ascending=False).reset_index()
    pivot.insert(0,"Rank",range(1,len(pivot)+1))
    def color_cell(val):
        try:
            v=float(val)
            return f"background-color:{acc_bg(v)};color:{acc_color(v)};font-weight:600;"
        except: return ""
    st.dataframe(pivot.style.map(color_cell,subset=pt+["Average"]),use_container_width=True,height=420)

    # ACTUAL vs PREDICTED
    st.markdown('<div class="section-title">🔍 Actual vs Predicted (Sample Level)</div>',unsafe_allow_html=True)
    av1,av2,av3=st.tabs([" Material"," Shape","📏 Size"])
    for tab,task in zip([av1,av2,av3],TASKS):
        with tab:
            if any(t in results for t in TASKS):
                task_results=results.get(task,{})
            else:
                task_results={k.split("__")[1]:v for k,v in results.items() if k.startswith(f"{task}__")}
            task_models=list(task_results.keys())
            if not task_models: st.info("No data for this task."); continue
            model_choice=st.selectbox("Select model",task_models,index=len(task_models)-1,key=f"avp_{task}")
            r=task_results.get(model_choice,{}); yt=r.get("y_true",[]); yp=r.get("y_pred",[])
            if not yt: st.info("No prediction data stored for this model."); continue
            n_correct=sum(a==b for a,b in zip(yt,yp))
            c1,c2,c3=st.columns(3)
            c1.metric("Total Samples",len(yt)); c2.metric("Correct",n_correct)
            c3.metric("Accuracy",f"{n_correct/len(yt)*100:.1f}%")
            avp_df=pd.DataFrame({"Sample":range(1,len(yt)+1),"True Label":yt,"Predicted":yp,
                                  "Match":["✅" if a==b else "❌" for a,b in zip(yt,yp)]})
            def hl(row):
                bg="rgba(0,255,157,0.07)" if row["Match"]=="✅" else "rgba(255,61,87,0.07)"
                return [f"background-color:{bg}"]*len(row)
            st.dataframe(avp_df.style.apply(hl,axis=1),use_container_width=True,height=400)

    # KEY FINDINGS
    st.markdown('<div class="section-title">💡 Key Findings</div>',unsafe_allow_html=True)
    bm=df.groupby("Model")["Accuracy"].mean()
    tm=df.groupby("Task")["Accuracy"].mean()
    ts=df.groupby("Model")["Time_s"].mean()
    for finding in [
        f" **Best overall**: {bm.idxmax()} — avg {bm.max():.1f}% across all tasks",
        f" **Weakest overall**: {bm.idxmin()} — avg {bm.min():.1f}%",
        f" **Easiest task**: {tm.idxmax()} — avg {tm.max():.1f}%",
        f"**Hardest task**: {tm.idxmin()} — avg {tm.min():.1f}%",
       
        f"**Fastest**: {ts.idxmin()}   ·   **Slowest**: {ts.idxmax()}",
    ]:
        st.markdown(f"- {finding}")