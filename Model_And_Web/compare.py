"""
ML Model Comparison Dashboard
Run: streamlit run compare.py
Requires: comparison_results.json in same folder (generated from Colab notebook)
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json, os

st.set_page_config(page_title="ML Model Comparison", page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow:wght@300;400;600;700&display=swap');
:root{--bg:#0a0e14;--surface:#111820;--border:#1e2d3d;--accent:#00e5ff;--accent2:#00ff9d;--warn:#ffb300;--danger:#ff3d57;--text:#cdd9e5;--muted:#4a5568;}
html,body,[class*="css"]{font-family:'Barlow',sans-serif;background-color:var(--bg)!important;color:var(--text)!important;}
.hero{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1.5rem;text-align:center;margin-bottom:0.8rem;}
.hero-task{font-family:'Share Tech Mono',monospace;font-size:0.65rem;letter-spacing:0.15em;color:var(--muted);text-transform:uppercase;}
.hero-model{font-family:'Share Tech Mono',monospace;font-size:1.1rem;color:var(--accent);margin:0.4rem 0;}
.hero-acc{font-size:2.2rem;font-weight:700;margin:0;}
.section-title{font-family:'Share Tech Mono',monospace;font-size:0.72rem;letter-spacing:0.14em;text-transform:uppercase;color:var(--muted);margin:1.8rem 0 0.8rem 0;border-bottom:1px solid var(--border);padding-bottom:0.4rem;}
#MainMenu,footer,header{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="padding:1.5rem 0 1rem 0;border-bottom:1px solid #1e2d3d;margin-bottom:1.5rem;">
  <span style="font-family:'Share Tech Mono',monospace;font-size:1.7rem;color:#00e5ff;letter-spacing:0.08em;">📊 ML MODEL COMPARISON</span>
  <p style="color:#4a5568;font-size:0.82rem;margin-top:0.3rem;">10 Models · 3 Tasks · LOOCV Evaluation · Microwave S11 Classification</p>
</div>
""", unsafe_allow_html=True)

TASKS = ["Material", "Shape", "Size"]
MODEL_NAMES = [
    "KNN", "Decision Tree", "Naive Bayes", "Logistic Regression",
    "SVM (RBF)", "Random Forest", "Extra Trees", "Gradient Boosting",
    "MLP Neural Network", "Voting Ensemble",
]

CACHE_FILE = os.path.join(os.path.dirname(__file__), "comparison_results.json")

def acc_color(v):
    if v >= 80: return "#00ff9d"
    if v >= 60: return "#ffb300"
    return "#ff3d57"

def acc_bg(v):
    if v >= 80: return "rgba(0,255,157,0.12)"
    if v >= 60: return "rgba(255,179,0,0.12)"
    return "rgba(255,61,87,0.12)"

def load_results():
    if not os.path.exists(CACHE_FILE):
        return None
    with open(CACHE_FILE) as f:
        return json.load(f)

results = load_results()

if results is None:
    st.markdown("""
    <div style="background:#111820;border:1px solid #1e2d3d;border-radius:10px;padding:3rem;text-align:center;margin-top:2rem;">
      <div style="font-size:3rem;margin-bottom:1rem;">📂</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:1.1rem;color:#00e5ff;">comparison_results.json NOT FOUND</div>
      <p style="color:#4a5568;margin-top:0.8rem;line-height:1.8;">
        Run the Colab notebook (compare_models.py cell) to train all 10 models.<br>
        Download <b style="color:#cdd9e5;">comparison_results.json</b> from Google Drive<br>
        and place it in the same folder as this file.
      </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Build flat dataframe
rows = []
for task in TASKS:
    for model in MODEL_NAMES:
        if task in results and model in results[task]:
            r = results[task][model]
            rows.append({
                "Model": model, "Task": task,
                "Accuracy": r["accuracy"],
                "Time_s": r.get("train_time_s", 0),
            })
df = pd.DataFrame(rows)

# ── HERO CARDS ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">🏆 Best Model Per Task</div>', unsafe_allow_html=True)
cols = st.columns(3)
task_colors = {"Material": "#00ff9d", "Shape": "#00e5ff", "Size": "#ffb300"}
task_icons  = {"Material": "⚙️", "Shape": "🔷", "Size": "📏"}

for i, task in enumerate(TASKS):
    sub = df[df["Task"] == task]
    best = sub.loc[sub["Accuracy"].idxmax()]
    c = task_colors[task]
    with cols[i]:
        st.markdown(f"""
        <div class="hero" style="border-color:{c};">
          <div class="hero-task">{task_icons[task]} {task}</div>
          <div class="hero-model">{best['Model']}</div>
          <div class="hero-acc" style="color:{c};">{best['Accuracy']:.1f}%</div>
          <div style="font-size:0.72rem;color:#4a5568;margin-top:0.3rem;">⏱ {best['Time_s']:.1f}s training</div>
        </div>
        """, unsafe_allow_html=True)

# ── GROUPED BAR CHART ─────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📊 All Models × All Tasks</div>', unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(14, 5))
fig.patch.set_facecolor("#0a0e14")
ax.set_facecolor("#111820")
ax.grid(axis='y', color='#1e2d3d', linewidth=0.6, alpha=0.8)
ax.set_axisbelow(True)

x = np.arange(len(MODEL_NAMES))
w = 0.26
bar_colors = {"Material": "#00ff9d", "Shape": "#00e5ff", "Size": "#ffb300"}

for ti, task in enumerate(TASKS):
    vals = [df[(df["Model"]==m) & (df["Task"]==task)]["Accuracy"].values[0]
            if len(df[(df["Model"]==m) & (df["Task"]==task)]) > 0 else 0
            for m in MODEL_NAMES]
    bars = ax.bar(x + (ti - 1) * w, vals, w, label=task,
                  color=bar_colors[task], alpha=0.85, edgecolor='#0a0e14', linewidth=0.5)
    for bar, v in zip(bars, vals):
        if v > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{v:.0f}", ha='center', va='bottom', fontsize=6.5, color='#cdd9e5')

ax.set_xticks(x)
ax.set_xticklabels(MODEL_NAMES, rotation=35, ha='right', fontsize=8, color='#cdd9e5')
ax.set_ylabel("Accuracy (%)", color='#4a5568', fontsize=9)
ax.set_ylim(0, 110)
ax.tick_params(colors='#4a5568')
for spine in ax.spines.values():
    spine.set_edgecolor('#1e2d3d')
legend = ax.legend(fontsize=8, framealpha=0.3, labelcolor='#cdd9e5',
                   facecolor='#111820', edgecolor='#1e2d3d')
ax.axhline(80, color='#00ff9d', linewidth=0.6, linestyle='--', alpha=0.4)
ax.axhline(60, color='#ffb300', linewidth=0.6, linestyle='--', alpha=0.4)
fig.tight_layout(pad=1.2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# ── PER-TASK RANKED BARS + SCATTER ────────────────────────────────────────────
st.markdown('<div class="section-title">📈 Per-Task Rankings & Accuracy vs Training Time</div>', unsafe_allow_html=True)
left_col, right_col = st.columns([1.6, 1])

with left_col:
    tab1, tab2, tab3 = st.tabs(["⚙️ Material", "🔷 Shape", "📏 Size"])
    for tab, task in zip([tab1, tab2, tab3], TASKS):
        with tab:
            sub = df[df["Task"]==task].sort_values("Accuracy", ascending=True)
            fig2, ax2 = plt.subplots(figsize=(7, 4.5))
            fig2.patch.set_facecolor("#0a0e14")
            ax2.set_facecolor("#111820")
            colors = [acc_color(v) for v in sub["Accuracy"]]
            bars = ax2.barh(sub["Model"], sub["Accuracy"], color=colors, alpha=0.85,
                            edgecolor='#0a0e14', height=0.6)
            for bar, v in zip(bars, sub["Accuracy"]):
                ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                         f"{v:.1f}%", va='center', fontsize=8, color='#cdd9e5')
            ax2.set_xlim(0, 115)
            ax2.axvline(80, color='#00ff9d', linewidth=0.7, linestyle='--', alpha=0.5)
            ax2.axvline(60, color='#ffb300', linewidth=0.7, linestyle='--', alpha=0.5)
            ax2.tick_params(colors='#4a5568', labelsize=8)
            ax2.set_xlabel("Accuracy (%)", color='#4a5568', fontsize=9)
            for spine in ax2.spines.values():
                spine.set_edgecolor('#1e2d3d')
            fig2.tight_layout(pad=1)
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

with right_col:
    fig3, ax3 = plt.subplots(figsize=(5.5, 4.5))
    fig3.patch.set_facecolor("#0a0e14")
    ax3.set_facecolor("#111820")
    ax3.grid(color='#1e2d3d', linewidth=0.5, alpha=0.7)
    ax3.set_axisbelow(True)
    for task in TASKS:
        sub = df[df["Task"]==task]
        ax3.scatter(sub["Time_s"], sub["Accuracy"], label=task,
                    color=bar_colors[task], s=60, alpha=0.85, edgecolors='#0a0e14', linewidths=0.5)
        for _, row in sub.iterrows():
            ax3.annotate(row["Model"][:6], (row["Time_s"], row["Accuracy"]),
                         fontsize=5.5, color='#4a5568', xytext=(3, 2), textcoords='offset points')
    ax3.set_xlabel("Training Time (s)", color='#4a5568', fontsize=9)
    ax3.set_ylabel("Accuracy (%)", color='#4a5568', fontsize=9)
    ax3.tick_params(colors='#4a5568', labelsize=7)
    for spine in ax3.spines.values():
        spine.set_edgecolor('#1e2d3d')
    ax3.legend(fontsize=7, framealpha=0.3, labelcolor='#cdd9e5',
               facecolor='#111820', edgecolor='#1e2d3d')
    fig3.tight_layout(pad=1)
    st.pyplot(fig3, use_container_width=True)
    plt.close(fig3)

# ── FULL RESULTS TABLE ────────────────────────────────────────────────────────
st.markdown('<div class="section-title">📋 Full Results Table</div>', unsafe_allow_html=True)

pivot = df.pivot(index="Model", columns="Task", values="Accuracy").reset_index()
pivot = pivot.reindex(columns=["Model"] + TASKS)
pivot["Average"] = pivot[TASKS].mean(axis=1).round(2)
pivot["Best Task"] = pivot[TASKS].idxmax(axis=1)
pivot = pivot.sort_values("Average", ascending=False).reset_index(drop=True)
pivot.insert(0, "Rank", range(1, len(pivot)+1))

def color_acc(val):
    if isinstance(val, float):
        c = acc_color(val)
        bg = acc_bg(val)
        return f"background-color:{bg};color:{c};font-weight:600;"
    return ""

styled = pivot.style.applymap(color_acc, subset=TASKS + ["Average"])
st.dataframe(styled, use_container_width=True, height=420)

# ── ACTUAL vs PREDICTED ───────────────────────────────────────────────────────
st.markdown('<div class="section-title">🔍 Actual vs Predicted Values</div>', unsafe_allow_html=True)

task_tab1, task_tab2, task_tab3 = st.tabs(["⚙️ Material", "🔷 Shape", "📏 Size"])
for tab, task in zip([task_tab1, task_tab2, task_tab3], TASKS):
    with tab:
        model_choice = st.selectbox(f"Select model — {task}", MODEL_NAMES,
                                     key=f"avp_{task}", index=len(MODEL_NAMES)-1)
        if task in results and model_choice in results[task]:
            r = results[task][model_choice]
            yt = r["y_true"]
            yp = r["y_pred"]
            avp_df = pd.DataFrame({
                "Sample": range(1, len(yt)+1),
                "True Label": yt,
                "Predicted":  yp,
                "Match": ["✅" if a == b else "❌" for a, b in zip(yt, yp)],
            })
            n_correct = sum(a == b for a, b in zip(yt, yp))
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Samples", len(yt))
            c2.metric("Correct", n_correct)
            c3.metric("Accuracy", f"{n_correct/len(yt)*100:.1f}%")

            def highlight_match(row):
                if row["Match"] == "✅":
                    return ["background-color:rgba(0,255,157,0.08)"] * len(row)
                return ["background-color:rgba(255,61,87,0.08)"] * len(row)

            st.dataframe(avp_df.style.apply(highlight_match, axis=1),
                         use_container_width=True, height=400)
        else:
            st.info("No data available for this selection.")

# ── KEY FINDINGS ──────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">💡 Key Findings</div>', unsafe_allow_html=True)

best_overall = df.groupby("Model")["Accuracy"].mean().idxmax()
best_overall_acc = df.groupby("Model")["Accuracy"].mean().max()
worst_overall = df.groupby("Model")["Accuracy"].mean().idxmin()
worst_overall_acc = df.groupby("Model")["Accuracy"].mean().min()
easiest_task = df.groupby("Task")["Accuracy"].mean().idxmax()
hardest_task = df.groupby("Task")["Accuracy"].mean().idxmin()
above80 = df[df["Accuracy"] >= 80][["Model","Task","Accuracy"]].sort_values("Accuracy", ascending=False)

findings = [
    f"🥇 **Best overall model**: {best_overall} (avg {best_overall_acc:.1f}% across all tasks)",
    f"🔻 **Weakest model**: {worst_overall} (avg {worst_overall_acc:.1f}%)",
    f"✅ **Easiest task**: {easiest_task} (avg {df[df['Task']==easiest_task]['Accuracy'].mean():.1f}%)",
    f"⚠️ **Hardest task**: {hardest_task} (avg {df[df['Task']==hardest_task]['Accuracy'].mean():.1f}%)",
    f"🎯 **{len(above80)} model-task combinations** achieved ≥ 80% accuracy",
    f"⏱ **Fastest model**: {df.groupby('Model')['Time_s'].mean().idxmin()} — slowest: {df.groupby('Model')['Time_s'].mean().idxmax()}",
]

for f in findings:
    st.markdown(f"- {f}")
