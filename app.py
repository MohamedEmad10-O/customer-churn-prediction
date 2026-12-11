"""
Customer Churn Intelligence Dashboard
Run:  streamlit run app.py
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train import CATEGORICAL_COLS, DATA_PATH, FEATURES, NUMERIC_COLS

# ------------------------------------------------------------------ config
st.set_page_config(page_title="Churn Intelligence", page_icon="📉", layout="wide")

STAY, CHURN = "#257de0", "#f47230"          # categorical slots 1 & 2 (CVD-validated)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GOOD, WARN, SERIOUS, CRIT = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
FONT = "Inter, -apple-system, Segoe UI, sans-serif"

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  html, body, [class*="css"] {{ font-family: {FONT}; }}
  .stApp {{ background:#f6f7f9; }}
  .block-container {{ padding-top: 1.6rem; max-width: 1400px; }}
  h1, h2, h3 {{ color:{INK}; letter-spacing:-0.01em; }}
  .hero {{ background: linear-gradient(120deg,#0e3d7e 0%,#1b64be 60%,#338ced 100%);
           border-radius:16px; padding:26px 30px; color:white; margin-bottom:18px; }}
  .hero h1 {{ color:white; margin:0; font-size:1.9rem; font-weight:700; }}
  .hero p  {{ color:#dbe9fb; margin:6px 0 0 0; font-size:0.98rem; }}
  .kpi {{ background:white; border:1px solid #e7e9ee; border-radius:14px;
          padding:16px 18px; height:100%; }}
  .kpi .label {{ color:{INK2}; font-size:0.82rem; font-weight:500; text-transform:uppercase;
                 letter-spacing:0.04em; }}
  .kpi .value {{ color:{INK}; font-size:1.85rem; font-weight:700; line-height:1.25; margin-top:4px; }}
  .kpi .sub   {{ color:{INK2}; font-size:0.82rem; margin-top:2px; }}
  .card {{ background:white; border:1px solid #e7e9ee; border-radius:14px; padding:6px 8px 2px 8px; }}
  .insight {{ background:white; border-left:4px solid {STAY}; border-radius:10px;
              padding:12px 16px; margin-bottom:10px; color:{INK}; font-size:0.93rem; }}
  .insight b {{ color:{INK}; }}
  .risk {{ border-radius:14px; padding:18px 20px; color:white; }}
  .stTabs [role="tablist"] {{ gap:8px; }}
  .stTabs button[role="tab"] {{ background:white; border:1px solid #e7e9ee; border-radius:10px;
                                padding:8px 18px; }}
  .stTabs button[role="tab"] p {{ font-weight:600; font-size:0.95rem; }}
  .stTabs button[role="tab"][aria-selected="true"] {{ background:{STAY}; border-color:{STAY}; }}
  .stTabs button[role="tab"][aria-selected="true"] p {{ color:white; }}
  .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display:none; }}
  footer {{ visibility:hidden; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_resource
def load_model():
    try:
        return joblib.load("churn_model.pkl")
    except Exception:
        # The saved model was built with different library versions -> rebuild it here
        import subprocess, sys
        with st.spinner("Training the model for this environment (one time only)…"):
            subprocess.run([sys.executable, "train.py"], check=True)
        return joblib.load("churn_model.pkl")


@st.cache_data
def load_report():
    with open("model_report.json") as f:
        return json.load(f)


@st.cache_data
def load_df():
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "customerID"])
    df["Senior"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                               labels=["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"])
    return df


model, report, df = load_model(), load_report(), load_df()


def style(fig, height=340, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=46, b=10),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=FONT, color=INK2, size=12),
        title_font=dict(color=INK, size=15),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    title=None) if legend else None,
        showlegend=legend, hoverlabel=dict(font_family=FONT),
        bargap=0.35,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS)
    return fig


def kpi(col, label, value, sub=""):
    col.markdown(f"<div class='kpi'><div class='label'>{label}</div>"
                 f"<div class='value'>{value}</div><div class='sub'>{sub}</div></div>",
                 unsafe_allow_html=True)


def churn_rate_bar(data, col, title, order=None, height=320):
    g = data.groupby(col, observed=True)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
    g = g.reindex(order) if order else g.sort_values(ascending=False)
    n = data.groupby(col, observed=True).size().reindex(g.index)
    fig = go.Figure(go.Bar(
        x=g.index.astype(str), y=g.values, marker_color=CHURN,
        marker_cornerradius=4, text=[f"{v:.0f}%" for v in g.values], textposition="outside",
        textfont=dict(color=INK), customdata=n.values,
        hovertemplate="<b>%{x}</b><br>Churn rate: %{y:.1f}%<br>Customers: %{customdata:,}<extra></extra>",
    ))
    fig.update_yaxes(title="Churn rate", ticksuffix="%", range=[0, max(g.values) * 1.25])
    return style(fig, height, legend=False).update_layout(title=title)


# ------------------------------------------------------------------ header
st.markdown("""
<div class='hero'>
  <h1>📉 Customer Churn Intelligence</h1>
  <p>Telco customer analytics · XGBoost churn model · predict who is about to leave and why</p>
</div>""", unsafe_allow_html=True)

tab_overview, tab_model, tab_predict, tab_batch = st.tabs(
    ["📊  Overview", "🤖  Model Performance", "🔮  Predict a Customer", "📁  Batch Scoring"])

# ================================================================== OVERVIEW
with tab_overview:
    f1, f2, f3 = st.columns(3)
    contracts = f1.multiselect("Contract", sorted(df["Contract"].unique()),
                               default=sorted(df["Contract"].unique()))
    internets = f2.multiselect("Internet Service", sorted(df["InternetService"].unique()),
                               default=sorted(df["InternetService"].unique()))
    tmin, tmax = f3.slider("Tenure (months)", 0, 72, (0, 72))
    d = df[df["Contract"].isin(contracts) & df["InternetService"].isin(internets)
           & df["tenure"].between(tmin, tmax)]

    if d.empty:
        st.warning("No customers match these filters.")
    else:
        churned = d[d["Churn"] == "Yes"]
        k1, k2, k3, k4, k5 = st.columns(5)
        kpi(k1, "Customers", f"{len(d):,}", "in current selection")
        kpi(k2, "Churn rate", f"{len(churned) / len(d):.1%}", f"{len(churned):,} customers left")
        kpi(k3, "Monthly revenue lost", f"${churned['MonthlyCharges'].sum():,.0f}",
            f"{churned['MonthlyCharges'].sum() / d['MonthlyCharges'].sum():.0%} of monthly revenue")
        kpi(k4, "Avg tenure – churned", f"{churned['tenure'].mean():.0f} mo",
            f"vs {d[d['Churn'] == 'No']['tenure'].mean():.0f} mo for retained")
        kpi(k5, "Avg monthly bill – churned", f"${churned['MonthlyCharges'].mean():.0f}",
            f"vs ${d[d['Churn'] == 'No']['MonthlyCharges'].mean():.0f} for retained")
        st.write("")

        c1, c2 = st.columns([1, 1.6])
        with c1:
            counts = d["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0)
            fig = go.Figure(go.Pie(
                labels=["Retained", "Churned"], values=counts.values, hole=0.68,
                marker=dict(colors=[STAY, CHURN], line=dict(color="white", width=2)),
                sort=False, textinfo="percent", textfont=dict(color="white", size=13),
                hovertemplate="<b>%{label}</b><br>%{value:,} customers<extra></extra>"))
            fig.add_annotation(text=f"<b>{len(d):,}</b><br><span style='font-size:11px'>customers</span>",
                               showarrow=False, font=dict(size=20, color=INK))
            st.plotly_chart(style(fig).update_layout(title="Customer status"), width="stretch")
        with c2:
            st.plotly_chart(churn_rate_bar(d, "Contract", "Churn rate by contract type",
                                           ["Month-to-month", "One year", "Two year"]),
                            width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(churn_rate_bar(d, "TenureGroup", "Churn rate by tenure",
                                           ["0–12 mo", "13–24 mo", "25–48 mo", "49–72 mo"]),
                            width="stretch")
        with c4:
            st.plotly_chart(churn_rate_bar(d, "PaymentMethod", "Churn rate by payment method"),
                            width="stretch")

        c5, c6 = st.columns(2)
        with c5:
            fig = px.histogram(d, x="MonthlyCharges", color="Churn", nbins=30, barmode="overlay",
                               color_discrete_map={"No": STAY, "Yes": CHURN}, opacity=0.75,
                               category_orders={"Churn": ["No", "Yes"]})
            fig.for_each_trace(lambda t: t.update(name="Retained" if t.name == "No" else "Churned"))
            fig.update_xaxes(title="Monthly charges ($)")
            fig.update_yaxes(title="Customers")
            st.plotly_chart(style(fig).update_layout(title="Monthly charges distribution"),
                            width="stretch")
        with c6:
            services = ["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection",
                        "StreamingTV", "StreamingMovies"]
            rows = []
            for s in services:
                sub = d[d[s] != "No internet service"]
                for v in ["Yes", "No"]:
                    part = sub[sub[s] == v]
                    if len(part):
                        rows.append({"Service": s, "Has service": v,
                                     "Churn rate": (part["Churn"] == "Yes").mean() * 100})
            sv = pd.DataFrame(rows)
            if not sv.empty:
                fig = px.bar(sv, x="Churn rate", y="Service", color="Has service", barmode="group",
                             orientation="h", color_discrete_map={"Yes": STAY, "No": CHURN},
                             category_orders={"Has service": ["Yes", "No"]})
                fig.update_traces(marker_cornerradius=4,
                                  hovertemplate="%{y}: %{x:.1f}% churn<extra></extra>")
                fig.update_xaxes(ticksuffix="%", title="Churn rate", gridcolor=GRID, showgrid=True)
                fig.update_yaxes(title=None, showgrid=False)
                st.plotly_chart(style(fig).update_layout(title="Add-on services: churn with vs without",
                                                         legend_title_text="Has service"),
                                width="stretch")

        st.subheader("💡 Key insights")
        g = lambda col, val: (df[df[col] == val]["Churn"] == "Yes").mean()
        i1, i2 = st.columns(2)
        i1.markdown(f"<div class='insight'><b>Contract is the #1 driver.</b> Month-to-month customers churn "
                    f"at <b>{g('Contract', 'Month-to-month'):.0%}</b> vs <b>{g('Contract', 'Two year'):.0%}</b> "
                    f"on two-year contracts.</div>", unsafe_allow_html=True)
        i1.markdown(f"<div class='insight'><b>The first year is critical.</b> Customers in their first 12 months "
                    f"churn at <b>{(df[df['tenure'] <= 12]['Churn'] == 'Yes').mean():.0%}</b>.</div>",
                    unsafe_allow_html=True)
        i2.markdown(f"<div class='insight'><b>Fiber optic customers leave more:</b> "
                    f"<b>{g('InternetService', 'Fiber optic'):.0%}</b> churn vs "
                    f"<b>{g('InternetService', 'DSL'):.0%}</b> on DSL — review pricing and quality.</div>",
                    unsafe_allow_html=True)
        i2.markdown(f"<div class='insight'><b>Electronic check is a red flag:</b> "
                    f"<b>{g('PaymentMethod', 'Electronic check'):.0%}</b> churn — push automatic payments."
                    f"</div>", unsafe_allow_html=True)

# ================================================================== MODEL
with tab_model:
    met = report["metrics"]
    best = met["test"]
    k1, k2, k3, k4, k5 = st.columns(5)
    kpi(k1, "Recall (churn)", f"{best['Recall']:.0%}", "churners caught")
    kpi(k2, "Precision (churn)", f"{best['Precision']:.0%}", "of flagged really churn")
    kpi(k3, "F1 (churn)", f"{best['F1']:.2f}", "selection metric")
    kpi(k4, "ROC-AUC", f"{best['ROC-AUC']:.2f}", "ranking quality")
    kpi(k5, "Accuracy", f"{best['Accuracy']:.0%}", f"on {report['n_test']:,} test customers")
    st.write("")

    m1, m2 = st.columns([1.3, 1])
    with m1:
        rows = [{"Set": s.capitalize(), "Metric": k, "Score": v}
                for s in ["train", "test"] for k, v in met[s].items()]
        mdf = pd.DataFrame(rows)
        fig = px.bar(mdf, x="Metric", y="Score", color="Set", barmode="group",
                     color_discrete_map={"Train": "#84b9f3", "Test": STAY},
                     category_orders={"Set": ["Train", "Test"]}, text_auto=".2f")
        fig.update_traces(marker_cornerradius=4, textposition="outside", textfont=dict(color=INK),
                          hovertemplate="%{x}: %{y:.3f}<extra>%{fullData.name}</extra>")
        fig.update_yaxes(range=[0, 1.08], title=None)
        fig.update_xaxes(title=None)
        st.plotly_chart(style(fig, 360).update_layout(title="XGBoost – train vs test (no overfitting)"),
                        width="stretch")
    with m2:
        cm = np.array(report["confusion_matrix"])
        labels = [["True Stay", "False Churn alarm"], ["Missed churner", "Caught churner"]]
        text = [[f"<b>{cm[i][j]:,}</b><br>{labels[i][j]}" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted Stay", "Predicted Churn"], y=["Actual Stay", "Actual Churn"],
            colorscale=[[0, "#eaf2fd"], [1, "#1757ac"]], showscale=False, text=text,
            texttemplate="%{text}", textfont=dict(size=13), xgap=3, ygap=3,
            hovertemplate="%{y} → %{x}: %{z:,}<extra></extra>"))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        st.plotly_chart(style(fig, 360, legend=False).update_layout(title="Confusion matrix – XGBoost"),
                        width="stretch")

    m3, m4 = st.columns(2)
    with m3:
        roc = report["roc"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                 line=dict(color=AXIS, dash="dash", width=1.5), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name="XGBoost",
                                 line=dict(color=STAY, width=2.5), fill="tozeroy",
                                 fillcolor="rgba(37,125,224,0.10)",
                                 hovertemplate="FPR %{x:.2f} · TPR %{y:.2f}<extra></extra>"))
        fig.add_annotation(x=0.6, y=0.3, text=f"<b>AUC = {best['ROC-AUC']:.3f}</b>", showarrow=False,
                           font=dict(color=INK, size=14))
        fig.update_xaxes(title="False positive rate", range=[0, 1])
        fig.update_yaxes(title="True positive rate", range=[0, 1.02])
        st.plotly_chart(style(fig, 380).update_layout(title="ROC curve"), width="stretch")
    with m4:
        imp = pd.Series(report["feature_importance"]).head(10).sort_values()
        fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=STAY,
                               marker_cornerradius=4,
                               hovertemplate="%{y}: F1 drops by %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title="Drop in F1 when shuffled", gridcolor=GRID, showgrid=True)
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(style(fig, 380, legend=False).update_layout(title="Top 10 features (permutation importance)"),
                        width="stretch")

    st.markdown("<div class='insight'><b>Why optimise for recall/F1, not accuracy?</b> The data is imbalanced "
                "(73% stay / 27% churn). A model that always says “stay” scores 73% accuracy and catches "
                "nobody. Models were tuned with GridSearchCV on <b>F1</b>, with class weighting "
                "(<code>scale_pos_weight=2.8</code>), so the model catches more than 8 in 10 churners.</div>",
                unsafe_allow_html=True)

    with st.expander("📋 Full metrics table (train vs test)"):
        st.dataframe(pd.DataFrame(met).round(3), width="stretch")
        st.caption("Tuned params: n_estimators=200, max_depth=5, learning_rate=0.01, subsample=0.8, "
                   "colsample_bytree=0.8, gamma=0.1, reg_lambda=1, scale_pos_weight=2.8")

# ================================================================== PREDICT
with tab_predict:
    left, right = st.columns([1.55, 1])
    with left:
        st.markdown("##### 👤 Customer profile")
        a1, a2, a3 = st.columns(3)
        gender = a1.selectbox("Gender", ["Female", "Male"])
        senior = a2.selectbox("Senior citizen", ["No", "Yes"])
        partner = a3.selectbox("Partner", ["No", "Yes"])
        dependents = a1.selectbox("Dependents", ["No", "Yes"])
        tenure = a2.number_input("Tenure (months)", 0, 72, 5)
        contract = a3.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

        st.markdown("##### 📡 Services")
        b1, b2, b3 = st.columns(3)
        phone = b1.selectbox("Phone service", ["Yes", "No"])
        multiple = b2.selectbox("Multiple lines", ["No phone service"] if phone == "No" else ["No", "Yes"])
        internet = b3.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        opts = ["No internet service"] if internet == "No" else ["No", "Yes"]
        security = b1.selectbox("Online security", opts)
        backup = b2.selectbox("Online backup", opts)
        protection = b3.selectbox("Device protection", opts)
        support = b1.selectbox("Tech support", opts)
        tv = b2.selectbox("Streaming TV", opts)
        movies = b3.selectbox("Streaming movies", opts)

        st.markdown("##### 💳 Billing")
        c1, c2, c3, c4 = st.columns(4)
        paperless = c1.selectbox("Paperless billing", ["Yes", "No"])
        payment = c2.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                  "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = c3.number_input("Monthly charges ($)", 18.0, 120.0, 85.0, step=0.5)
        total = c4.number_input("Total charges ($)", 0.0, 9000.0, float(round(monthly * tenure, 2)), step=10.0)

    customer = pd.DataFrame([{
        "gender": gender, "Partner": partner, "Dependents": dependents, "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "SeniorCitizen": 1 if senior == "Yes" else 0, "tenure": tenure,
        "MonthlyCharges": monthly, "TotalCharges": total,
    }])[FEATURES]

    with right:
        proba = float(model.predict_proba(customer)[0, 1])
        if proba >= 0.7:
            level, color, icon = "High risk", CRIT, "⛔"
        elif proba >= 0.5:
            level, color, icon = "Elevated risk", SERIOUS, "⚠️"
        elif proba >= 0.3:
            level, color, icon = "Watch", WARN, "👀"
        else:
            level, color, icon = "Low risk", GOOD, "✅"

        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=proba * 100,
            number=dict(suffix="%", font=dict(size=46, color=INK)),
            title=dict(text="Churn probability", font=dict(size=15, color=INK2)),
            gauge=dict(axis=dict(range=[0, 100], ticksuffix="%", tickcolor=AXIS),
                       bar=dict(color=color, thickness=0.28), bgcolor="white", borderwidth=0,
                       steps=[dict(range=[0, 30], color="#e8f6ea"), dict(range=[30, 50], color="#fff6e0"),
                              dict(range=[50, 70], color="#fdebe2"), dict(range=[70, 100], color="#fbe3e3")],
                       threshold=dict(line=dict(color=INK, width=2), thickness=0.8, value=50))))
        fig.update_layout(height=300, margin=dict(l=40, r=40, t=50, b=10), paper_bgcolor="white",
                          font=dict(family=FONT))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"<div class='risk' style='background:{color}; "
                    f"color:{'#0b0b0b' if color == WARN else 'white'}'>"
                    f"<div style='font-size:1.25rem;font-weight:700'>{icon} {level}</div>"
                    f"<div style='margin-top:4px'>Decision threshold is 50% — this customer is "
                    f"{'<b>predicted to churn</b>' if proba >= 0.5 else '<b>predicted to stay</b>'}.</div>"
                    f"</div>", unsafe_allow_html=True)
        st.write("")

        tips = []
        if contract == "Month-to-month":
            tips.append(("📝", "Offer a discount to move to a 1- or 2-year contract."))
        if tenure <= 12:
            tips.append(("🎁", "New customer — enrol in an onboarding / loyalty programme."))
        if internet != "No" and support == "No":
            tips.append(("🛠️", "Give 3 months of free Tech Support."))
        if internet != "No" and security == "No":
            tips.append(("🔒", "Bundle Online Security at a reduced price."))
        if payment == "Electronic check":
            tips.append(("💳", "Incentivise switching to automatic payment."))
        if internet == "Fiber optic" and monthly > 80:
            tips.append(("📶", "Review Fiber pricing — bill is above the churner average."))
        st.markdown("##### 🎯 Retention playbook")
        if proba < 0.3:
            st.markdown("<div class='insight'>Customer is healthy — no action needed beyond standard care.</div>",
                        unsafe_allow_html=True)
        elif tips:
            for ic, t in tips:
                st.markdown(f"<div class='insight'>{ic} {t}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='insight'>Reach out with a personalised satisfaction check-in.</div>",
                        unsafe_allow_html=True)

# ================================================================== BATCH
with tab_batch:
    st.markdown("Upload a CSV with the same columns as the Telco dataset (`customerID` optional). "
                "Every customer gets a churn probability and risk level.")
    up = st.file_uploader("Customer file (.csv)", type="csv")
    use_sample = st.toggle("Or try it on 200 sample customers from the dataset", value=up is None)

    batch = None
    if up is not None:
        batch = pd.read_csv(up)
    elif use_sample:
        batch = pd.read_csv(DATA_PATH).sample(200, random_state=7)

    if batch is not None:
        missing = [c for c in FEATURES if c not in batch.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            X = batch[FEATURES].copy()
            X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0)
            out = batch.copy()
            out["ChurnProbability"] = model.predict_proba(X)[:, 1].round(3)
            out["RiskLevel"] = pd.cut(out["ChurnProbability"], [-0.01, 0.3, 0.5, 0.7, 1.0],
                                      labels=["Low", "Watch", "Elevated", "High"])
            out = out.sort_values("ChurnProbability", ascending=False)

            b1, b2, b3, b4 = st.columns(4)
            kpi(b1, "Customers scored", f"{len(out):,}")
            kpi(b2, "Predicted to churn", f"{(out['ChurnProbability'] >= 0.5).sum():,}",
                f"{(out['ChurnProbability'] >= 0.5).mean():.0%} of file")
            kpi(b3, "High risk (≥70%)", f"{(out['RiskLevel'] == 'High').sum():,}")
            kpi(b4, "Monthly revenue at risk",
                f"${out.loc[out['ChurnProbability'] >= 0.5, 'MonthlyCharges'].sum():,.0f}")
            st.write("")

            r1, r2 = st.columns([1, 1.6])
            with r1:
                rc = out["RiskLevel"].value_counts().reindex(["Low", "Watch", "Elevated", "High"]).fillna(0)
                fig = go.Figure(go.Bar(x=rc.index, y=rc.values, marker_color=[GOOD, WARN, SERIOUS, CRIT],
                                       marker_cornerradius=4, text=rc.values.astype(int),
                                       textposition="outside", textfont=dict(color=INK),
                                       hovertemplate="%{x}: %{y} customers<extra></extra>"))
                fig.update_yaxes(title="Customers", range=[0, rc.max() * 1.2])
                st.plotly_chart(style(fig, 330, legend=False).update_layout(title="Risk distribution"),
                                width="stretch")
            with r2:
                show = ["customerID"] if "customerID" in out.columns else []
                show += ["ChurnProbability", "RiskLevel", "Contract", "tenure", "MonthlyCharges", "PaymentMethod"]
                st.dataframe(out[show].head(50), width="stretch", height=330,
                             column_config={"ChurnProbability": st.column_config.ProgressColumn(
                                 "Churn probability", format="percent", min_value=0, max_value=1)})
            st.download_button("⬇️ Download scored customers (CSV)", out.to_csv(index=False).encode(),
                               "churn_predictions.csv", "text/csv", type="primary")

st.markdown(f"<div style='text-align:center;color:{INK2};font-size:0.8rem;margin-top:28px'>"
            "Built with scikit-learn · XGBoost · Streamlit — IBM Telco Customer Churn dataset</div>",
            unsafe_allow_html=True)
