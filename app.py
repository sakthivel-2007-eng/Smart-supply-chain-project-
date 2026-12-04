import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from supabase import create_client
from datetime import datetime, timezone
from uuid import uuid4
import io

st.set_page_config(page_title="NEXUS | Cloud Supply Chain Intelligence", page_icon="📦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');
.stApp{background:#f5f7fb;color:#17243b;font-family:'DM Sans',sans-serif}
.block-container{max-width:1450px;padding-top:1.6rem;padding-bottom:2.4rem}
section[data-testid="stSidebar"]{background:#101c32}
section[data-testid="stSidebar"] *{color:#e8eef8}
.brand{font:800 1.25rem Manrope,sans-serif;color:white;padding:8px 0 2px}
.brand-sub{font-size:.7rem;color:#9fb0c8;letter-spacing:.12em;margin-bottom:1.4rem}
.page-title{font:800 2rem Manrope,sans-serif;color:#14213a;letter-spacing:-.04em;margin:0}
.page-sub{color:#718096;margin:.25rem 0 1.2rem}
.metric-card{background:white;border:1px solid #e7edf5;border-radius:15px;padding:16px 18px;min-height:108px}
.metric-label{font-size:.75rem;color:#718096;font-weight:700}
.metric-value{font:800 1.7rem Manrope,sans-serif;color:#17243b;margin-top:6px}
.metric-foot{font-size:.7rem;color:#8996a8;margin-top:3px}
div[data-testid="stDataFrame"]{border:1px solid #e7edf5;border-radius:12px}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:700}
</style>
""", unsafe_allow_html=True)

def get_supabase():
    try:
        url = st.secrets["supabase"]["url"]
        key = st.secrets["supabase"]["service_role_key"]
        if not url or not key:
            return None, "Supabase URL or service role key is empty."
        return create_client(url, key), None
    except Exception:
        return None, "Supabase credentials are not configured. Add them in Streamlit app Secrets."

def metric(label, value, foot):
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-foot">{foot}</div></div>', unsafe_allow_html=True)

def normalize_csv(raw):
    df = raw.copy()
    aliases = {
        "date":"Date", "product":"Product", "product_name":"Product",
        "demand":"Demand", "inventory":"Inventory", "stock":"Inventory",
        "category":"Category", "product_id":"Product_ID",
        "lead_time_days":"Lead_Time_Days", "lead_time":"Lead_Time_Days",
        "supplier":"Supplier", "unit_cost":"Unit_Cost"
    }
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        if key in aliases:
            rename[col] = aliases[key]
    df = df.rename(columns=rename)
    required = {"Date", "Product", "Demand"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Demand"] = pd.to_numeric(df["Demand"], errors="coerce")
    defaults = {
        "Inventory": np.nan, "Lead_Time_Days": np.nan, "Unit_Cost": np.nan,
        "Category": "Uncategorized", "Supplier": "Unassigned", "Product_ID": ""
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default
    for col in ["Inventory", "Lead_Time_Days", "Unit_Cost"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["Product", "Category", "Supplier", "Product_ID"]:
        df[col] = df[col].fillna(defaults.get(col, "")).astype(str)
    df = df.dropna(subset=["Date", "Demand", "Product"])
    df = df[df["Demand"] >= 0].copy()
    if df.empty:
        raise ValueError("No valid rows remain after cleaning.")
    return df

def to_db_records(df, dataset_id, filename):
    rows = []
    for row in df.to_dict(orient="records"):
        rows.append({
            "dataset_id": dataset_id,
            "source_file": filename,
            "record_date": row["Date"].date().isoformat(),
            "product_id": str(row.get("Product_ID", "")),
            "product": str(row["Product"]),
            "category": str(row.get("Category", "Uncategorized")),
            "demand": float(row["Demand"]),
            "inventory": None if pd.isna(row.get("Inventory")) else float(row["Inventory"]),
            "lead_time_days": None if pd.isna(row.get("Lead_Time_Days")) else float(row["Lead_Time_Days"]),
            "supplier": str(row.get("Supplier", "Unassigned")),
            "unit_cost": None if pd.isna(row.get("Unit_Cost")) else float(row["Unit_Cost"])
        })
    return rows

def fetch_datasets(sb):
    res = sb.table("uploaded_datasets").select("*").order("created_at", desc=True).execute()
    return res.data or []

def fetch_records(sb, dataset_id):
    collected = []
    start = 0
    page_size = 1000
    while True:
        res = (sb.table("demand_records").select("*")
               .eq("dataset_id", dataset_id)
               .order("record_date")
               .range(start, start + page_size - 1).execute())
        batch = res.data or []
        collected.extend(batch)
        if len(batch) < page_size:
            break
        start += page_size
    if not collected:
        return pd.DataFrame()
    df = pd.DataFrame(collected).rename(columns={
        "record_date":"Date", "product_id":"Product_ID", "product":"Product",
        "category":"Category", "demand":"Demand", "inventory":"Inventory",
        "lead_time_days":"Lead_Time_Days", "supplier":"Supplier", "unit_cost":"Unit_Cost"
    })
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df

def build_forecast(data, horizon, model_name):
    monthly = data.groupby(pd.Grouper(key="Date", freq="MS"))["Demand"].sum().reset_index().dropna()
    monthly = monthly.sort_values("Date").reset_index(drop=True)
    if len(monthly) < 3:
        raise ValueError("At least 3 months of historical data are required.")
    monthly["t"] = np.arange(len(monthly))
    monthly["sin"] = np.sin(2*np.pi*monthly["Date"].dt.month/12)
    monthly["cos"] = np.cos(2*np.pi*monthly["Date"].dt.month/12)
    X = monthly[["t","sin","cos"]]
    model = (RandomForestRegressor(n_estimators=180, max_depth=5, random_state=42)
             if model_name == "Random Forest" else LinearRegression())
    model.fit(X, monthly["Demand"])
    dates = pd.date_range(monthly["Date"].max()+pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    t = np.arange(len(monthly), len(monthly)+horizon)
    future_X = pd.DataFrame({"t":t, "sin":np.sin(2*np.pi*dates.month/12), "cos":np.cos(2*np.pi*dates.month/12)})
    pred = np.maximum(0, model.predict(future_X))
    forecast = pd.DataFrame({"Date":dates, "Forecast_Demand":np.round(pred).astype(int)})
    mae = None
    if len(monthly) >= 8:
        split = max(5, len(monthly)-4)
        validator = (RandomForestRegressor(n_estimators=180, max_depth=5, random_state=42)
                     if model_name == "Random Forest" else LinearRegression())
        validator.fit(X.iloc[:split], monthly["Demand"].iloc[:split])
        mae = mean_absolute_error(monthly["Demand"].iloc[split:], validator.predict(X.iloc[split:]))
    return monthly, forecast, mae

# ------------------------------------------------------------
# DEMO LOGIN (presentation-only; not production authentication)
# ------------------------------------------------------------
DEMO_ACCOUNTS = {
    "admin": {"password": "admin123", "role": "Admin"},
    "user": {"password": "user123", "role": "Normal User"},
}

if "nexus_logged_in" not in st.session_state:
    st.session_state.nexus_logged_in = False
if "nexus_username" not in st.session_state:
    st.session_state.nexus_username = ""
if "nexus_role" not in st.session_state:
    st.session_state.nexus_role = ""

if not st.session_state.nexus_logged_in:
    st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {background: linear-gradient(135deg,#f4f7fc 0%,#eaf0fa 100%);}
    .login-shell {max-width:520px;margin:5vh auto 0;background:#ffffff;border:1px solid #e5ebf4;
        border-radius:22px;padding:34px 38px;box-shadow:0 18px 55px rgba(20,40,80,.10);}
    .login-brand {font-family:Manrope,sans-serif;font-size:2rem;font-weight:800;color:#14213a;text-align:center;}
    .login-sub {text-align:center;color:#718096;letter-spacing:.13em;font-size:.7rem;margin-bottom:26px;}
    </style>
    <div class="login-shell">
      <div class="login-brand">◇ NEXUS</div>
      <div class="login-sub">SMART SUPPLY CHAIN INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)
    left, center, right = st.columns([1, 1.35, 1])
    with center:
        st.markdown("## Welcome Back")
        st.caption("Sign in to continue to your supply-chain workspace.")
        with st.form("nexus_demo_login", clear_on_submit=False):
            username = st.text_input("Username", placeholder="Enter username")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("LOGIN", type="primary", use_container_width=True)
        if submitted:
            account = DEMO_ACCOUNTS.get(username.strip().lower())
            if account and password == account["password"]:
                st.session_state.nexus_logged_in = True
                st.session_state.nexus_username = username.strip().lower()
                st.session_state.nexus_role = account["role"]
                st.rerun()
            else:
                st.error("Invalid username or password. Please try again.")
        with st.expander("Demo login credentials"):
            st.write("**Admin** — Username: `admin` · Password: `admin123`")
            st.write("**Normal User** — Username: `user` · Password: `user123`")
        st.caption("Demo login for academic presentation only. It is not production-grade security.")
    st.stop()

# Sidebar / connection
with st.sidebar:
    st.markdown('<div class="brand">◈ NEXUS</div><div class="brand-sub">CLOUD SUPPLY CHAIN INTELLIGENCE</div>', unsafe_allow_html=True)
    st.caption(f"Signed in: {st.session_state.nexus_username}")
    st.markdown(f"**Role:** {st.session_state.nexus_role}")
    if st.button("Logout", use_container_width=True):
        st.session_state.nexus_logged_in = False
        st.session_state.nexus_username = ""
        st.session_state.nexus_role = ""
        st.rerun()
    st.markdown("---")
    page = st.radio("WORKSPACE", ["Cloud Data Manager", "Executive Overview", "Demand Forecasting", "Inventory Planning", "Supplier Insights"])
    st.markdown("---")
    st.caption("HOSTED ON STREAMLIT · DATA STORED IN SUPABASE")

sb, connection_error = get_supabase()
st.markdown('<div style="font-size:.7rem;font-weight:800;letter-spacing:.14em;color:#64748b">NEXUS CLOUD PLATFORM</div>', unsafe_allow_html=True)
st.markdown(f'<h1 class="page-title">{page}</h1>', unsafe_allow_html=True)
st.markdown('<p class="page-sub">Persistent cloud storage, demand intelligence and supply-chain analytics.</p>', unsafe_allow_html=True)

if sb is None:
    st.error(connection_error)
    st.info("Complete the Supabase setup in README.md, then add the credentials to Streamlit → App settings → Secrets.")
    st.stop()

# Load cloud datasets
try:
    datasets = fetch_datasets(sb)
except Exception as e:
    st.error(f"Could not read Supabase tables: {e}")
    st.info("Run the SQL setup script supplied in this project ZIP before using the application.")
    st.stop()

# Cloud Data Manager
if page == "Cloud Data Manager":
    st.markdown("### Cloud connection")
    c1,c2,c3 = st.columns(3)
    with c1: metric("HOSTING", "Streamlit", "Application runs in the cloud")
    with c2: metric("DATABASE", "Supabase", "PostgreSQL persistent storage")
    with c3: metric("DATASETS", f"{len(datasets):,}", "Uploaded dataset files")
    st.write("")
    st.markdown("### Upload a supply-chain dataset")
    st.caption("Required columns: Date, Product, Demand. Optional: Product_ID, Category, Inventory, Lead_Time_Days, Supplier, Unit_Cost.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="cloud_csv")
    if uploaded:
        try:
            raw = pd.read_csv(uploaded)
            preview = normalize_csv(raw)
            st.success(f"Validated {len(preview):,} usable rows from {uploaded.name}")
            st.dataframe(preview.head(10), use_container_width=True, hide_index=True)
            if st.button("Save dataset to cloud", type="primary", use_container_width=True):
                dataset_id = str(uuid4())
                filename = uploaded.name
                content = uploaded.getvalue()
                storage_path = f"{dataset_id}/{filename}"
                # Store original uploaded file in private Supabase Storage bucket.
                sb.storage.from_("supply-chain-files").upload(
                    storage_path, content,
                    file_options={"content-type":"text/csv", "upsert":"false"}
                )
                metadata = {
                    "id": dataset_id,
                    "file_name": filename,
                    "storage_path": storage_path,
                    "row_count": int(len(preview)),
                    "created_at": datetime.now(timezone.utc).isoformat()
                }
                sb.table("uploaded_datasets").insert(metadata).execute()
                records = to_db_records(preview, dataset_id, filename)
                for start in range(0, len(records), 500):
                    sb.table("demand_records").insert(records[start:start+500]).execute()
                st.success("Dataset and records saved successfully to Supabase cloud storage and database.")
                st.rerun()
        except Exception as e:
            st.error(f"Upload failed: {e}")
            st.warning("Check that the SQL schema and private storage bucket have been created in Supabase.")
    st.markdown("---")
    st.markdown("### Previously uploaded cloud datasets")
    if datasets:
        display = pd.DataFrame([{
            "File name": d.get("file_name"),
            "Rows": d.get("row_count"),
            "Uploaded at": d.get("created_at"),
            "Dataset ID": d.get("id")
        } for d in datasets])
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.caption("These records persist in Supabase after the browser session ends and after the Streamlit app restarts.")
    else:
        st.info("No datasets uploaded yet. Upload a CSV above to create your first cloud dataset.")
    st.download_button("Download sample CSV template",
        b"Date,Product_ID,Product,Category,Demand,Inventory,Lead_Time_Days,Supplier,Unit_Cost\n2025-01-01,P-1001,Smart Sensor,Electronics,520,600,7,Northstar Components,45.50\n2025-02-01,P-1001,Smart Sensor,Electronics,545,580,7,Northstar Components,45.50\n2025-03-01,P-1001,Smart Sensor,Electronics,560,570,8,Northstar Components,45.50\n",
        file_name="supply_chain_template.csv", mime="text/csv")

# For analytics pages select a cloud dataset and load it.
else:
    if not datasets:
        st.warning("No cloud datasets are available yet. Open Cloud Data Manager and upload a CSV first.")
        st.stop()
    labels = {f"{d.get('file_name')} · {d.get('row_count')} rows · {str(d.get('created_at',''))[:10]}": d.get("id") for d in datasets}
    selected_label = st.selectbox("Select cloud dataset", list(labels.keys()))
    dataset_id = labels[selected_label]
    try:
        df = fetch_records(sb, dataset_id)
    except Exception as e:
        st.error(f"Could not load cloud records: {e}")
        st.stop()
    if df.empty:
        st.warning("This dataset has no records.")
        st.stop()
    products = sorted(df["Product"].astype(str).unique())
    if page == "Executive Overview":
        total = df["Demand"].sum()
        monthly_avg = df.groupby(pd.Grouper(key="Date",freq="MS"))["Demand"].sum().mean()
        latest = df[df["Date"] == df["Date"].max()]["Demand"].sum()
        a,b,c,d = st.columns(4)
        with a: metric("TOTAL DEMAND", f"{total:,.0f}", "Units in selected cloud dataset")
        with b: metric("AVG. MONTHLY DEMAND", f"{monthly_avg:,.0f}", "Units per month")
        with c: metric("LATEST PERIOD", f"{latest:,.0f}", "Most recent month")
        with d: metric("PRODUCTS", f"{df['Product'].nunique():,}", "Unique products")
        left,right = st.columns([1.5,1])
        with left:
            trend = df.groupby(pd.Grouper(key="Date",freq="MS"))["Demand"].sum().reset_index()
            fig = px.area(trend,x="Date",y="Demand",template="plotly_white",title="Monthly demand trend")
            fig.update_traces(line_color="#315efb",fillcolor="rgba(49,94,251,.12)")
            fig.update_layout(height=350,margin=dict(l=5,r=5,t=45,b=5))
            st.plotly_chart(fig,use_container_width=True)
        with right:
            cat = df.groupby("Category",as_index=False)["Demand"].sum()
            fig = px.pie(cat,names="Category",values="Demand",hole=.6,template="plotly_white",title="Demand by category")
            fig.update_layout(height=350,margin=dict(l=5,r=5,t=45,b=5))
            st.plotly_chart(fig,use_container_width=True)
        ranking = df.groupby(["Product","Category"],as_index=False)["Demand"].sum().sort_values("Demand",ascending=False)
        st.markdown("### Product demand ranking")
        st.dataframe(ranking,use_container_width=True,hide_index=True)
    elif page == "Demand Forecasting":
        a,b,c = st.columns(3)
        with a: product = st.selectbox("Product",products)
        with b: horizon = st.selectbox("Forecast horizon",[3,6,9,12],index=1)
        with c: model_name = st.selectbox("Model",["Linear Regression","Random Forest"])
        try:
            hist, forecast, mae = build_forecast(df[df["Product"]==product],horizon,model_name)
            k1,k2,k3=st.columns(3)
            with k1: metric("FORECAST TOTAL",f"{forecast['Forecast_Demand'].sum():,.0f}",f"Next {horizon} months")
            with k2: metric("MONTHLY AVERAGE",f"{forecast['Forecast_Demand'].mean():,.0f}","Predicted units")
            with k3: metric("HOLDOUT MAE","—" if mae is None else f"{mae:,.1f}","Historical validation error")
            chart = px.line(hist,x="Date",y="Demand",markers=True,template="plotly_white",title="Historical demand")
            chart.add_scatter(x=forecast["Date"],y=forecast["Forecast_Demand"],mode="lines+markers",name="Forecast",line=dict(dash="dash",color="#11a99a"))
            chart.update_layout(height=390)
            st.plotly_chart(chart,use_container_width=True)
            st.dataframe(forecast,use_container_width=True,hide_index=True)
            st.download_button("Download forecast CSV",forecast.to_csv(index=False).encode(),"forecast.csv","text/csv")
        except Exception as e:
            st.error(str(e))
    elif page == "Inventory Planning":
        latest = df[df["Date"]==df["Date"].max()].groupby(["Product","Supplier"],as_index=False).agg(
            Inventory=("Inventory","mean"),Demand=("Demand","mean"),Lead_Time_Days=("Lead_Time_Days","mean"))
        latest["Reorder_Point"] = (latest["Demand"]/30)*latest["Lead_Time_Days"]
        latest["Status"] = np.where(latest["Inventory"].isna(),"No inventory data",
            np.where(latest["Inventory"]<latest["Reorder_Point"],"Review reorder","Healthy"))
        latest["Suggested_Replenishment"] = np.where(latest["Inventory"].notna(),
            np.maximum(0,np.ceil(latest["Reorder_Point"]*1.5-latest["Inventory"])),np.nan)
        st.caption("Simplified planning estimate: reorder point = average daily demand × supplier lead time.")
        st.dataframe(latest,use_container_width=True,hide_index=True)
        st.download_button("Download replenishment plan",latest.to_csv(index=False).encode(),"replenishment_plan.csv","text/csv")
    elif page == "Supplier Insights":
        suppliers = df.groupby("Supplier",as_index=False).agg(
            Total_Demand=("Demand","sum"),Avg_Lead_Time=("Lead_Time_Days","mean"),
            Products=("Product","nunique"),Avg_Unit_Cost=("Unit_Cost","mean"))
        left,right=st.columns(2)
        with left:
            fig=px.bar(suppliers,x="Supplier",y="Total_Demand",template="plotly_white",title="Demand by supplier")
            st.plotly_chart(fig,use_container_width=True)
        with right:
            fig=px.bar(suppliers,x="Supplier",y="Avg_Lead_Time",template="plotly_white",title="Average lead time")
            st.plotly_chart(fig,use_container_width=True)
        st.dataframe(suppliers,use_container_width=True,hide_index=True)
        st.download_button("Download supplier summary",suppliers.to_csv(index=False).encode(),"supplier_summary.csv","text/csv")

st.markdown("---")
st.caption("NEXUS Cloud Supply Chain Intelligence · Streamlit hosting + Supabase persistent storage")
