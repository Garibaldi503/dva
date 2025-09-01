# hardware_dashboard_vs_ai.py
# Streamlit demo: Dashboards vs AI Models (Hardware Inventory)
# Python 3.11–ready, single banner (dark-gold lettering on navy), all 5 modules.
# Uses pandas 2.2.x and numpy 1.26.x (see requirements.txt)

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

# ---------------------- Page Config ----------------------
st.set_page_config(page_title="Dashboards vs AI Models — Hardware Inventory", layout="wide")

NAVY = "#0b1f3a"
GOLD = "#b28b00"

# ---------------------- Top Banner (single) ----------------------
st.markdown(
    f"""
    <div style="
        text-align:center;
        border-radius:14px;
        padding:16px;
        margin-bottom:15px;
        background-color:{NAVY};
    ">
        <h1 style="color:{GOLD}; margin:0; font-size:28px; font-weight:700;">
            Dashboards vs AI Models — Hardware Inventory
        </h1>
        <div style="margin-top:8px; font-size:14px; color:white;">
            📧 <b>promotions@realanalytics101.co.za</b> &nbsp; | &nbsp;
            📞 <b>+27 62 678 5710</b> &nbsp; | &nbsp;
            🌐 <a href="https://www.realanalytics101.co.za" target="_blank" style="color:white; text-decoration:none;">
                www.realanalytics101.co.za
            </a>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.caption("Tip: Left = Dashboard (descriptive). Right = AI Model (predictive/prescriptive, what-if).")

# ---------------------- Demo Data ----------------------
np.random.seed(42)
today = pd.Timestamp(datetime.now().date())

sku_base = [
    ("ELEC-EXT-10M", "Electrical", "Cables"),
    ("ELEC-PLUG-3P", "Electrical", "Fittings"),
    ("PWR-DRILL-18V", "Power Tools", "Drills"),
    ("PWR-GRIND-115", "Power Tools", "Grinders"),
    ("FAST-BOLT-M8", "Fasteners", "Bolts"),
    ("FAST-SCREW-WD", "Fasteners", "Screws"),
    ("PLMB-PVC-50", "Plumbing", "Pipes"),
    ("PLMB-TAP-CH", "Plumbing", "Taps"),
    ("PAINT-ACR-5L", "Paint", "Interior"),
    ("PAINT-EXT-20L", "Paint", "Exterior"),
]

def make_txn_data(months: int = 6) -> pd.DataFrame:
    rows = []
    for sku, dept, cat in sku_base:
        base_qty = np.random.randint(30, 160)
        price = np.random.uniform(60, 2500)
        unit_cost = price * np.random.uniform(0.55, 0.8)
        for m in range(months):
            dt = today - pd.offsets.MonthBegin(m)
            season = 1.0 + 0.15 * np.sin((m / 6) * 2 * np.pi)  # mild seasonality
            noise = np.random.normal(1, 0.18)
            qty = max(0, int(base_qty * season * noise))
            rows.append({
                "date": (dt - pd.Timedelta(days=np.random.randint(0, 28))).date(),
                "sku": sku,
                "department": dept,
                "category": cat,
                "quantity": qty,
                "price": round(price, 2),
                "unit_cost": round(unit_cost, 2),
            })
    df = pd.DataFrame(rows)
    df["revenue"] = df["quantity"] * df["price"]
    df["gross_profit"] = df["quantity"] * (df["price"] - df["unit_cost"])
    return df

txns = make_txn_data()

current_soh = (
    txns.groupby(["sku", "department", "category"], as_index=False)
        .agg(units_sold_6m=("quantity", "sum"),
             unit_cost=("unit_cost", "mean"),
             price=("price", "mean"))
)
current_soh["stock_on_hand"] = (
    current_soh["units_sold_6m"] / 6 * np.random.uniform(0.8, 3.0, len(current_soh))
).round().astype(int)
current_soh["inventory_value"] = (current_soh["stock_on_hand"] * current_soh["unit_cost"]).round(2)

# ---------------------- Helper Functions ----------------------
def abc_class_by_value(df: pd.DataFrame, a_cut: float = 0.8, b_cut: float = 0.95) -> pd.DataFrame:
    g = df.groupby("sku", as_index=False).agg(revenue=("revenue", "sum"))
    g = g.sort_values("revenue", ascending=False)
    total = max(g["revenue"].sum(), 1e-9)
    g["cum_pct"] = g["revenue"].cumsum() / total
    g["ABC"] = g["cum_pct"].apply(lambda x: "A" if x <= a_cut else "B" if x <= b_cut else "C")
    return g[["sku", "ABC", "cum_pct", "revenue"]]

def xyz_by_cv(df: pd.DataFrame) -> pd.DataFrame:
    df2 = df.copy()
    df2["month"] = pd.to_datetime(df2["date"]).dt.to_period("M").dt.to_timestamp()
    m = df2.groupby(["sku", "month"], as_index=False).agg(quantity=("quantity", "sum"))
    stats = m.groupby("sku", as_index=False).agg(mean=("quantity", "mean"), std=("quantity", "std"))
    stats["cv"] = stats["std"] / stats["mean"].replace(0, np.nan)
    stats["XYZ"] = stats["cv"].apply(lambda x: "Z" if pd.isna(x) or x > 1 else "Y" if x > 0.5 else "X")
    return stats[["sku", "XYZ", "cv"]]

def reorder_point(mean_daily: float, std_daily: float, lead_time_days: int, z: float = 1.65) -> float:
    mu_L = mean_daily * lead_time_days
    sigma_L = std_daily * np.sqrt(max(1, lead_time_days))
    return mu_L + z * sigma_L

def elasticity_projection(p0: float, q0: float, price_change_pct: float, b: float = -1.2):
    p1 = p0 * (1 + price_change_pct / 100)
    q1 = q0 * (p1 / p0) ** b
    rev0 = p0 * q0
    rev1 = p1 * q1
    gp0 = rev0 * 0.28
    gp1 = rev1 * 0.28
    return p1, q1, rev0, rev1, gp0, gp1

def dead_stock_plan(df: pd.DataFrame, holding_rate: float = 0.18, top_n: int = 10, discount_pct: int = 15) -> pd.DataFrame:
    ranked = current_soh.copy()
    sales6 = df.groupby("sku", as_index=False).agg(sold_6m=("quantity", "sum"))
    ranked = ranked.merge(sales6, on="sku", how="left").fillna({"sold_6m": 0})
    denom = (ranked["units_sold_6m"] / 6).replace(0, np.nan)
    ranked["months_cover"] = (ranked["stock_on_hand"] / denom).clip(lower=0, upper=24).fillna(24)
    slow = ranked.sort_values(["months_cover", "inventory_value"], ascending=[False, False]).head(top_n)
    slow["holding_cost_annual"] = slow["inventory_value"] * holding_rate
    slow["clearance_revenue"] = slow["stock_on_hand"] * slow["price"] * (1 - discount_pct / 100)
    return slow[["sku", "department", "category", "stock_on_hand", "inventory_value", "months_cover", "holding_cost_annual", "clearance_revenue"]]

def white_space_suggest(df: pd.DataFrame, peer_penetration_target: float = 0.7) -> pd.DataFrame:
    by_cat = df.groupby("category", as_index=False).agg(quantity=("quantity", "sum"), revenue=("revenue", "sum"))
    total_qty = max(by_cat["quantity"].sum(), 1e-9)
    by_cat["share_qty"] = by_cat["quantity"] / total_qty
    n = max(len(by_cat), 1)
    thresh = (1.0 / n) * peer_penetration_target
    by_cat["white_space_flag"] = (by_cat["share_qty"] < thresh)
    return by_cat.sort_values(["white_space_flag", "share_qty"], ascending=[False, True])

# ---------------------- Global Filters ----------------------
left, right = st.columns([1.2, 1])
with left:
    dept = st.selectbox("Filter by Department", ["All"] + sorted(txns["department"].unique().tolist()))
with right:
    category = st.selectbox("Filter by Category", ["All"] + sorted(txns["category"].unique().tolist()))

work = txns.copy()
if dept != "All":
    work = work[work["department"] == dept]
if category != "All":
    work = work[work["category"] == category]

# ---------------------- Tabs ----------------------
tabs = st.tabs([
    "1) Dead Stock Capital Lock",
    "2) ABC / XYZ Analysis",
    "3) Stock Turnover & ROP",
    "4) Price Elasticity Simulation",
    "5) White-Space Opportunities",
])

# ---- 1) Dead Stock ----
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Dashboard: What you see")
        view = current_soh.copy()
        if dept != "All": view = view[view["department"] == dept]
        if category != "All": view = view[view["category"] == category]
        st.metric("Total Inventory Value (SOH)", f"R {view['inventory_value'].sum():,.0f}")
        st.dataframe(view[["sku", "department", "category", "stock_on_hand", "inventory_value"]]
                     .sort_values("inventory_value", ascending=False))
    with c2:
        st.subheader("AI Model: What to do next")
        holding_rate = st.slider("Annual holding cost rate (%)", 8, 30, 18, 1)
        discount_pct = st.slider("Clearance discount (%)", 5, 40, 15, 1)
        plan = dead_stock_plan(work, holding_rate=holding_rate / 100, top_n=8, discount_pct=discount_pct)
        st.dataframe(plan)
        st.info(
            f"Clear SKUs at {discount_pct}% discount → Recover R {plan['clearance_revenue'].sum():,.0f} "
            f"vs Holding Cost R {plan['holding_cost_annual'].sum():,.0f}/yr"
        )

# ---- 2) ABC/XYZ ----
with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Dashboard: Static classes")
        static = abc_class_by_value(work)
        st.dataframe(static.sort_values("revenue", ascending=False).head(12))
    with c2:
        st.subheader("AI Model: Dynamic classes")
        a_cut = st.slider("A threshold", 0.6, 0.9, 0.8, 0.01)
        b_cut = st.slider("B threshold", 0.9, 0.99, 0.95, 0.01)
        dynamic_abc = abc_class_by_value(work, a_cut, b_cut)
        xyz = xyz_by_cv(work)
        combo = dynamic_abc.merge(xyz, on="sku", how="left")
        combo["AXYZ"] = combo["ABC"].fillna("?") + combo["XYZ"].fillna("?")
        st.dataframe(combo.sort_values("revenue", ascending=False).head(12))

# ---- 3) Stock Turnover & ROP ----
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Dashboard: Stock Turnover")
        sales = work.groupby("sku", as_index=False).agg(quantity=("quantity", "sum"))
        inv = current_soh[["sku", "stock_on_hand", "unit_cost", "price"]]
        k = sales.merge(inv, on="sku", how="left")
        k["avg_monthly_demand"] = k["quantity"] / 6
        k["inventory_value"] = k["stock_on_hand"] * k["unit_cost"]
        k["stock_turn_per_year"] = (k["avg_monthly_demand"] * 12) / (k["stock_on_hand"] + 1e-6)
        st.dataframe(k[["sku", "avg_monthly_demand", "stock_on_hand", "stock_turn_per_year", "inventory_value"]]
                     .sort_values("stock_turn_per_year", ascending=False).head(12))
    with c2:
        st.subheader("AI Model: Reorder Point (ROP)")
        z = st.select_slider("Service level (z)", [0.84, 1.28, 1.44, 1.65, 1.96, 2.05], 1.65)
        lead = st.slider("Lead time (days)", 3, 45, 14, 1)
        tmp = work.copy()
        tmp["date"] = pd.to_datetime(tmp["date"])
        tmp["day"] = tmp["date"].dt.floor("D")
        daily = tmp.groupby(["sku", "day"], as_index=False).agg(quantity=("quantity", "sum"))
        stats = daily.groupby("sku", as_index=False).agg(mean_daily=("quantity", "mean"),
                                                        std_daily=("quantity", "std"))
        stats["ROP"] = stats.apply(
            lambda r: reorder_point(r["mean_daily"], 0 if pd.isna(r["std_daily"]) else r["std_daily"], lead, z),
            axis=1
        )
        stats = stats.merge(current_soh[["sku", "stock_on_hand"]], on="sku", how="left")
        stats["Action"] = np.where(stats["stock_on_hand"] < stats["ROP"], "Reorder", "OK")
        st.dataframe(stats.sort_values(["Action", "ROP"], ascending=[True, False]).head(20))

# ---- 4) Price Elasticity ----
with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Dashboard: Price vs Units")
        sku_sel = st.selectbox("SKU", sorted(work["sku"].unique()))
        hist = work[work["sku"] == sku_sel].groupby("date", as_index=False)[["quantity", "price", "revenue"]].sum()
        st.dataframe(hist.sort_values("date"))
    with c2:
        st.subheader("AI Model: Price What-if")
        base = work[work["sku"] == sku_sel].groupby("sku", as_index=False).agg(q=("quantity", "sum"),
                                                                               p=("price", "mean"))
        q0 = max(1, int(base["q"].iloc[0] / 6))  # monthly baseline
        p0 = float(base["p"].iloc[0])
        change = st.slider("Price change (%)", -30, 30, 5)
        b = st.slider("Elasticity (b)", -2.5, -0.1, -1.2, 0.1)
        p1, q1, rev0, rev1, gp0, gp1 = elasticity_projection(p0, q0, change, b)
        st.metric("Current Price", f"R {p0:,.2f}")
        st.metric("New Price", f"R {p1:,.2f}")
        st.metric("Revenue: Now → New", f"R {rev0:,.0f} → R {rev1:,.0f}")
        st.metric("GP: Now → New", f"R {gp0:,.0f} → R {gp1:,.0f}")

# ---- 5) White Space ----
with tabs[4]:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Dashboard: Category penetration")
        pen = work.groupby("category", as_index=False)[["quantity", "revenue"]].sum().sort_values("quantity",
                                                                                                   ascending=False)
        st.dataframe(pen)
    with c2:
        st.subheader("AI Model: White-space finder")
        target = st.slider("Peer penetration target", 0.4, 1.0, 0.7, 0.05)
        ws = white_space_suggest(work, target)
        st.dataframe(ws)

# ---------------------- Footer ----------------------
st.markdown(
    f"""
    <hr style="margin-top:20px;"/>
    <div style="text-align:center; font-size:13px; color:#333;">
        © {datetime.now().year} Real Analytics 101 &nbsp; | &nbsp;
        📧 promotions@realanalytics101.co.za &nbsp; | &nbsp;
        📞 +27 62 678 5710 &nbsp; | &nbsp;
        🌐 <a href="https://www.realanalytics101.co.za" target="_blank" style="color:#333; text-decoration:none;">
            www.realanalytics101.co.za
        </a>
    </div>
    """,
    unsafe_allow_html=True
)
