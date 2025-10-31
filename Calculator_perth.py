import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Optional

# =============================
# Defaults copied from Sydney logic (same values)
# =============================
PRODUCTIVITY_RATES = {
    "General": 250,     # sqm/hour
    "Toilet": 50,
    "Kitchen": 100,
    "Gaming": 200,
    "Office": 300,
    "External": 500,
    "Premium": 150,
    "Conference": 280,
    "Retail": 220,
}

SERVICE_LEVELS = {  # package service standards
    "Basic": 0.8,
    "Standard": 1.0,
    "Premium": 1.2,
    "Luxury": 1.5,
}

COMPLEXITY_FACTORS = {
    "Low": 0.9,
    "Medium": 1.0,
    "High": 1.15,
    "Very High": 1.3,
}

# Sydney Advanced defaults (fixture densities)
SYD_DEFAULT_FIXTURE_DENSITY = {
    "toilet_fixtures_per_100sqm": 10,   # toilets+urinals+sinks
    "gaming_machines_per_100sqm": 7,
    "desks_per_100sqm": 4,
}

# =============================
# Perth-specific extension: Clean Type handling
# =============================
# If the dataset separates frequencies for Detailed & Maintenance, we compute both and sum.
# If there is one frequency plus a CleanType column with values {Detailed, Maintenance}, we
# apply multipliers per clean type.
DEFAULT_CLEANTYPE_MULTIPLIERS = {
    "Detailed": 1.25,      # +25% time vs base pass (thorough task list)
    "Maintenance": 1.00,   # Same as Melbourne "normal" (no peak/non-peak boost)
}

SPECIAL_CONDITION_MULTIPLIERS = {
    "high_traffic": 1.15,
    "food_service": 1.20,
    "medical_grade": 1.30,
    "automated_equipment": 0.80,
    "difficult_access": 1.10,
    "green_cleaning": 1.05,
}

# =============================
# Helper functions
# =============================

def classify_area_type(location: str, package: str) -> str:
    loc = str(location or "").lower()
    pkg = str(package or "").lower()

    if any(w in loc for w in ["toilet", "washroom", "restroom", "bathroom", "wc"]):
        return "Toilet"
    if any(w in loc for w in ["kitchen", "food", "cafeteria", "restaurant"]):
        return "Kitchen"
    if ("gaming" in pkg) or any(w in loc for w in ["gaming", "casino", "slot"]):
        return "Gaming"
    if any(w in loc for w in ["office", "admin", "meeting"]):
        return "Office"
    if ("external" in pkg) or any(w in loc for w in ["parking", "loading", "outdoor"]):
        return "External"
    if ("towers" in pkg) or any(w in loc for w in ["vip", "premium", "suite"]):
        return "Premium"
    if any(w in loc for w in ["conference", "event", "exhibition"]):
        return "Conference"
    if any(w in loc for w in ["retail", "shop", "store"]):
        return "Retail"
    return "General"


def frequency_adjusted_rate(base_rate: float, freq_per_week: float) -> float:
    # same frequency efficiency curve as Sydney/Melbourne
    if freq_per_week >= 35:      # 5+ times daily
        return base_rate * 1.20
    if freq_per_week >= 21:      # 3+ times daily
        return base_rate * 1.15
    if freq_per_week >= 14:      # 2+ times daily
        return base_rate * 1.10
    if freq_per_week >= 7:       # daily
        return base_rate * 1.05
    if freq_per_week <= 2:       # <= twice weekly
        return base_rate * 0.85
    return base_rate


def area_hours_per_clean(sqm: float, area_type: str, freq: float, apply_freq_efficiency: bool = True) -> float:
    base_rate = PRODUCTIVITY_RATES.get(area_type, PRODUCTIVITY_RATES["General"])  # sqm/hour
    adj_rate = frequency_adjusted_rate(base_rate, freq) if apply_freq_efficiency else base_rate
    return (sqm / adj_rate) if adj_rate > 0 else 0.0


def add_item_time(area_type: str, sqm: float, advanced: Dict) -> float:
    """Return extra hours per clean from item counts (hybrid model used in Sydney)."""
    hours = 0.0
    if area_type == "Toilet" and "toilet_fixtures_per_100sqm" in advanced:
        fixtures = (sqm / 100.0) * float(advanced["toilet_fixtures_per_100sqm"])
        # Weighted average time per fixture (min): 60% cubicle(5) + 20% urinal(3) + 20% sink(2)
        minutes = fixtures * (0.6 * 5 + 0.2 * 3 + 0.2 * 2)
        hours += minutes / 60.0
    elif area_type == "Gaming" and "gaming_machines_per_100sqm" in advanced:
        machines = (sqm / 100.0) * float(advanced["gaming_machines_per_100sqm"])
        minutes_per_machine = 5
        hours += (machines * minutes_per_machine) / 60.0
    elif area_type == "Office" and "desks_per_100sqm" in advanced:
        desks = (sqm / 100.0) * float(advanced["desks_per_100sqm"])
        minutes_per_desk = 3
        hours += (desks * minutes_per_desk) / 60.0

    if hours > 0:
        # Blend: 40% area-time + 60% item-time for more realism (Sydney logic)
        return hours
    return 0.0


def apply_advanced_multipliers(df: pd.DataFrame, advanced: Dict) -> pd.DataFrame:
    out = df.copy()

    # Package Service Levels
    pkg_levels: Dict[str, str] = advanced.get("package_service_levels", {})
    if pkg_levels:
        for pkg, level in pkg_levels.items():
            mult = SERVICE_LEVELS.get(level, 1.0)
            out.loc[out["package"] == pkg, "hours_per_clean"] *= mult

    # Package Complexity
    pkg_complex: Dict[str, str] = advanced.get("package_complexity", {})
    if pkg_complex:
        for pkg, cx in pkg_complex.items():
            mult = COMPLEXITY_FACTORS.get(cx, 1.0)
            out.loc[out["package"] == pkg, "hours_per_clean"] *= mult

    # Special Conditions (global, toggles)
    specials: Dict[str, bool] = advanced.get("special_conditions", {})
    if specials:
        total_mult = 1.0
        for key, on in specials.items():
            if on:
                total_mult *= SPECIAL_CONDITION_MULTIPLIERS.get(key, 1.0)
        out["hours_per_clean"] *= total_mult

    return out


def compute_weekly_hours(
    sqm: float,
    area_type: str,
    freq: float,
    clean_type: Optional[str],
    cleantype_multipliers: Dict[str, float],
    advanced: Optional[Dict] = None,
    apply_freq_efficiency: bool = True,
) -> float:
    # Base area time
    hours = area_hours_per_clean(sqm, area_type, freq, apply_freq_efficiency=apply_freq_efficiency)

    # Item time (advanced hybrid) – we compute then blend as 60% item + 40% area
    if advanced:
        item_hours = add_item_time(area_type, sqm, advanced)
        if item_hours > 0:
            hours = hours * 0.4 + item_hours * 0.6

    # Clean type multiplier (Detailed/Maintenance)
    if clean_type:
        hours *= cleantype_multipliers.get(clean_type, 1.0)

    return hours * freq  # weekly


# =============================
# Streamlit App
# =============================
st.set_page_config(page_title="Crown Perth FTE Calculator", layout="wide")
st.title("🦢 Crown Perth – FTE Calculator (Sydney logic + Clean Type)")
st.caption("Standard & Advanced modes. Adds Detailed vs Maintenance clean for Perth data.")

# -----------------------------
# Sidebar – Inputs
# -----------------------------
with st.sidebar:
    st.header("📥 Upload Perth Scope")
    uploaded = st.file_uploader(
        "Upload crown_perth.csv",
        type=["csv"],
        help="Perth scope CSV. Flexible columns supported (see 'Expected Columns' below).",
    )

    st.divider()
    st.subheader("⚙️ Core Parameters")
    productivity_modifier = st.slider("Productivity Adjustment", 0.7, 1.3, 1.0, 0.05,
                                      help="Site factor applied to hours per clean (1.0 = Sydney default)")
    weekly_hours_std = st.number_input("Standard Weekly Hours", 35, 45, 40)
    efficiency = st.slider("Efficiency Factor", 0.70, 0.95, 0.85, 0.05,
                           help="Accounts for breaks, travel time, toolbox talks, etc.")

    st.divider()
    st.subheader("🧽 Clean Type Multipliers (Perth)")
    colA, colB = st.columns(2)
    with colA:
        mult_detailed = st.number_input("Detailed Multiplier", min_value=0.5, max_value=2.0,
                                        value=DEFAULT_CLEANTYPE_MULTIPLIERS["Detailed"], step=0.05)
    with colB:
        mult_maint = st.number_input("Maintenance Multiplier", min_value=0.5, max_value=2.0,
                                     value=DEFAULT_CLEANTYPE_MULTIPLIERS["Maintenance"], step=0.05)
    cleantype_multipliers = {"Detailed": mult_detailed, "Maintenance": mult_maint}

    st.divider()
    st.subheader("💸 Budget Settings")
    hourly_wage = st.number_input("Hourly Wage (AUD)", 20.0, 40.0, 25.0, 0.5)
    include_benefits = st.checkbox("Include Benefits & Overhead (30%)", True)
    num_robots = st.number_input("Number of Cleaning Robots", 0, 50, 0)
    smart_facility = st.checkbox("Smart Facility Systems (50k/yr)", False)
    operational_pattern = st.selectbox("Operational Pattern", ["24/7", "16 hours", "8 hours"]) 

# -----------------------------
# Load + Normalize Data
# -----------------------------
@st.cache_data(show_spinner=False)
def load_perth_csv(file) -> pd.DataFrame:
    encodings = ['utf-8-sig', 'latin1', 'utf-16', 'cp1252']

    for encoding in encodings:
        try:
            file.seek(0)  # Reset file pointer to the start
            df = pd.read_csv(file, sep=None, engine="python", encoding=encoding)
            break  # If successful, exit the loop
        except UnicodeDecodeError:
            continue
        except Exception as e:
            file.seek(0)
            try:
                df = pd.read_table(file, encoding=encoding)
                break
            except Exception:
                continue
    else:
        # If all encodings fail
        st.error("Failed to read the file with common encodings. Please check the file format.")
        return pd.DataFrame()

    original_cols = df.columns.tolist()

    # Normalize headers
    df.columns = (
        df.columns.astype(str)
        .str.replace("\u00A0", " ")             # non-breaking space
        .str.strip()
        .str.replace(r"\r\n|\r|\n", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)   # collapse multi-spaces
        .str.lower()
    )

    # Explicit Perth mapping (tolerant of the “Standard” suffix)
    mapping = {}
    for c in df.columns:
        cl = c
        if "building" in cl:
            mapping[c] = "building"
        elif "package" in cl:
            mapping[c] = "package"
        elif any(k in cl for k in ["location", "area", "room"]):
            mapping[c] = "location"
        elif any(k in cl for k in ["sqm", "m2"]):
            mapping[c] = "sqm"
        elif "minimum standards reference" in cl:
            mapping[c] = "min_standards_ref"
        elif ("detailed" in cl and "frequency" in cl):
            mapping[c] = "freq_detailed"
        elif ("maintenance" in cl and "frequency" in cl):
            mapping[c] = "freq_maintenance"
        elif cl in {"frequency", "frequency_per_week"} or ("freq" in cl and "week" in cl):
            mapping[c] = "frequency_per_week"

    df = df.rename(columns=mapping)

    # Required (Perth has no 'level')
    required = ["package", "building", "location", "sqm"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: {missing}")
        st.info(f"Uploaded columns: {original_cols}")
        return pd.DataFrame()

    # Clean SQM (handle '-', '—', '_' and blanks)
    if "sqm" in df.columns:
        df["sqm"] = df["sqm"].replace({"-": np.nan, "—": np.nan, "_": np.nan, "": np.nan, " ": np.nan})

    # Coerce numerics
    for col in ["sqm", "frequency_per_week", "freq_detailed", "freq_maintenance"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # If no freq columns recognized, try auto-detect; else fall back to zeros
    if not ("frequency_per_week" in df.columns or ("freq_detailed" in df.columns and "freq_maintenance" in df.columns)):
        freq_like = [c for c in df.columns if "frequency" in c]
        for c in freq_like:
            if "detailed" in c and "freq_detailed" not in df.columns:
                df = df.rename(columns={c: "freq_detailed"})
            elif "maintenance" in c and "freq_maintenance" not in df.columns:
                df = df.rename(columns={c: "freq_maintenance"})
        if not ("frequency_per_week" in df.columns or ("freq_detailed" in df.columns and "freq_maintenance" in df.columns)):
            df["freq_detailed"] = 0.0
            df["freq_maintenance"] = 0.0
            st.warning("No frequency columns detected. Created zeroed 'freq_detailed' and 'freq_maintenance'. Please verify your CSV headers.")

    # Drop invalid areas
    df = df[pd.to_numeric(df["sqm"], errors="coerce").fillna(0) > 0].copy()

    # Area type
    df["area_type"] = df.apply(lambda r: classify_area_type(r.get("location", ""), r.get("package", "")), axis=1)

    # Debug: show what the app sees
    st.caption(f"Mapped columns: {list(df.columns)}")
    return df


def calc_budget(total_fte: float, hourly_wage: float, include_benefits: bool,
                num_robots: int, smart_facility: bool) -> Dict[str, float]:
    annual_hours = 52 * 38
    base_salary = total_fte * hourly_wage * annual_hours
    labor = base_salary * (1.3 if include_benefits else 1.0)
    supplies = labor * 0.15
    robots = num_robots * 35000
    smart = 50000 if smart_facility else 0
    mgmt = labor * 0.10
    total = labor + supplies + robots + smart + mgmt
    return {
        "labor": labor,
        "supplies": supplies,
        "robots": robots,
        "smart": smart,
        "management": mgmt,
        "total": total,
    }


def generate_shifts(total_fte: float, pattern: str) -> Dict[str, float]:
    if pattern == "24/7":
        return {
            "Morning (6–14)": round(total_fte * 0.40, 1),
            "Afternoon (14–22)": round(total_fte * 0.35, 1),
            "Night (22–06)": round(total_fte * 0.25, 1),
        }
    if pattern == "16 hours":
        return {
            "Day (6–14)": round(total_fte * 0.55, 1),
            "Evening (14–22)": round(total_fte * 0.45, 1),
        }
    return {"Day (8–16)": round(total_fte, 1)}


# -----------------------------
# UI Tabs
# -----------------------------
if uploaded is None:
    st.info("👈 Upload crown_perth.csv to begin.")
    with st.expander("Expected Columns (Perth)"):
        st.markdown(
            """
            **Required:** `Package`, `Building`, `Location`, `SQM`  
            **Preferred Perth fields:**  
            - `Detailed Clean Frequency (# per week)Standard` → `freq_detailed`  
            - `Maintenance Clean Frequency (# per week) Standard` → `freq_maintenance`  
            **Alternative (if only one frequency provided):** `frequency_per_week`  
            **Optional:** `Minimum Standards Reference` (→ `min_standards_ref`), `clean_type` (`Detailed`/`Maintenance`)
            """
        )

else:
    df = load_perth_csv(uploaded)
    if df.empty:
        st.stop()

    # Tabs: Standard vs Advanced (Sydney parity)
    tab_std, tab_adv = st.tabs(["📊 Standard Calculation", "🎯 Advanced Mode"]) 

    # -------------------------
    # STANDARD
    # -------------------------
    with tab_std:
        st.caption("Area-based only (Sydney defaults). Maintenance uses base productivity (no frequency efficiency; same as Melbourne normal).")
        if st.button("🧮 Calculate Standard FTE", type="primary"):
            calc = df.copy()

            # Determine which frequency setup is present
            has_split = {"freq_detailed", "freq_maintenance"}.issubset(set(calc.columns))

            # Compute hours per clean
            if has_split:
                # compute detailed & maintenance separately (with respective multipliers)
                calc["weekly_hours"] = calc.apply(
                    lambda r: (
                        compute_weekly_hours(r.sqm, r.area_type, r.freq_detailed, "Detailed", cleantype_multipliers, None, apply_freq_efficiency=True)
                        + compute_weekly_hours(r.sqm, r.area_type, r.freq_maintenance, "Maintenance", cleantype_multipliers, None, apply_freq_efficiency=False)
                    ),
                    axis=1,
                )

            else:
                if "frequency_per_week" not in calc.columns:
                    st.error("No frequency column found. Provide frequency_per_week or freq_detailed & freq_maintenance.")
                    st.stop()

                # Per-row: if Maintenance, do NOT apply frequency efficiency
                def _hours_per_clean_row(r):
                    apply_eff = True
                    ct = str(r.get("clean_type", "")).strip().lower()
                    if ct.startswith("maint"):
                        apply_eff = False
                    return area_hours_per_clean(r.sqm, r.area_type, r.frequency_per_week, apply_freq_efficiency=apply_eff)

                calc["hours_per_clean"] = calc.apply(_hours_per_clean_row, axis=1)
                # Standard mode: no Advanced item-time blending
                if "clean_type" in calc.columns:
                    calc["clean_type"] = calc["clean_type"].astype(str)
                    calc["hours_per_clean"] *= calc["clean_type"].map(cleantype_multipliers).fillna(1.0)

                calc["weekly_hours"] = calc["hours_per_clean"] * calc["frequency_per_week"]

            # Productivity mod
            calc["weekly_hours"] *= productivity_modifier


            calc["fte_required"] = calc["weekly_hours"] / (weekly_hours_std * efficiency)
            st.session_state.perth_std = calc

        if "perth_std" in st.session_state:
            res = st.session_state.perth_std
                # ===== Inner tabs (Standard) =====
            t_sum, t_pkg, t_bldg, t_area, t_budget = st.tabs(
                ["Summary", "Package Analysis", "Building Analysis", "Area Type Analysis", "Budget"]
            )

            # ---------- Summary ----------
            with t_sum:
                c1, c2, c3, c4 = st.columns(4)
                total_fte   = res["fte_required"].sum()
                total_areas = len(res)
                total_sqm   = res["sqm"].sum()
                avg_freq = (
                    res.get("frequency_per_week", pd.Series(dtype=float)).replace(0, np.nan).mean()
                    if "frequency_per_week" in res.columns else
                    (res.get("freq_detailed", 0) + res.get("freq_maintenance", 0)).replace(0, np.nan).mean()
                )
                c1.metric("Total FTE", f"{total_fte:.1f}")
                c2.metric("Total Areas", f"{total_areas:,}")
                c3.metric("Total Area (SQM)", f"{total_sqm:,.0f}")
                c4.metric("Avg Freq/Week", f"{(avg_freq or 0):.1f}")

                # Shift recommendations
                st.subheader("👥 Shift Recommendations")
                shifts = generate_shifts(total_fte, operational_pattern)
                cols = st.columns(len(shifts))
                for (label, val), col in zip(shifts.items(), cols):
                    col.metric(label, f"{val:.1f} FTE")

                # Top 10 areas by FTE
                st.subheader("🔝 Top 10 Areas by FTE")
                top = res.nlargest(10, "fte_required")[
                    ["location", "package", "area_type", "sqm", "frequency_per_week", "fte_required"]
                    if "frequency_per_week" in res.columns else
                    ["location", "package", "area_type", "sqm", "fte_required"]
                ].rename(columns={
                    "location": "Location",
                    "package": "Package",
                    "area_type": "Area Type",
                    "sqm": "SQM",
                    "frequency_per_week": "Frequency/Week",
                    "fte_required": "FTE Required",
                })
                if "Frequency/Week" in top.columns:
                    top["Frequency/Week"] = top["Frequency/Week"].round(1)
                top["SQM"] = top["SQM"].round(0).astype(int)
                top["FTE Required"] = top["FTE Required"].round(2)
                st.dataframe(top, use_container_width=True, hide_index=True)

            # ---------- Package Analysis ----------
            with t_pkg:
                st.subheader("📦 Package Summary")
                pkg = res.groupby("package").agg(
                    Total_FTE=("fte_required", "sum"),
                    Total_SQM=("sqm", "sum"),
                    Areas=("location", "count"),
                    Weekly_Hours=("weekly_hours", "sum"),
                ).sort_values("Total_FTE", ascending=False)
                st.dataframe(pkg, use_container_width=True)

                col1, col2 = st.columns(2)
                with col1:
                    fig = go.Figure(data=[go.Pie(labels=pkg.index, values=pkg["Total_FTE"], hole=0.3)])
                    fig.update_layout(title="FTE by Package", height=380)
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    fig_bar = px.bar(pkg.reset_index(), x="package", y="Areas",
                                     title="Number of Areas by Package",
                                     color="Total_FTE", color_continuous_scale="Blues")
                    fig_bar.update_layout(height=380)
                    st.plotly_chart(fig_bar, use_container_width=True)

            # ---------- Building Analysis ----------
            with t_bldg:
                st.subheader("🏢 Building Analysis")
                bldg = res.groupby("building").agg(
                    Total_FTE=("fte_required", "sum"),
                    Total_SQM=("sqm", "sum"),
                    Areas=("location", "count"),
                    Weekly_Hours=("weekly_hours", "sum"),
                ).sort_values("Total_FTE", ascending=False)
                st.dataframe(bldg, use_container_width=True)
                fig_b = px.bar(bldg.reset_index(), x="building", y="Total_FTE",
                               title="FTE Distribution by Building", color="Total_FTE",
                               color_continuous_scale="Viridis", text="Total_FTE")
                fig_b.update_traces(texttemplate='%{text:.1f}', textposition='outside')
                fig_b.update_layout(height=500)
                st.plotly_chart(fig_b, use_container_width=True)

            # ---------- Area Type Analysis ----------
            with t_area:
                st.subheader("🏷️ Area Type Analysis")
                types = res.groupby("area_type").agg(
                    Total_FTE=("fte_required","sum"),
                    Total_SQM=("sqm","sum"),
                    Areas=("location","count"),
                    Weekly_Hours=("weekly_hours","sum"),
                ).sort_values("Total_FTE", ascending=False)
                st.dataframe(types, use_container_width=True)

                # Show base productivity table (for transparency; no advanced params in Standard)
                st.markdown("**Base Productivity Rates (sqm/hour)**")
                base_df = pd.DataFrame.from_dict(PRODUCTIVITY_RATES, orient="index", columns=["SQM/Hour"])
                st.dataframe(base_df, use_container_width=True)

                fig_t = px.treemap(types.reset_index(), path=["area_type"], values="Total_FTE",
                                   title="FTE Distribution by Area Type", color="Total_FTE",
                                   color_continuous_scale="RdYlGn_r")
                fig_t.update_layout(height=500)
                st.plotly_chart(fig_t, use_container_width=True)

            # ---------- Budget ----------
            with t_budget:
                st.subheader("💰 Budget Analysis")
                budget = calc_budget(total_fte, hourly_wage, include_benefits, num_robots, smart_facility)
                b1, b2, b3 = st.columns(3)
                b1.metric("Total Annual Budget", f"${budget['total']:,.0f}")
                b2.metric("Labor Cost", f"${budget['labor']:,.0f}")
                cpfte = budget['labor'] / total_fte if total_fte > 0 else 0
                b3.metric("Cost per FTE", f"${cpfte:,.0f}")

                # Breakdown
                st.subheader("Budget Breakdown")
                budget_df = pd.DataFrame({
                    "Category": ["Labor", "Supplies", "Robots", "Smart Systems", "Management"],
                    "Annual Cost": [budget["labor"], budget["supplies"], budget["robots"], budget["smart"], budget["management"]],
                })
                budget_df["Percentage"] = (budget_df["Annual Cost"] / budget["total"] * 100).round(1)

                cL, cR = st.columns([2, 1])
                with cL:
                    bf = px.bar(budget_df, x="Category", y="Annual Cost",
                                title="Annual Budget by Category", text="Annual Cost",
                                color="Annual Cost", color_continuous_scale="RdYlGn_r")
                    bf.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
                    bf.update_layout(height=400)
                    st.plotly_chart(bf, use_container_width=True)
                with cR:
                    st.dataframe(budget_df.style.format({'Annual Cost': '${:,.0f}', 'Percentage': '{:.1f}%'}),
                                 use_container_width=True, hide_index=True)

                # 5-year projection (3% p.a. growth)
                st.subheader("📊 5-Year Budget Projection")
                years = [f"Year {i}" for i in range(1, 6)]
                projections = [budget["total"] * ((1 + 0.03) ** (i - 1)) for i in range(1, 6)]
                proj_df = pd.DataFrame({"Year": years, "Projected Budget": projections})
                fig_proj = px.line(proj_df, x="Year", y="Projected Budget",
                                   title="5-Year Budget Projection (3% Annual Growth)", markers=True)
                fig_proj.update_traces(text=[f"${p:,.0f}" for p in projections],
                                       textposition="top center", mode="lines+markers+text")
                fig_proj.update_layout(height=400)
                st.plotly_chart(fig_proj, use_container_width=True)


            adv_params = st.session_state.get("perth_adv_params", {})
            if adv_params:
                svc_df = pd.DataFrame.from_dict(adv_params.get("package_service_levels", {}), orient="index", columns=["Service Level"]) 
                cx_df = pd.DataFrame.from_dict(adv_params.get("package_complexity", {}), orient="index", columns=["Complexity"]) 
                st.dataframe(pd.concat([svc_df, cx_df], axis=1), use_container_width=True)

            
    with tab_adv:
        st.caption("Hybrid area + item model with package service levels, complexity, and special conditions.")

        # --- Controls ---
        packages = df["package"].dropna().astype(str).unique().tolist()
        st.subheader("📦 Package Service & Complexity")
        colL, colR = st.columns(2)
        pkg_service, pkg_complex = {}, {}
        for i, p in enumerate(sorted(packages)):
            with (colL if i % 2 == 0 else colR):
                st.markdown(f"**{p}**")
                pkg_service[p] = st.selectbox("Service Level", list(SERVICE_LEVELS.keys()), index=1, key=f"svc_{p}")
                pkg_complex[p] = st.selectbox("Complexity", list(COMPLEXITY_FACTORS.keys()), index=1, key=f"cx_{p}")

        st.subheader("🔧 Fixture Density (Sydney defaults)")
        c1, c2, c3 = st.columns(3)
        fx_toilet = c1.number_input("Toilet: fixtures / 100 sqm", 5, 20, SYD_DEFAULT_FIXTURE_DENSITY["toilet_fixtures_per_100sqm"])
        fx_gaming = c2.number_input("Gaming: machines / 100 sqm", 3, 15, SYD_DEFAULT_FIXTURE_DENSITY["gaming_machines_per_100sqm"])
        fx_desks  = c3.number_input("Office: desks / 100 sqm",     2, 10, SYD_DEFAULT_FIXTURE_DENSITY["desks_per_100sqm"])

        st.subheader("⚡ Special Conditions")
        s1, s2, s3 = st.columns(3)
        specials = {
            "high_traffic":        s1.checkbox("High Traffic (+15%)"),
            "food_service":        s1.checkbox("Food Service (+20%)"),
            "medical_grade":       s2.checkbox("Medical Grade (+30%)"),
            "automated_equipment": s2.checkbox("Automated Equipment (-20%)"),
            "difficult_access":    s3.checkbox("Difficult Access (+10%)"),
            "green_cleaning":      s3.checkbox("Green Cleaning (+5%)"),
        }

        st.markdown("---")
        if st.button("🎯 Calculate Advanced FTE", type="primary", key="btn_adv"):
            adv = {
                "package_service_levels": pkg_service,
                "package_complexity":     pkg_complex,
                "toilet_fixtures_per_100sqm": fx_toilet,
                "gaming_machines_per_100sqm": fx_gaming,
                "desks_per_100sqm":          fx_desks,
                "special_conditions":     specials,
            }

            calc = df.copy()
            has_split = {"freq_detailed", "freq_maintenance"}.issubset(set(calc.columns))

            if has_split:
                calc["weekly_hours"] = calc.apply(
                    lambda r: (
                        compute_weekly_hours(r.sqm, r.area_type, r.freq_detailed, "Detailed", cleantype_multipliers, None, apply_freq_efficiency=True)
                        + compute_weekly_hours(r.sqm, r.area_type, r.freq_maintenance, "Maintenance", cleantype_multipliers, None, apply_freq_efficiency=False)
                    ),
                    axis=1,
                )
            else:
                if "frequency_per_week" not in calc.columns:
                    st.error("No frequency column found. Provide frequency_per_week or freq_detailed & freq_maintenance.")
                    st.stop()

                def _adv_hours_per_clean_row(r):
                    apply_eff = True
                    ct = str(r.get("clean_type", "")).strip().lower()
                    if ct.startswith("maint"):
                        apply_eff = False
                    area_h = area_hours_per_clean(r.sqm, r.area_type, r.frequency_per_week, apply_freq_efficiency=apply_eff)
                    item_h = add_item_time(r.area_type, r.sqm, adv)  # Advanced adds item-time
                    hours_per_clean = area_h * 0.4 + item_h * 0.6
                    if "clean_type" in calc.columns:
                        hours_per_clean *= cleantype_multipliers.get(str(r.get("clean_type","")).strip().title(), 1.0)
                    return hours_per_clean

                calc["hours_per_clean"] = calc.apply(_adv_hours_per_clean_row, axis=1)
                calc["weekly_hours"]    = calc["hours_per_clean"] * calc["frequency_per_week"]

            # Apply global modifiers + FTE
            calc["weekly_hours"] *= productivity_modifier
            calc["fte_required"] = calc["weekly_hours"] / (weekly_hours_std * efficiency)

            # ✅ Save under ADV keys
            st.session_state.perth_adv = calc
            st.session_state.perth_adv_params = adv

        # ===== Render 5 tabs (Advanced) if available =====
        if "perth_adv" in st.session_state:
            res = st.session_state.perth_adv
            adv_params = st.session_state.get("perth_adv_params", {})

            t_sum, t_pkg, t_bldg, t_area, t_budget = st.tabs(
                ["Summary", "Package Analysis", "Building Analysis", "Area Type Analysis", "Budget"]
            )

            # ---------- Summary ----------
            with t_sum:
                c1, c2, c3, c4 = st.columns(4)
                total_fte   = res["fte_required"].sum()
                total_areas = len(res)
                total_sqm   = res["sqm"].sum()
                avg_freq = (
                    res.get("frequency_per_week", pd.Series(dtype=float)).replace(0, np.nan).mean()
                    if "frequency_per_week" in res.columns else
                    (res.get("freq_detailed", 0) + res.get("freq_maintenance", 0)).replace(0, np.nan).mean()
                )
                c1.metric("Total FTE", f"{total_fte:.1f}")
                c2.metric("Total Areas", f"{total_areas:,}")
                c3.metric("Total Area (SQM)", f"{total_sqm:,.0f}")
                c4.metric("Avg Freq/Week", f"{(avg_freq or 0):.1f}")

                st.subheader("👥 Shift Recommendations")
                shifts = generate_shifts(total_fte, operational_pattern)
                cols = st.columns(len(shifts))
                for (label, val), col in zip(shifts.items(), cols):
                    col.metric(label, f"{val:.1f} FTE")

                # Show selected Advanced params for traceability
                if adv_params:
                    st.subheader("🎯 Advanced Parameters (Applied)")
                    d1, d2 = st.columns(2)
                    with d1:
                        if adv_params.get("package_service_levels"):
                            svc_df = pd.DataFrame.from_dict(adv_params["package_service_levels"], orient="index", columns=["Service Level"])
                            st.dataframe(svc_df, use_container_width=True)
                    with d2:
                        if adv_params.get("package_complexity"):
                            cx_df = pd.DataFrame.from_dict(adv_params["package_complexity"], orient="index", columns=["Complexity"])
                            st.dataframe(cx_df, use_container_width=True)

            # ---------- Package Analysis ----------
            with t_pkg:
                st.subheader("📦 Package Summary")
                pkg = res.groupby("package").agg(
                    Total_FTE=("fte_required", "sum"),
                    Total_SQM=("sqm", "sum"),
                    Areas=("location", "count"),
                    Weekly_Hours=("weekly_hours", "sum"),
                ).sort_values("Total_FTE", ascending=False)
                st.dataframe(pkg, use_container_width=True)

                col1, col2 = st.columns(2)
                with col1:
                    fig = go.Figure(data=[go.Pie(labels=pkg.index, values=pkg["Total_FTE"], hole=0.3)])
                    fig.update_layout(title="FTE by Package", height=380)
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    fig_bar = px.bar(pkg.reset_index(), x="package", y="Areas",
                                     title="Number of Areas by Package",
                                     color="Total_FTE", color_continuous_scale="Blues")
                    fig_bar.update_layout(height=380)
                    st.plotly_chart(fig_bar, use_container_width=True)

            # ---------- Building Analysis ----------
            with t_bldg:
                st.subheader("🏢 Building Analysis")
                bldg = res.groupby("building").agg(
                    Total_FTE=("fte_required", "sum"),
                    Total_SQM=("sqm", "sum"),
                    Areas=("location", "count"),
                    Weekly_Hours=("weekly_hours", "sum"),
                ).sort_values("Total_FTE", ascending=False)
                st.dataframe(bldg, use_container_width=True)
                fig_b = px.bar(bldg.reset_index(), x="building", y="Total_FTE",
                               title="FTE Distribution by Building", color="Total_FTE",
                               color_continuous_scale="Viridis", text="Total_FTE")
                fig_b.update_traces(texttemplate='%{text:.1f}', textposition='outside')
                fig_b.update_layout(height=500)
                st.plotly_chart(fig_b, use_container_width=True)

            # ---------- Area Type Analysis ----------
            with t_area:
                st.subheader("🏷️ Area Type Analysis")
                types = res.groupby("area_type").agg(
                    Total_FTE=("fte_required","sum"),
                    Total_SQM=("sqm","sum"),
                    Areas=("location","count"),
                    Weekly_Hours=("weekly_hours","sum"),
                ).sort_values("Total_FTE", ascending=False)
                st.dataframe(types, use_container_width=True)

                st.markdown("**Base Productivity Rates (sqm/hour)**")
                base_df = pd.DataFrame.from_dict(PRODUCTIVITY_RATES, orient="index", columns=["SQM/Hour"])
                st.dataframe(base_df, use_container_width=True)

                fig_t = px.treemap(types.reset_index(), path=["area_type"], values="Total_FTE",
                                   title="FTE Distribution by Area Type", color="Total_FTE",
                                   color_continuous_scale="RdYlGn_r")
                fig_t.update_layout(height=500)
                st.plotly_chart(fig_t, use_container_width=True)

            # ---------- Budget ----------
            with t_budget:
                st.subheader("💰 Budget Analysis")
                budget = calc_budget(total_fte, hourly_wage, include_benefits, num_robots, smart_facility)
                b1, b2, b3 = st.columns(3)
                b1.metric("Total Annual Budget", f"${budget['total']:,.0f}")
                b2.metric("Labor Cost", f"${budget['labor']:,.0f}")
                cpfte = budget['labor'] / total_fte if total_fte > 0 else 0
                b3.metric("Cost per FTE", f"${cpfte:,.0f}")

                st.subheader("Budget Breakdown")
                budget_df = pd.DataFrame({
                    "Category": ["Labor", "Supplies", "Robots", "Smart Systems", "Management"],
                    "Annual Cost": [budget["labor"], budget["supplies"], budget["robots"], budget["smart"], budget["management"]],
                })
                budget_df["Percentage"] = (budget_df["Annual Cost"] / budget["total"] * 100).round(1)

                cL, cR = st.columns([2, 1])
                with cL:
                    bf = px.bar(budget_df, x="Category", y="Annual Cost",
                                title="Annual Budget by Category", text="Annual Cost",
                                color="Annual Cost", color_continuous_scale="RdYlGn_r")
                    bf.update_traces(texttemplate='$%{text:,.0f}', textposition='outside')
                    bf.update_layout(height=400)
                    st.plotly_chart(bf, use_container_width=True)
                with cR:
                    st.dataframe(budget_df.style.format({'Annual Cost': '${:,.0f}', 'Percentage': '{:.1f}%'}),
                                 use_container_width=True, hide_index=True)

                # 5-year projection (3% p.a. growth)
                st.subheader("📊 5-Year Budget Projection")
                years = [f"Year {i}" for i in range(1, 6)]
                projections = [budget["total"] * ((1 + 0.03) ** (i - 1)) for i in range(1, 6)]
                proj_df = pd.DataFrame({"Year": years, "Projected Budget": projections})
                fig_proj = px.line(proj_df, x="Year", y="Projected Budget",
                                   title="5-Year Budget Projection (3% Annual Growth)", markers=True)
                fig_proj.update_traces(text=[f"${p:,.0f}" for p in projections],
                                       textposition="top center", mode="lines+markers+text")
                fig_proj.update_layout(height=400)
                st.plotly_chart(fig_proj, use_container_width=True)

    
