import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt == 3.11.2
import warnings
warnings.filterwarnings("ignore")

# PAGE CONFIG

st.set_page_config(page_title="Restaurant Growth Intelligence",page_icon="🍽️",
                   layout="wide", initial_sidebar_state="expanded",)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 16px;
        border-radius: 12px;
    }
    .block-container {padding-top: 3.5rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# PATHS - CHANGE THESE ONLY IF YOUR FOLDER STRUCTURE DIFFERS

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "restaurent and bar.csv"
MODEL_DIR = BASE_DIR / "saved_models"
SCALER_DIR = BASE_DIR / "saved_scaling"

# LOAD PICKLE FILES

@st.cache_resource
def load_artifacts():
    required = {
        "KMeans": MODEL_DIR / "KMeans.pkl",
        "cluster_scaler": SCALER_DIR / "scaler.pkl",
        "umap_scaler": SCALER_DIR / "umap_scaler.pkl",
        "UMAP": MODEL_DIR / "UMAP.pkl",
        "model_info": MODEL_DIR / "model_info.pkl",
    }

    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model files:\n" + "\n".join(missing)
        )

    with open(required["KMeans"], "rb") as f:
        kmeans = pickle.load(f)
    with open(required["cluster_scaler"], "rb") as f:
        cluster_scaler = pickle.load(f)
    with open(required["umap_scaler"], "rb") as f:
        umap_scaler = pickle.load(f)
    with open(required["UMAP"], "rb") as f:
        umap_model = pickle.load(f)
    with open(required["model_info"], "rb") as f:
        model_info = pickle.load(f)

    return kmeans, cluster_scaler, umap_scaler, umap_model, model_info

# PREPROCESSING - REPRODUCES THE NOTEBOOK LOGIC

@st.cache_data
def prepare_data(file_path, file_mtime):
    raw = pd.read_csv(file_path, engine="python")

    required_columns = [
        "RestaurantID", "RestaurantName", "CuisineType", "Segment", "Subregion",
        "GrowthFactor", "MonthlyOrders", "AOV",
        "InStoreShare", "UE_share", "DD_share", "SD_share",
        "InStoreOrders", "UberEatsOrders", "DoorDashOrders", "SelfDeliveryOrders",
        "InStoreRevenue", "UberEatsRevenue", "DoorDashRevenue", "SelfDeliveryRevenue",
        "InStoreNetProfit", "UberEatsNetProfit", "DoorDashNetProfit",
        "SelfDeliveryNetProfit", "COGSRate", "OPEXRate", "CommissionRate",
        "DeliveryCostPerOrder", "SD_DeliveryTotalCost", "DeliveryRadiusKM",
    ]

    missing = [c for c in required_columns if c not in raw.columns]
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))

    encoded = pd.get_dummies(
        raw.copy(),
        columns=["CuisineType", "Segment", "Subregion"],
        drop_first=True,
        dtype=int,
    )
    skew_cols = [
        "SD_DeliveryTotalCost",
        "DeliveryCostPerOrder",
        "InStoreRevenue",
        "UberEatsRevenue",
        "DoorDashRevenue",
        "SelfDeliveryRevenue",
    ]
    for col in skew_cols:
        encoded[col + "_log"] = np.log1p(raw[col].clip(lower=0))

    dummy_prefixes = ("CuisineType_", "Segment_", "Subregion_")
    exclude_cols = {"RestaurantID", "RestaurantName"}
    exclude_cols.update(
        c for c in encoded.columns if c.startswith(dummy_prefixes)
    )
    numeric_feature_cols = [
        c for c in encoded.select_dtypes(include="number").columns
        if c not in exclude_cols
    ]
    from sklearn.preprocessing import StandardScaler
    preprocessing_scaler = StandardScaler()
    processed = encoded.copy()
    processed[numeric_feature_cols] = preprocessing_scaler.fit_transform(
        processed[numeric_feature_cols]
    )
    total_revenue = raw[
        ["InStoreRevenue", "UberEatsRevenue", "DoorDashRevenue", "SelfDeliveryRevenue"]
    ].sum(axis=1)
    total_profit = raw[
        ["InStoreNetProfit", "UberEatsNetProfit", "DoorDashNetProfit", "SelfDeliveryNetProfit"]
    ].sum(axis=1)

    processed["TotalRevenue"] = total_revenue
    processed["TotalProfit"] = total_profit
    processed["ProfitMargin"] = np.divide(
        total_profit,
        total_revenue,
        out=np.zeros(len(raw), dtype=float),
        where=total_revenue.to_numpy() != 0,
    )
    return raw, processed

# GPI CALCULATION - SAME COMPONENTS AND WEIGHTS AS NOTEBOOK

def calculate_gpi(raw, processed):
    from sklearn.preprocessing import MinMaxScaler

    result = processed.copy()

    result["GrowthScore"] = (
        MinMaxScaler()
        .fit_transform(result[["GrowthFactor"]])
        .ravel() * 100
    )

    cost_columns = [
        "COGSRate", "OPEXRate", "CommissionRate", "DeliveryCostPerOrder"
    ]
    cost_scaled = MinMaxScaler().fit_transform(result[cost_columns])
    result["CostResilience"] = (1 - cost_scaled.mean(axis=1)) * 100

    channel_columns = ["InStoreShare", "UE_share", "DD_share", "SD_share"]
    channel_total = raw[channel_columns].sum(axis=1).replace(0, np.nan)
    shares = raw[channel_columns].div(channel_total, axis=0)
    biggest_share = shares.max(axis=1)

    result["channelBalance"] = (
        (1 - biggest_share) / (1 - 1 / len(channel_columns)) * 100
    ).fillna(0)

    delivery_scaled = MinMaxScaler().fit_transform(
        result[["DeliveryCostPerOrder"]]
    ).ravel()
    result["LogisticScalability"] = (1 - delivery_scaled) * 100

    weights = {
        "GrowthScore": 0.25,
        "CostResilience": 0.25,
        "channelBalance": 0.25,
        "LogisticScalability": 0.25,
    }

    result["GPI"] = sum(result[col] * weight for col, weight in weights.items())
    result["GPI"] = result["GPI"].clip(0, 100)

    # Human-readable labels from the supplied notebook.
    archetypes = {
        0: "Overextended, Low Return",
        1: "Wide-Reach Delivery Operators",
        2: "Aggregator-Dependent Low Margin",
        3: "Scalable Self-Delivery Leaders",
        4: "Stable Local Performers",
    }

    return result, weights, archetypes

# STRATEGY RECOMMENDATIONS

def make_recommendations(row):
    recommendations = []

    if row["GrowthScore"] < 40:
        recommendations.append(
            "Growth: Review demand, menu-market fit, customer retention, and local promotions."
        )
    else:
        recommendations.append(
            "Growth: Protect the current growth trend and test carefully controlled expansion."
        )

    if row["CostResilience"] < 40:
        recommendations.append(
            "Costs: Review food costs, operating expenses, commissions, and delivery cost per order."
        )
    else:
        recommendations.append(
            "Costs: Maintain cost discipline and monitor supplier and operating-cost changes."
        )

    if row["channelBalance"] < 40:
        recommendations.append(
            "Channels: Reduce dependence on the largest channel and test a second profitable channel."
        )
    else:
        recommendations.append(
            "Channels: Maintain a balanced channel mix while comparing net profit by channel."
        )

    if row["LogisticScalability"] < 40:
        recommendations.append(
            "Logistics: Review delivery radius, delivery cost per order, and service-area efficiency."
        )
    else:
        recommendations.append(
            "Logistics: Evaluate whether the current delivery model can support more orders."
        )

    return recommendations

# LOAD DATA AND MODELS

st.title("🍽️ Restaurant Growth Intelligence")
st.caption(
    "Interactive restaurant segmentation, growth potential, and strategy dashboard"
)

try:
    if not DATA_PATH.exists():
        st.error(f"Dataset not found: {DATA_PATH}")
        st.info("Place 'restaurent and bar.csv' in the same folder as this Streamlit file.")
        st.stop()

    # UMAP pickle files require umap-learn to be installed in this Python environment.
    try:
        import umap  # noqa: F401
    except ImportError:
        st.error("The UMAP package is missing. Install it in this environment:")
        st.code("python -m pip install umap-learn")
        st.stop()

    kmeans, cluster_scaler, umap_scaler, umap_model, model_info = load_artifacts()
    raw, processed = prepare_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)

    cluster_features = model_info["features"]
    umap_features = model_info["umap_features"]
    cluster_names = model_info.get("cluster_names", {})

    missing_cluster = [c for c in cluster_features if c not in processed.columns]
    missing_umap = [c for c in umap_features if c not in processed.columns]
    if missing_cluster or missing_umap:
        st.error(
            "Feature mismatch. Missing cluster features: "
            + str(missing_cluster)
            + " | Missing UMAP features: "
            + str(missing_umap)
        )
        st.stop()

    # K-Means cluster assignment.
    cluster_input = processed[cluster_features].copy()
    cluster_input = cluster_input.replace([np.inf, -np.inf], np.nan).fillna(0)
    cluster_scaled = cluster_scaler.transform(cluster_input)
    cluster_labels = kmeans.predict(cluster_scaled)

    # UMAP projection.
    umap_input = processed[umap_features].copy()
    umap_input = umap_input.replace([np.inf, -np.inf], np.nan).fillna(0)
    umap_scaled = umap_scaler.transform(umap_input)
    coordinates = umap_model.transform(umap_scaled)

    # GPI.
    scored, gpi_weights, archetypes = calculate_gpi(raw, processed)
    scored["Cluster"] = cluster_labels
    scored["Archetype"] = scored["Cluster"].map(archetypes).fillna(
        scored["Cluster"].map(cluster_names).fillna("Unlabelled cluster")
    )
    scored["UMAP1"] = coordinates[:, 0]
    scored["UMAP2"] = coordinates[:, 1]

    # Attach original descriptive columns.
    for col in ["RestaurantID", "RestaurantName", "CuisineType", "Segment", "Subregion"]:
        scored[col] = raw[col].values

    scored["GrowthFactorRaw"] = raw["GrowthFactor"].values
    scored["MonthlyOrdersRaw"] = raw["MonthlyOrders"].values
    scored["AOVRaw"] = raw["AOV"].values
    scored["ProfitMarginRaw"] = processed["ProfitMargin"].values

except Exception as e:
    st.error(f"Could not load dashboard data or model files: {e}")
    st.info(
        "Check that the CSV, saved_models folder, saved_scaling folder, "
        "and required pickle files are in the expected locations."
    )
    st.stop()

# SIDEBAR FILTERS

st.sidebar.header("Dashboard Filters")

def filter_options(series):
    return sorted(series.dropna().astype(str).unique().tolist())

subregions = st.sidebar.multiselect(
    "Subregion",
    filter_options(scored["Subregion"]),
    default=filter_options(scored["Subregion"]),
)
cuisines = st.sidebar.multiselect(
    "Cuisine",
    filter_options(scored["CuisineType"]),
    default=filter_options(scored["CuisineType"]),
)
segments = st.sidebar.multiselect(
    "Segment",
    filter_options(scored["Segment"]),
    default=filter_options(scored["Segment"]),
)
clusters = st.sidebar.multiselect(
    "Restaurant cluster",
    sorted(scored["Cluster"].unique().tolist()),
    default=sorted(scored["Cluster"].unique().tolist()),
)

filtered = scored[
    scored["Subregion"].astype(str).isin(subregions)
    & scored["CuisineType"].astype(str).isin(cuisines)
    & scored["Segment"].astype(str).isin(segments)
    & scored["Cluster"].isin(clusters)
].copy()

if filtered.empty:
    st.warning("No restaurants match the selected filters. Change the filters.")
    st.stop()

# TOP KPI CARDS

st.subheader("Business overview")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Restaurants", f"{len(filtered):,}")
m2.metric("Average GPI", f"{filtered['GPI'].mean():.1f}/100")
m3.metric("High-potential restaurants", f"{(filtered['GPI'] >= 70).sum():,}")
m4.metric("Average monthly orders", f"{filtered['MonthlyOrdersRaw'].mean():,.0f}")

st.divider()

# MODULE 1 - RESTAURANT CLUSTER MAP

st.subheader("1. Restaurant cluster map")
st.caption("UMAP projection coloured by the K-Means cluster assignment.")

fig, ax = plt.subplots(figsize=(11, 6), facecolor="#3effd8")
scatter = ax.scatter(
    filtered["UMAP1"],
    filtered["UMAP2"],
    c=filtered["Cluster"],
    cmap="tab10",
    s=45,
    alpha=0.75,
)
ax.set_xlabel("UMAP Dimension 1")
ax.set_ylabel("UMAP Dimension 2")
ax.set_title("Restaurant clusters")
ax.grid(alpha=0.2)
legend = ax.legend(
    *scatter.legend_elements(),
    title="Cluster",
    loc="best",
)
ax.add_artist(legend)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

cluster_summary = (
    filtered.groupby(["Cluster", "Archetype"]).agg(
                                                   Restaurants=("RestaurantName", "count"),
                                                   Average_GPI=("GPI", "mean"),
                                                   Average_Orders=("MonthlyOrdersRaw", "mean"),
                                                   Average_Growth=("GrowthFactorRaw", "mean"),).reset_index().round(2))
st.markdown("**Cluster comparison**")
st.dataframe(cluster_summary, use_container_width=True, hide_index=True)

# MODULE 2 - GROWTH POTENTIAL SCORECARDS

st.subheader("2. Growth potential scorecards")

top_col, low_col = st.columns(2)
top_restaurants = filtered.nlargest(5, "GPI")[
    ["RestaurantName", "Archetype", "GPI"]
]
low_restaurants = filtered.nsmallest(5, "GPI")[
    ["RestaurantName", "Archetype", "GPI"]
]

with top_col:
    st.markdown("**Top 5 growth potential**")
    st.dataframe(top_restaurants.round(2), use_container_width=True, hide_index=True)

with low_col:
    st.markdown("**Lowest 5 growth potential**")
    st.dataframe(low_restaurants.round(2), use_container_width=True, hide_index=True)

fig, ax = plt.subplots(figsize=(8, 4), facecolor="#3effd8")
ax.hist(filtered["GPI"], bins=20, edgecolor="black", alpha=0.8, color="purple")
ax.set_title("Growth Potential Index distribution")
ax.set_xlabel("GPI")
ax.set_ylabel("Number of restaurants")
ax.grid(axis="y", alpha=0.2)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

# MODULE 3 - FEATURE CONTRIBUTION RADAR

st.subheader("3. Feature contribution radar chart")
st.caption(
    "The radar chart displays the four GPI components and their equal 25% weights. "
    "These are score components, not SHAP-based model explanations."
)
restaurant_options = filtered["RestaurantName"].astype(str).tolist()
selected_restaurant = st.selectbox(
    "Select a restaurant for detailed analysis",
    restaurant_options,
)
selected_row = filtered[filtered["RestaurantName"].astype(str) == selected_restaurant].iloc[0]

radar_labels = ["Growth Score", "Cost Resilience", "Channel Balance", "Logistic Scalability",]
radar_values = [
    selected_row["GrowthScore"],
    selected_row["CostResilience"],
    selected_row["channelBalance"],
    selected_row["LogisticScalability"],
]
angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
angles += angles[:1]
values = radar_values + radar_values[:1]

fig = plt.figure(figsize=(12, 6), facecolor="#3effd8")
ax = fig.add_subplot(111, polar=True)
ax.plot(angles, values, linewidth=2, color="red")
ax.fill(angles, values, alpha=0.2)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_labels)
ax.set_ylim(0, 100)
ax.set_title(f"GPI component profile: {selected_restaurant}", pad=20)
st.pyplot(fig, use_container_width=True)
plt.close(fig)

component_cols = [
    "GrowthScore", "CostResilience", "channelBalance", "LogisticScalability"
]
component_table = pd.DataFrame({
    "GPI component": radar_labels,
    "Score": radar_values,
    "Weight": ["25%", "25%", "25%", "25%"],
})
st.dataframe(component_table, use_container_width=True, hide_index=True)

# MODULE 4 - STRATEGY RECOMMENDATIONS

st.subheader("4. Strategy recommendation panel")

left, right = st.columns([1, 2])
with left:
    st.metric("Selected restaurant GPI", f"{selected_row['GPI']:.1f}/100")
    st.write("**Restaurant archetype**")
    st.info(selected_row["Archetype"])
    st.write("**Cluster**")
    st.write(int(selected_row["Cluster"]))

with right:
    st.markdown("**Recommended actions**")
    for recommendation in make_recommendations(selected_row):
        st.markdown(f"- {recommendation}")

st.divider()

# USER CAPABILITY - RESTAURANT COMPARISON

st.subheader("5. Compare restaurants")

compare_names = st.multiselect(
    "Choose restaurants to compare",
    options=restaurant_options,
    default=[selected_restaurant],
    max_selections=8,
)
if compare_names:
    comparison = filtered[
        filtered["RestaurantName"].astype(str).isin(compare_names)
    ][
        [
            "RestaurantName", "Archetype", "Cluster", "GPI",
            "GrowthScore", "CostResilience", "channelBalance",
            "LogisticScalability", "MonthlyOrdersRaw", "AOVRaw",
            "ProfitMarginRaw",
        ]
    ].copy()

    comparison = comparison.rename(columns={
        "MonthlyOrdersRaw": "MonthlyOrders",
        "AOVRaw": "AOV",
        "ProfitMarginRaw": "ProfitMargin",
    })
    st.dataframe(comparison.round(2), use_container_width=True, hide_index=True,)
    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#3effd8")
    ax.bar(comparison["RestaurantName"], comparison["GPI"], color="#eee8cd")
    ax.set_ylabel("GPI")
    ax.set_title("Restaurant GPI comparison")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# USER CAPABILITY - DRILL INTO GROWTH DRIVERS

st.subheader("6. Drill into growth drivers")

driver_choice = st.selectbox(
    "Select a growth driver",
    ["GrowthScore", "CostResilience", "channelBalance", "LogisticScalability",],
)
driver_view = (
    filtered.groupby("Archetype")[driver_choice].mean().sort_values(ascending=False).reset_index())
fig, ax = plt.subplots(figsize=(10, 6), facecolor="#3effd8")
ax.bar(driver_view["Archetype"], driver_view[driver_choice], color="#ffd39b")
ax.set_ylabel("Average component score")
ax.set_title(f"{driver_choice} by restaurant archetype")
ax.tick_params(axis="x", rotation=25)
ax.grid(axis="y", alpha=0.2)
plt.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

st.markdown("**Restaurants with the strongest selected driver**")
st.dataframe(
    filtered.nlargest(10, driver_choice)[["RestaurantName", "Archetype", driver_choice, "GPI"]].round(2),
    use_container_width=True,hide_index=True,)

# DOWNLOAD FILTERED RESULTS

st.subheader("Export results")
csv_data = filtered.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered restaurant analysis (CSV)",
    data=csv_data,
    file_name="restaurant_growth_dashboard_results.csv",
    mime="text/csv",
)
st.caption(
    "Note: GPI component scores are relative to the dataset loaded in this dashboard. "
    "For production scoring of newly arriving restaurants, persist and reuse all "
    "training-time preprocessing scalers and category encodings."
)