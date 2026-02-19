import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

plt.ioff()  # disable interactive mode for Streamlit

st.title("Customer Intelligence Dashboard")

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("online_retail.csv")  # CSV file same folder me hona chahiye

# -------------------------------
# Data Cleaning
# -------------------------------
df = df.dropna(subset=['CustomerID', 'Description'])
df = df[df['Quantity'] > 0]

# -------------------------------
# RFM Analysis
# -------------------------------
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'count',
    'Quantity': lambda x: (x * df.loc[x.index, 'UnitPrice']).sum()
})
rfm.columns = ['Recency', 'Frequency', 'Monetary']

# -------------------------------
# K-Means Clustering
# -------------------------------
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

st.subheader("Cluster Summary")
st.write(rfm.groupby('Cluster').mean())

# -------------------------------
# PCA
# -------------------------------
pca = PCA(n_components=2)
pca_result = pca.fit_transform(rfm_scaled)
rfm['PC1'] = pca_result[:,0]
rfm['PC2'] = pca_result[:,1]

st.subheader("PCA Explained Variance")
st.write(pca.explained_variance_ratio_)

# -------------------------------
# Anomaly Detection
# -------------------------------
kde = KernelDensity(kernel='gaussian', bandwidth=1.0).fit(rfm_scaled)
log_density = kde.score_samples(rfm_scaled)
threshold = np.percentile(log_density, 5)
anomalies = rfm[log_density < threshold]

st.subheader("Anomalous Customers")
st.write(anomalies)

user_item_matrix = df.pivot_table(
    index='CustomerID',
    columns='StockCode',
    values='Quantity',
    fill_value=0
)

# Only convert index, NOT columns
user_item_matrix.index = user_item_matrix.index.astype(float)

user_sim_df = pd.DataFrame(
    cosine_similarity(user_item_matrix),
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)

user_item_matrix = df.pivot_table(
    index='CustomerID',
    columns='StockCode',
    values='Quantity',
    fill_value=0
)

# Only convert index, NOT columns
user_item_matrix.index = user_item_matrix.index.astype(float)

user_sim_df = pd.DataFrame(
    cosine_similarity(user_item_matrix),
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)
st.subheader("Cluster Scatter Plot")

import matplotlib.pyplot as plt

fig1, ax1 = plt.subplots()

ax1.scatter(
    rfm["Recency"],
    rfm["Monetary"],
    c=rfm["Cluster"],
    cmap="Set1",
    alpha=0.7
)

ax1.set_xlabel("Recency")
ax1.set_ylabel("Monetary")
ax1.set_title("Customer Segments")

st.pyplot(fig1)
st.subheader("PCA Scatter Plot")

fig2, ax2 = plt.subplots()

ax2.scatter(
    rfm["PC1"],
    rfm["PC2"],
    c=rfm["Cluster"],
    cmap="Set1",
    alpha=0.7
)

ax2.set_xlabel("PC1")
ax2.set_ylabel("PC2")
ax2.set_title("PCA Customer Segments")

st.pyplot(fig2)
st.write(rfm.head())
st.subheader("Customers per Cluster")

fig3, ax3 = plt.subplots()
rfm["Cluster"].value_counts().plot(kind="bar", ax=ax3)

ax3.set_xlabel("Cluster")
ax3.set_ylabel("Number of Customers")
ax3.set_title("Customer Distribution")

st.pyplot(fig3)
product_names = df[["StockCode", "Description"]].drop_duplicates()

st.subheader("Business Insights")

st.markdown("""
- High Value customers ko loyalty offers deni chahiye  
- At Risk customers ko discount campaigns bhejni chahiye  
- Low Value customers ko engagement emails bhejni chahiye  
- Regular customers ko upsell strategy apply karni chahiye  
""")
st.subheader("Revenue by Cluster")

revenue_cluster = rfm.groupby("Cluster")["Monetary"].sum()

fig4, ax4 = plt.subplots()
revenue_cluster.plot(kind="bar", ax=ax4)

ax4.set_title("Total Revenue per Cluster")
ax4.set_xlabel("Cluster")
ax4.set_ylabel("Revenue")

st.pyplot(fig4)
st.subheader("Top 10 Best Selling Products")

top_products = df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)

fig5, ax5 = plt.subplots()
top_products.plot(kind="barh", ax=ax5)

ax5.set_title("Top 10 Products")
st.pyplot(fig5)
st.sidebar.title("Dashboard Controls")
st.sidebar.markdown("Customer Intelligence System")
st.subheader("Key Metrics")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", rfm.shape[0])
col2.metric("Total Revenue", round(rfm["Monetary"].sum(), 2))
col3.metric("Avg Revenue per Customer", round(rfm["Monetary"].mean(), 2))
