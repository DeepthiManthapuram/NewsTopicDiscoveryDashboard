import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.metrics.pairwise import euclidean_distances

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="News Topic Discovery Dashboard", layout="wide")

# -------------------- LOAD CSS --------------------
with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# -------------------- TITLE --------------------
st.title("🟣 News Topic Discovery Dashboard")
st.markdown("""
This system uses **Hierarchical Clustering** to automatically group similar news articles based on textual similarity.

👉 Discover hidden themes without defining categories upfront.
""")

# -------------------- SIDEBAR --------------------
st.sidebar.header("📂 Dataset Handling")

uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"]) 

if not uploaded_file:
    st.warning("Please upload a dataset to continue.")
    st.stop()

# Read uploaded file with defensive error handling
try:
    # pandas can read Streamlit's UploadedFile directly, but handle common encoding/bytes issues
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file)
except Exception as e:
    try:
        import io
        uploaded_file.seek(0)
        content = uploaded_file.getvalue()
        # try decode as utf-8 then fallback to latin-1
        try:
            text = content.decode("utf-8")
        except Exception:
            text = content.decode("latin-1")
        df = pd.read_csv(io.StringIO(text))
    except Exception as e2:
        st.error(f"Error reading uploaded file: {e} / {e2}")
        st.stop()

if df is None or df.empty:
    st.error("Uploaded file couldn't be read or is empty.")
    st.stop()

# Detect text column automatically
text_columns = df.select_dtypes(include=['object', 'string']).columns.tolist()

if not text_columns:
    # no detected text columns — allow user to pick any column and coerce to string
    possible_cols = df.columns.tolist()
    st.sidebar.warning("No text/string columns detected. Choose a column to use as text (it will be coerced to string).")
    text_column = st.sidebar.selectbox("Select Text Column (coerced to string)", possible_cols)
    df[text_column] = df[text_column].astype(str)
else:
    text_column = st.sidebar.selectbox("Select Text Column", text_columns)

# -------------------- TEXT VECTORIZATION --------------------
st.sidebar.header("📝 Text Vectorization Controls")

max_features = st.sidebar.slider("Maximum TF-IDF Features", 100, 2000, 1000)
remove_stopwords = st.sidebar.checkbox("Use English Stopwords", value=True)

ngram_option = st.sidebar.selectbox(
    "N-gram Range",
    ["Unigrams", "Bigrams", "Unigrams + Bigrams"]
)

if ngram_option == "Unigrams":
    ngram_range = (1, 1)
elif ngram_option == "Bigrams":
    ngram_range = (2, 2)
else:
    ngram_range = (1, 2)

# -------------------- HIERARCHICAL CONTROLS --------------------
st.sidebar.header("🌳 Hierarchical Clustering Controls")

linkage_method = st.sidebar.selectbox(
    "Linkage Method",
    ["ward", "complete", "average", "single"]
)

distance_metric = "euclidean"

subset_size = st.sidebar.slider("Number of Articles for Dendrogram", 20, 200, 50)

# -------------------- VECTORIZE --------------------
vectorizer = TfidfVectorizer(
    max_features=max_features,
    stop_words="english" if remove_stopwords else None,
    ngram_range=ngram_range
)

try:
    X = vectorizer.fit_transform(df[text_column].fillna(""))
except Exception as e:
    st.error(f"Error during text vectorization: {e}")
    st.stop()

# -------------------- GENERATE DENDROGRAM --------------------
if st.button("🟦 Generate Dendrogram"):

    st.subheader("📌 Dendrogram Visualization")

    subset_n = min(subset_size, X.shape[0])
    if subset_n <= 1:
        st.error("Not enough articles to build a dendrogram. Upload more rows or reduce subset size.")
        st.stop()

    subset_data = X[:subset_n].toarray()

    try:
        Z = linkage(subset_data, method=linkage_method)
    except Exception as e:
        st.error(f"Error generating dendrogram linkage: {e}")
        st.stop()

    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(Z)
    plt.xlabel("Article Index")
    plt.ylabel("Distance")
    st.pyplot(fig)

# -------------------- APPLY CLUSTERING --------------------
st.markdown("---")
st.subheader("🟩 Apply Clustering")

n_clusters = st.slider("Select Number of Clusters", 2, 10, 3)

if st.button("Apply Clustering"):

    # AgglomerativeClustering's parameter name changed across sklearn versions
    try:
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_method,
            metric=distance_metric
        )
    except TypeError:
        # older versions use 'affinity' instead of 'metric'
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage_method,
            affinity=distance_metric
        )

    try:
        labels = model.fit_predict(X.toarray())
    except Exception as e:
        st.error(f"Error during clustering: {e}")
        st.stop()
    df["Cluster"] = labels

    # -------------------- PCA VISUALIZATION --------------------
    st.subheader("📊 Cluster Visualization (PCA Projection)")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X.toarray())

    fig2, ax2 = plt.subplots(figsize=(8, 6))
    scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1], c=labels)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    st.pyplot(fig2)

    # -------------------- CLUSTER SUMMARY --------------------
    st.subheader("📋 Cluster Summary")

    feature_names = vectorizer.get_feature_names_out()

    cluster_summary = []

    for cluster_id in range(n_clusters):
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_texts = X[cluster_indices]

        mean_tfidf = np.mean(cluster_texts.toarray(), axis=0)
        top_indices = mean_tfidf.argsort()[-10:][::-1]
        top_keywords = [feature_names[i] for i in top_indices]

        representative_text = df.iloc[cluster_indices[0]][text_column][:150]

        cluster_summary.append({
            "Cluster ID": cluster_id,
            "Number of Articles": len(cluster_indices),
            "Top Keywords": ", ".join(top_keywords),
            "Sample Snippet": representative_text
        })

    summary_df = pd.DataFrame(cluster_summary)
    st.dataframe(summary_df)

    # -------------------- SILHOUETTE SCORE --------------------
    st.subheader("📊 Silhouette Score")

    score = silhouette_score(X.toarray(), labels)

    st.metric("Silhouette Score", round(score, 3))

    st.info("""
    Close to 1 → well-separated clusters  
    Close to 0 → overlapping clusters  
    Negative → poor clustering
    """)

    # -------------------- BUSINESS INTERPRETATION --------------------
    st.subheader("📰 Business Interpretation")

    for cluster in cluster_summary:
        st.markdown(f"""
        🟣 **Cluster {cluster['Cluster ID']}**  
        Articles in this group focus on themes like:  
        {cluster['Top Keywords']}
        """)

    # -------------------- USER GUIDANCE --------------------
    st.success("""
    Articles grouped in the same cluster share similar vocabulary and themes.  
    These clusters can be used for automatic tagging, recommendations, and content organization.
    """)
