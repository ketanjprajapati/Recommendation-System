import re
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommendation System", layout="centered")


def clean_text(text: str) -> str:
    """Lowercase, remove punctuation/special characters, and strip stopwords."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(w for w in text.split() if w not in ENGLISH_STOP_WORDS and len(w) > 1)


@st.cache_resource
def load_recommender_assets(csv_path: str = "movies.csv"):
    """Load movies dataset, preprocess text, and build TF-IDF matrix."""
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)

    text_cols = ["overview", "genres", "keywords", "tagline", "cast", "director"]
    for col in text_cols:
        df[col] = df[col].fillna("")

    df["combined_text"] = (
        df["overview"] + " "
        + df["genres"] + " "
        + df["keywords"] + " "
        + df["tagline"] + " "
        + df["cast"] + " "
        + df["director"]
    )
    df["clean_text"] = df["combined_text"].apply(clean_text)

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(df["clean_text"])
    return df, tfidf_matrix


def recommend(item_name: str, df: pd.DataFrame, tfidf_matrix, top_n: int = 5) -> pd.DataFrame:
    """Return top N most similar movies using cosine similarity."""
    matches = df[df["title"] == item_name].index
    if len(matches) == 0:
        return pd.DataFrame()

    idx = matches[0]
    scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()
    top_indices = scores.argsort()[::-1]
    top_indices = [i for i in top_indices if i != idx][:top_n]

    results = df.loc[top_indices, ["title", "genres", "release_date", "vote_average", "overview"]].copy()
    results["similarity_score"] = [round(float(scores[i]), 4) for i in top_indices]
    return results.reset_index(drop=True)


st.title("Content-Based Movie Recommendation System")
st.write(
    "Select a movie below to get top similar movie recommendations powered by "
    "**TF-IDF Vectorization** and **Cosine Similarity**."
)

df, tfidf_matrix = load_recommender_assets()

selected_movie = st.selectbox("Choose a movie:", df["title"].tolist())
top_n = st.slider("Number of recommendations:", min_value=3, max_value=10, value=5)

if st.button("Recommend"):
    recommendations = recommend(selected_movie, df, tfidf_matrix, top_n=top_n)
    st.subheader(f"Top {top_n} Movies Similar to '{selected_movie}'")
    for idx, row in recommendations.iterrows():
        st.markdown(f"**{idx + 1}. {row['title']}** (Similarity: `{row['similarity_score']:.4f}`)")
        meta = f"Genres: {row['genres'] or 'N/A'} | Release: {row['release_date'] or 'N/A'} | Rating: {row['vote_average']}"
        st.caption(meta)
        if row["overview"]:
            st.write(row["overview"])
        st.divider()

