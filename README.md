# Content-Based Movie Recommendation System (Assignment 20)

A content-based movie recommender built with **Python, Pandas, Scikit-learn (TF-IDF + Cosine Similarity), and Streamlit**, ready for GitHub version control and Render deployment.

## Dataset
- **Dataset:** TMDB 5000 Movie Metadata (`movies.csv`)
- **Kaggle Link:** https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

## Project Files
- `tasks.ipynb` — Step-by-step preprocessing, TF-IDF vectorization, cosine similarity, recommendation testing, and deployment documentation.
- `app.py` — Interactive Streamlit recommendation UI.
- `movies.csv` — Movie metadata dataset (4,803 rows).
- `requirements.txt` — Python dependencies (`numpy`, `pandas`, `scikit-learn`, `streamlit`).
- `README.md` — Project documentation and deployment guide.

## How to Run Locally

1. Create and activate a virtual environment:
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```cmd
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```cmd
   streamlit run app.py
   ```
4. Or run the notebook `tasks.ipynb` in VS Code by selecting `.venv` as the kernel.

## Deploy on Render

1. Push this folder (`app.py`, `movies.csv`, `requirements.txt`, `README.md`, `tasks.ipynb`) to a GitHub repository.
2. Create a **New Web Service** on [Render](https://render.com/) connected to your GitHub repository.
3. Configure:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Click **Deploy Web Service** and verify the live URL.

## Deployed URL
- Live Render URL: *(Add your deployed Render URL here after publishing)*

