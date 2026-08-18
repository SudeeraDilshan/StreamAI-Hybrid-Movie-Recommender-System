# StreamAI: Hybrid Movie Recommender System 🎬

StreamAI is a full-stack data science project that combines **User Segmentation (Clustering)** with **Hybrid Recommendation Algorithms** to deliver highly personalized movie suggestions. 

## Features
- **User Segmentation:** Groups users into behavioral clusters (e.g., Casual Viewers, Binge-Watchers) using K-Means clustering.
- **Hybrid Recommender Engine:**
  - **Cold Start (Popularity):** For new users without data.
  - **Content-Based:** For users with sparse viewing history, using TF-IDF on movie genres.
  - **Collaborative Filtering:** For heavy users, utilizing Matrix Factorization (SVD) to find hidden community gems.
- **Web UI:** A sleek, dark-themed Streamlit dashboard.

## Project Structure
- `notebooks/`: Jupyter notebooks containing the EDA, Segmentation, and Recommender logic.
- `src/`: Python source code including the data downloader, model exporter, and Streamlit app.
- `data/`: Contains the MovieLens dataset and exported `.pkl` models (ignored in git).

## Setup & Installation

1. Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

2. Download the data:
```bash
python src/download_data.py
```

3. Generate user segments and export models:
- Run the `notebooks/02_Segmentation.ipynb` notebook.
- Run `python src/export_models.py`

4. Start the Streamlit UI:
```bash
streamlit run src/streamlit_app.py
```
