import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Page Configuration
st.set_page_config(page_title="StreamAI", page_icon="🎬", layout="wide")

# Custom CSS for aesthetics
st.markdown("""
<style>
    .reportview-container {
        background: #0f1115;
    }
    .main .block-container {
        max-width: 1000px;
    }
    .movie-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
        text-align: center;
        transition: transform 0.2s;
    }
    .movie-card:hover {
        transform: translateY(-5px);
        border-color: #8b5cf6;
    }
    .genre-tag {
        background: rgba(139, 92, 246, 0.2);
        color: #c4b5fd;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        margin-right: 5px;
        display: inline-block;
        margin-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

st.title("StreamAI 🎬")
st.markdown("### Find Your Next Obsession")
st.markdown("Enter your User ID to get AI-powered movie recommendations tailored exactly to your taste.")

# --- Data Loading (Cached) ---
@st.cache_data
def load_data():
    movies = pd.read_csv('data/ml-latest-small/movies.csv')
    ratings = pd.read_csv('data/ml-latest-small/ratings.csv')
    try:
        user_segments = pd.read_csv('data/user_segments.csv')
    except:
        user_segments = pd.DataFrame(columns=['userId', 'cluster'])
    
    # TF-IDF for Content Based
    movies['genres_str'] = movies['genres'].str.replace('|', ' ')
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres_str'])
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()
    
    return movies, ratings, user_segments, cosine_sim, indices

@st.cache_resource
def load_model():
    try:
        with open('data/models/svd_model.pkl', 'rb') as f:
            return pickle.load(f)
    except:
        return None

# Load data
with st.spinner("Loading Recommender Brain..."):
    movies, ratings, user_segments, cosine_sim, indices = load_data()
    svd_model = load_model()

# --- Recommendation Logic ---
def get_popular_movies(n=10, min_ratings=50):
    rating_counts = ratings.groupby('movieId')['rating'].count()
    rating_means = ratings.groupby('movieId')['rating'].mean()
    popular_df = pd.DataFrame({'count': rating_counts, 'mean_rating': rating_means})
    popular_df = popular_df[popular_df['count'] >= min_ratings]
    popular_df = popular_df.sort_values(by='mean_rating', ascending=False).head(n)
    return popular_df.merge(movies, on='movieId')[['movieId', 'title', 'genres', 'mean_rating']]

def get_content_recommendations(title, n=10):
    if title not in indices:
        return get_popular_movies(n)
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies.iloc[movie_indices][['movieId', 'title', 'genres']]

def get_collaborative_recommendations(user_id, n=10):
    if svd_model is None:
        return get_popular_movies(n)
    user_rated_movies = ratings[ratings['userId'] == user_id]['movieId'].unique()
    all_movies = movies['movieId'].unique()
    unrated_movies = np.setdiff1d(all_movies, user_rated_movies)
    
    predictions = [svd_model.predict(user_id, movie_id) for movie_id in unrated_movies]
    predictions.sort(key=lambda x: x.est, reverse=True)
    
    top_n_ids = [pred.iid for pred in predictions[:n]]
    rec_df = movies[movies['movieId'].isin(top_n_ids)][['movieId', 'title', 'genres']]
    rec_df = rec_df.set_index('movieId').loc[top_n_ids].reset_index()
    return rec_df

# --- UI Layout ---
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    user_id_input = st.number_input("User ID (try 1, 12, or 99999):", min_value=1, step=1, value=1)
    discover_btn = st.button("Discover Movies", use_container_width=True)

if discover_btn:
    st.divider()
    
    with st.spinner("Analyzing your viewing history..."):
        user_row = user_segments[user_segments['userId'] == user_id_input]
        
        strategy_used = ""
        cluster_info = ""
        
        if user_row.empty:
            cluster_info = "New User (No cluster)"
            strategy_used = "Popularity (Cold Start)"
            recs = get_popular_movies(6)
        else:
            cluster_id = int(user_row.iloc[0]['cluster'])
            cluster_info = f"Cluster {cluster_id}"
            user_history = ratings[ratings['userId'] == user_id_input]
            
            if len(user_history) < 30:
                top_movie_id = user_history.sort_values(by='rating', ascending=False).iloc[0]['movieId']
                top_movie_title = movies[movies['movieId'] == top_movie_id].iloc[0]['title']
                strategy_used = f"Content-Based (Similar to *{top_movie_title}*)"
                recs = get_content_recommendations(top_movie_title, 6)
            else:
                strategy_used = "Collaborative Filtering (SVD - Community based)"
                recs = get_collaborative_recommendations(user_id_input, 6)
                
    # Display Meta Information
    st.info(f"**Segment:** {cluster_info} | **Algorithm Routed:** {strategy_used}")
    
    # Display Cards in a Grid
    st.subheader("Your Personalized Recommendations")
    
    cols = st.columns(3)
    
    for i, row in recs.iterrows():
        with cols[i % 3]:
            title = row['title']
            genres = row['genres'].split('|')
            genres_html = " ".join([f"<span class='genre-tag'>{g}</span>" for g in genres])
            
            # Simple card HTML
            card_html = f"""
            <div class="movie-card">
                <div style="font-size: 3rem; margin-bottom: 10px;">🍿</div>
                <h4 style="margin-bottom: 15px;">{title}</h4>
                <div>{genres_html}</div>
            </div>
            """
            st.markdown(card_html, unsafe_allow_html=True)
