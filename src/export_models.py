import pandas as pd
from surprise import Dataset, Reader, SVD
import pickle
import os

def export_models():
    print("Loading data...")
    ratings = pd.read_csv('data/ml-latest-small/ratings.csv')
    
    print("Setting up Surprise dataset...")
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    
    print("Training SVD model on full dataset (this may take a few seconds)...")
    trainset = data.build_full_trainset()
    svd = SVD(n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
    svd.fit(trainset)
    
    # Create models directory if it doesn't exist
    os.makedirs('data/models', exist_ok=True)
    
    print("Exporting model to data/models/svd_model.pkl...")
    with open('data/models/svd_model.pkl', 'wb') as f:
        pickle.dump(svd, f)
        
    print("Model exported successfully!")

if __name__ == "__main__":
    export_models()
