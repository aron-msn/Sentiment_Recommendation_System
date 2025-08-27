import os
import pickle
import pandas as pd
from flask import Flask, request, render_template, jsonify
from scipy.spatial.distance import cosine
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Initialize the Flask application
app = Flask(__name__)

# Define paths for the models and data
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
REC_MODEL_PATH = os.path.join(MODEL_DIR, 'rec_model.pkl')
SENTIMENT_MODEL_PATH = os.path.join(MODEL_DIR, 'model.pkl')
TFIDF_MODEL_PATH = os.path.join(MODEL_DIR, 'tfidf_transformer.pkl')
DATA_PATH = os.path.join(MODEL_DIR, 'sample30.csv')

# Load the data and models
try:
    df_data = pd.read_csv(DATA_PATH)
    with open(REC_MODEL_PATH, 'rb') as f:
        rec_model = pickle.load(f)
    with open(SENTIMENT_MODEL_PATH, 'rb') as f:
        sentiment_model = pickle.load(f)
    with open(TFIDF_MODEL_PATH, 'rb') as f:
        tfidf_transformer = pickle.load(f)
    print("Models and data loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading a file: {e}. Please ensure all pickle and CSV files are in the same directory.")
    rec_model, sentiment_model, tfidf_transformer, df_data = None, None, None, None
except Exception as e:
    print(f"An error occurred during model loading: {e}")
    rec_model, sentiment_model, tfidf_transformer, df_data = None, None, None, None

def get_recommendations(username, n_recommendations=20):
    """
    Generates product recommendations for a given user using the loaded model.
    """
    if rec_model is None or username not in rec_model.index:
        return []

    # Get the user's ratings and sort them
    user_ratings = rec_model.loc[username].dropna()

    # Calculate item similarities
    item_similarities = cosine_similarity(rec_model.T)
    item_similarities_df = pd.DataFrame(item_similarities, index=rec_model.columns, columns=rec_model.columns)

    # Get unrated items
    unrated_items = rec_model.loc[rec_model.loc[username].isnull()].index
    
    # Predict ratings for unrated items
    predicted_ratings = {}
    for item in unrated_items:
        if item in item_similarities_df.index:
            similar_items = item_similarities_df[item].loc[user_ratings.index].sort_values(ascending=False)
            if similar_items.sum() > 0:
                predicted_rating = (similar_items * user_ratings).sum() / similar_items.sum()
                predicted_ratings[item] = predicted_rating

    # Sort and return top recommendations
    recommended_items = sorted(predicted_ratings.items(), key=lambda x: x[1], reverse=True)
    return [item for item, _ in recommended_items[:n_recommendations]]

def get_sentiment_summary(recommended_products):
    """
    Analyzes sentiment for reviews of recommended products and returns the top 5
    with the highest percentage of positive reviews.
    """
    if sentiment_model is None or tfidf_transformer is None or df_data is None:
        return []

    sentiment_results = {}
    for product_name in recommended_products:
        # Filter reviews for the current product
        product_reviews = df_data[df_data['name'] == product_name].copy()
        
        if not product_reviews.empty and 'reviews_text' in product_reviews.columns:
            # Drop any empty reviews
            product_reviews.dropna(subset=['reviews_text'], inplace=True)
            if not product_reviews.empty:
                review_texts = product_reviews['reviews_text'].tolist()
                
                # Transform text using the loaded TF-IDF vectorizer
                features = tfidf_transformer.transform(review_texts)
                
                # Predict sentiment
                predictions = sentiment_model.predict(features)
                
                # Count positive reviews
                positive_count = sum(1 for p in predictions if p == 'Positive')
                
                total_reviews = len(predictions)
                if total_reviews > 0:
                    positive_percentage = (positive_count / total_reviews) * 100
                    sentiment_results[product_name] = positive_percentage

    # Sort products by positive sentiment percentage and get the top 5
    sorted_results = sorted(sentiment_results.items(), key=lambda item: item[1], reverse=True)
    return sorted_results[:5]

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        username = request.form.get('username')
        if not username:
            return render_template('index.html', error="Please enter a username.")

        # Task 6: Recommend top 20 products
        recommended_products = get_recommendations(username)

        if not recommended_products:
            return render_template('index.html', error="No recommendations could be generated for this user.")

        # Task 7: Fine-tune recommendations with sentiment analysis
        top_5_products = get_sentiment_summary(recommended_products)

        return render_template('index.html', recommendations=top_5_products, username=username)

    # Initial GET request
    return render_template('index.html')

if __name__ == '__main__':
    # Running the app locally
    app.run(debug=True, port=int(os.environ.get("PORT", 5000)))