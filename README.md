# Deploy link
https://movie-recommandation-system-xr9g.onrender.com/

# Content-Based Movie Recommendation System

A content-based movie recommendation system built with Python, Scikit-learn, NLTK, and Streamlit. It recommends similar movies by analyzing plot overviews using TF-IDF vectorization and cosine similarity.

## Features
- **Text Preprocessing:** Cleans raw movie overviews by lowercasing, removing HTML tags, URLs, email addresses, punctuation, numbers, and English stopwords.
- **TF-IDF Vectorization:** Converts cleaned plot descriptions into numerical feature vectors (`max_features=500`, `ngram_range=(1, 2)`).
- **Cosine Similarity:** Measures similarity between movie vectors to rank and return the top 5 closest titles.
- **Streamlit Web Interface:** Interactive dropdown selector and button to generate movie recommendations.

## Project Structure
```text
├── app.py              # Main application and recommendation logic
├── movie.csv           # Movie dataset (must include 'title' and 'overview' columns)
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
