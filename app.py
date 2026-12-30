import pandas as pd
import nltk

df = pd.read_csv("movies.csv")
print(df.shape)
print(df.columns)
print(df.head(5))

import re
from nltk.corpus import stopwords
nltk.download('stopwords')
english = set(stopwords.words('english'))
def remove(text):
    text=text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def removestopwords(text):
    final=[]
    for i in text.split():
        if i.lower() not in english:
            final.append(i)
    return " ".join(final)


df['clean_text_advanced']=df['overview'].fillna('').apply(remove)
df['text_no_stopwords']=df['clean_text_advanced'].apply(removestopwords)
df['clean_text'] = df['text_no_stopwords'].fillna('')

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1,2))
X = vectorizer.fit_transform(df['clean_text'])
vocab = vectorizer.get_feature_names_out()
print(len(vocab))
print(X.shape)

from sklearn.metrics.pairwise import cosine_similarity
vectors = X.toarray()
Similarity = cosine_similarity(vectors) 
print(Similarity[df[df['title'].str.lower()=='avatar'].index[0]])


def recommend(item_name, top_n=5):
    idx = df[df['title'].str.lower() == item_name.lower()].index[0]
    scores = list(enumerate(Similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    return [df.iloc[i]['title'] for i, _ in scores]


for item in df['title'].dropna().head(3):
    print(recommend(item, top_n=5))


import streamlit as st

st.title("Movie Recommendation System")

selected_movie = st.selectbox("Select a movie", df['title'].dropna().unique())

if st.button("Generate Recommendations"):
    recommendations = recommend(selected_movie, top_n=5)
    st.subheader(f"Top 5 movies similar to {selected_movie}:")
    for rank, movie in enumerate(recommendations, start=1):
        st.write(f"{rank}. {movie}")
