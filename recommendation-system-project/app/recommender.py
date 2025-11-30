import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("data/movies.csv")

# Create a combined feature column
df["features"] = df["genre"] + " " + df["keywords"] + " " + df["description"]

# Vectorize text features
vectorizer = TfidfVectorizer(stop_words='english')
feature_matrix = vectorizer.fit_transform(df["features"])

# Compute similarity matrix
similarity_matrix = cosine_similarity(feature_matrix)

def recommend(title, top_n=5):
    """Returns top N recommended movies."""
    if title not in df['title'].values:
        return ["Movie not found in database"]

    index = df[df["title"] == title].index[0]
    scores = list(enumerate(similarity_matrix[index]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]

    recommendations = [df.iloc[i[0]].title for i in sorted_scores]
    return recommendations
