import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

def build_index():
    df = pd.read_csv("arxiv_cs_papers.csv")
    df['combined'] = df['title'] + " " + df['summary']
    
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df['combined'])
    
    with open("tfidf_index.pkl", "wb") as f:
        pickle.dump((vectorizer, tfidf_matrix, df), f)
    
    print("Keyword index built and saved to tfidf_index.pkl")

if __name__ == "__main__":
    build_index()
