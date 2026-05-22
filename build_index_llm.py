import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from openai import OpenAI
import os
import time

class ProxyEmbeddings(Embeddings):
    def __init__(self):
        self.client = OpenAI()

    def embed_documents(self, texts):
        embeddings = []
        for text in texts:
            # Using a small trick: if embedding endpoint is not available, 
            # we might need to use a local one or find another way.
            # Let's try the embedding endpoint first.
            try:
                resp = self.client.embeddings.create(input=[text], model="text-embedding-3-small")
                embeddings.append(resp.data[0].embedding)
            except Exception as e:
                print(f"Embedding error: {e}")
                # Fallback to a dummy embedding if it fails, but this is not ideal
                return None
        return embeddings

    def embed_query(self, text):
        resp = self.client.embeddings.create(input=[text], model="text-embedding-3-small")
        return resp.data[0].embedding

def build_index():
    df = pd.read_csv("arxiv_cs_papers.csv")
    documents = []
    for _, row in df.iterrows():
        content = f"Title: {row['title']}\n\nSummary: {row['summary']}"
        metadata = {"id": str(row["id"]), "title": str(row["title"]), "pdf_url": str(row["pdf_url"])}
        documents.append(Document(page_content=content, metadata=metadata))
    
    embeddings = ProxyEmbeddings()
    # Test one embedding
    test = embeddings.embed_documents(["test"])
    if test is None:
        print("Proxy embedding failed. Using a simple TF-IDF or similar is not supported by FAISS easily.")
        return

    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local("faiss_index")
    print("FAISS index built.")

if __name__ == "__main__":
    build_index()
