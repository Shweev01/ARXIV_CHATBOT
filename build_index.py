import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import os

def build_index():
    if not os.path.exists("arxiv_cs_papers.csv"):
        print("Error: arxiv_cs_papers.csv not found.")
        return

    df = pd.read_csv("arxiv_cs_papers.csv")
    
    documents = []
    for _, row in df.iterrows():
        content = f"Title: {row['title']}\n\nSummary: {row['summary']}"
        metadata = {
            "id": str(row["id"]),
            "title": str(row["title"]),
            "pdf_url": str(row["pdf_url"]),
            "authors": str(row["authors"])
        }
        documents.append(Document(page_content=content, metadata=metadata))
    
    # Use a lightweight local model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(documents, embeddings)
    
    vectorstore.save_local("faiss_index")
    print("FAISS index built and saved to faiss_index folder")

if __name__ == "__main__":
    build_index()
