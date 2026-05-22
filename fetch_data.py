import arxiv
import pandas as pd

def fetch_cs_papers(max_results=100):
    search = arxiv.Search(
        query="cat:cs.AI OR cat:cs.LG OR cat:cs.CL",
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )
    
    papers = []
    for result in search.results():
        papers.append({
            "id": result.entry_id,
            "title": result.title,
            "summary": result.summary,
            "authors": [author.name for author in result.authors],
            "published": result.published,
            "pdf_url": result.pdf_url,
            "primary_category": result.primary_category,
            "categories": result.categories
        })
    
    df = pd.DataFrame(papers)
    df.to_csv("arxiv_cs_papers.csv", index=False)
    print(f"Fetched {len(df)} papers and saved to arxiv_cs_papers.csv")

if __name__ == "__main__":
    fetch_cs_papers(200)
