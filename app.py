import streamlit as st
import pandas as pd
import pickle
from groq import Groq
import os
import plotly.graph_objects as go
import networkx as nx
import re
from dotenv import load_dotenv

load_dotenv()
# ── Groq client ──────────────────────────────────────────────────────────────
# Set GROQ_API_KEY in your environment (or .env) before running.
# Get a free key at https://console.groq.com
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

GROQ_MODEL = "llama-3.3-70b-versatile"   # Free tier; alternatives: mixtral-8x7b-32768, gemma2-9b-it

# ── Index loader ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_index():
    with open("tfidf_index.pkl", "rb") as f:
        return pickle.load(f)

vectorizer, tfidf_matrix, df = load_index()

# ── RAG helpers ───────────────────────────────────────────────────────────────
def search_papers(query: str, top_k: int = 5) -> pd.DataFrame:
    query_vec = vectorizer.transform([query])
    scores = (tfidf_matrix * query_vec.T).toarray().flatten()
    top_idx = scores.argsort()[-top_k:][::-1]
    return df.iloc[top_idx]


def build_context(papers: pd.DataFrame) -> str:
    rows = []
    for _, row in papers.iterrows():
        rows.append(f"Title: {row['title']}\nSummary: {row['summary']}")
    return "\n\n---\n\n".join(rows)


def generate_explanation(query: str, context: str, history: list[dict]) -> str:
    system_prompt = (
        "You are a world-class Computer Science researcher and educator. "
        "Your job is to give clear, accurate, and insightful answers about CS research topics. "
        "When relevant research papers are provided in the context, cite them by title. "
        "If the context does not contain enough information, draw on your general knowledge and say so. "
        "Use markdown formatting: headers, bold, bullet lists, and code blocks where helpful."
    )

    # Build the message list: system + conversation history + current RAG user turn
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)          # prior turns (role/content dicts)
    messages.append({
        "role": "user",
        "content": (
            f"## Relevant Research Papers\n\n{context}\n\n"
            f"---\n\n## User Question\n\n{query}"
        ),
    })

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.4,
        max_tokens=1024,
    )
    return response.choices[0].message.content


# ── Concept graph ─────────────────────────────────────────────────────────────
def extract_concepts(text: str, n: int = 8) -> list[str]:
    """Extract likely technical concepts from the LLM response."""
    # Bold markdown phrases are usually key terms
    bold = re.findall(r"\*\*(.+?)\*\*", text)
    # Also grab capitalised multi-word phrases
    caps = re.findall(r"\b([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)+)\b", text)
    combined = list(dict.fromkeys(bold + caps))  # deduplicate, preserve order
    return combined[:n] if combined else ["AI", "Machine Learning", "Neural Networks"]


def render_concept_graph(concepts: list[str]) -> go.Figure:
    G = nx.Graph()
    center = concepts[0]
    for c in concepts[1:]:
        G.add_edge(center, c)

    pos = nx.spring_layout(G, seed=42)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]; edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=1.5, color="#6366f1"),
        hoverinfo="none", mode="lines"
    )

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    colors = ["#7c3aed" if n == center else "#06b6d4" for n in G.nodes()]

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        text=list(G.nodes()),
        textposition="bottom center",
        textfont=dict(size=11),
        marker=dict(size=22, color=colors, line=dict(width=2, color="white")),
        hoverinfo="text",
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            hovermode="closest",
            margin=dict(b=20, l=5, r=5, t=20),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=380,
        ),
    )
    return fig


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="arXiv CS Expert",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stChatMessage { border-radius: 12px; }
    code { background: #1e1e2e; color: #cdd6f4; padding: 2px 6px; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 Paper Search")
    st.caption(f"Powered by **{GROQ_MODEL}** via Groq (free tier)")
    st.divider()

    search_query = st.text_input("Search papers by topic:", placeholder="e.g. diffusion models")
    top_k_slider = st.slider("Results to show", 3, 10, 5)

    if search_query:
        results = search_papers(search_query, top_k=top_k_slider)
        for _, row in results.iterrows():
            st.markdown(f"**[{row['title']}]({row['pdf_url']})**")
            st.caption(f"👤 {row['authors']}")
            with st.expander("Abstract"):
                st.write(row["summary"])
            st.divider()

    st.divider()
    if st.button("🗑️ Clear chat history"):
        st.session_state.messages = []
        st.rerun()

# ── Main chat ─────────────────────────────────────────────────────────────────
st.title("🎓 arXiv CS Expert Chatbot")
st.markdown(
    "Ask complex questions about **Computer Science research**. "
    "The bot retrieves relevant arXiv papers and uses an open-source LLM to explain them."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "graph" in msg:
            st.plotly_chart(msg["graph"], use_container_width=True, key=msg.get("graph_key"))

# New user input
if user_input := st.chat_input("Ask me anything about CS research..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching papers & generating answer…"):
            # RAG: retrieve context
            papers = search_papers(user_input, top_k=4)
            context = build_context(papers)

            # Pass only the text history (no graph objects) to the LLM
            llm_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]   # exclude the just-added user turn
            ]

            answer = generate_explanation(user_input, context, llm_history)

        st.markdown(answer)

        # Show concept graph when the query is conceptual
        trigger_words = {"explain", "visualize", "concept", "compare", "how", "what", "why", "difference"}
        show_graph = any(w in user_input.lower() for w in trigger_words)
        graph_obj = None

        if show_graph:
            concepts = extract_concepts(answer)
            if len(concepts) >= 2:
                st.subheader("🕸️ Concept Map")
                graph_obj = render_concept_graph(concepts)
                graph_key = f"graph_{len(st.session_state.messages)}"
                st.plotly_chart(graph_obj, use_container_width=True, key=graph_key)

        # Show cited papers
        with st.expander("📄 Retrieved Papers Used as Context"):
            for _, row in papers.iterrows():
                st.markdown(f"- **[{row['title']}]({row['pdf_url']})**")

        # Persist message with optional graph
        entry = {"role": "assistant", "content": answer}
        if graph_obj:
            entry["graph"] = graph_obj
            entry["graph_key"] = f"graph_{len(st.session_state.messages)}_replay"
        st.session_state.messages.append(entry)