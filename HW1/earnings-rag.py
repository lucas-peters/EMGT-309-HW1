import os
import time
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
import re
import streamlit as st
from typing import Any

@st.cache_resource
def load_embeddings():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    if os.path.exists("faiss_index"):
        print("Loading existing index...")
        return FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

    t0 = time.time()
    print("Loading dataset...")
    ds = load_dataset("kurry/sp500_earnings_transcripts", split="train")
    print(f"  dataset loaded in {time.time()-t0:.1f}s")

    t0 = time.time()
    print("Filtering...")
    filtered = ds.filter(lambda x: x["year"] == 2024 and x["content"])
    print(f"  filtered to {len(filtered)} rows in {time.time()-t0:.1f}s")

    seen = set()
    sampled_rows = []
    for row in filtered:
        if row["symbol"] not in seen:
            seen.add(row["symbol"])
            sampled_rows.append(row)
        if len(seen) >= 30:
            break
    print(f"Sampled {len(sampled_rows)} transcripts from {len(seen)} companies")

    docs = [
        Document(
            page_content=row["content"],
            metadata={k: row[k] for k in ("symbol", "company_name", "year", "quarter", "date")},
        )
        for row in sampled_rows
    ]

    splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=50)
    t0 = time.time()
    print(f"Splitting {len(docs)} docs...")
    chunks = splitter.split_documents(docs)
    print(f"  got {len(chunks)} chunks in {time.time()-t0:.1f}s")

    t0 = time.time()
    print(f"Embedding {len(chunks)} chunks...")
    vector_store = FAISS.from_documents(chunks, embeddings)
    print(f"  embedded in {time.time()-t0:.1f}s")

    vector_store.save_local("faiss_index")
    return vector_store

def get_tickers(vector_store):
    tickers = {doc.metadata["symbol"] for doc in vector_store.docstore._dict.values()}
    return sorted(tickers)

def run_app():
    st.title("Earnings Call RAG")
    vector_store = load_embeddings()
    tickers = get_tickers(vector_store)
    st.sidebar.write(f"**Embedded tickers ({len(tickers)}):**")
    st.sidebar.write(", ".join(tickers))
    llm = ChatOllama(model="gemma4:26b")
    prompt = ChatPromptTemplate.from_template(
        """Answer the question based only on the context below.
        <context>
        {context}
        </context>
        Question: {input}"""
    )

    user_prompt = st.text_input("Ask a question about stock evaluations and earnings calls")
    if user_prompt:
        # DEBUG
        test = vector_store.similarity_search("earnings", k=3, filter={"symbol": "AAPL"})
        st.write(f"Direct filter test: {len(test)} results")
        if test:
            st.write(f"First result metadata: {test[0].metadata}")
        known = set(tickers)
        match = re.search(r"\b([A-Z]{1,5})\b", user_prompt)
        search_kwargs = {"k": 10}
        search_kwargs: dict[str, Any] = {"k": 5, "fetch_k": 200}
        if match and match.group(1) in known:
            search_kwargs["filter"] = {"symbol": match.group(1)}
            st.caption(f"Filtering to ticker: {match.group(1)}")
            st.caption(f"Filtering to ticker: {match.group(1)}")

        document_chain = create_stuff_documents_chain(llm, prompt)
        retriever = vector_store.as_retriever(search_kwargs=search_kwargs)
        retrieval_chain = create_retrieval_chain(retriever, document_chain)
        start = time.process_time()
        response = retrieval_chain.invoke({"input": user_prompt})
        st.write(f"Response time: {time.process_time() - start:.2f}s")
        st.write(response["answer"])

if __name__ == "__main__":
    run_app()
