import json
import os
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .embeddings import get_embeddings


def _safe_chunk_config(chunk_size, chunk_overlap):
    chunk_size = max(1, int(chunk_size))
    chunk_overlap = max(0, int(chunk_overlap))

    if chunk_overlap >= chunk_size:              ## It **sanitizes/validates** the chunk size and overlap values before use.
        chunk_overlap = chunk_size - 1

    return chunk_size, chunk_overlap


def _chunk_text(text):
    chunk_size_words = os.getenv("RAG_CHUNK_SIZE_WORDS")
    chunk_overlap_words = os.getenv("RAG_CHUNK_OVERLAP_WORDS")

    if chunk_size_words is not None or chunk_overlap_words is not None:
        chunk_size, chunk_overlap = _safe_chunk_config(
            chunk_size_words or "260",
            chunk_overlap_words or "40",
        )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=lambda value: max(1, len(value.split())),
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    else:
        chunk_size, chunk_overlap = _safe_chunk_config(
            os.getenv("RAG_CHUNK_SIZE_TOKENS", "380"),
            os.getenv("RAG_CHUNK_OVERLAP_TOKENS", "80"),
        )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Approximation: ~4 chars/token for English text.
            length_function=lambda value: max(1, len(value) // 4),
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    chunks = splitter.split_text(text)
    return chunks or [text]


def load_documents():

    with open("data/docs.json") as f:
        data = json.load(f)

    docs = []

    for doc_index, item in enumerate(data):
        title = item["title"]
        content = item["content"]
        chunks = _chunk_text(content)

        for chunk_index, chunk in enumerate(chunks):
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "title": title,
                        "doc_index": doc_index,
                        "chunk_index": chunk_index,
                        "chunk_count": len(chunks),
                    }
                )
            )

    return docs


def _distance_config():
    metric = os.getenv("RAG_DISTANCE_METRIC", "cosine").strip().lower()

    if metric in {"dot", "dot_product", "inner_product", "ip"}:
        return DistanceStrategy.MAX_INNER_PRODUCT, False

    if metric in {"cosine", "cos"}:
        return DistanceStrategy.EUCLIDEAN_DISTANCE, True

    return DistanceStrategy.EUCLIDEAN_DISTANCE, False


def create_vector_store():

    docs = load_documents()

    embeddings = get_embeddings()
    distance_strategy, normalize_l2 = _distance_config()

    vector_store = FAISS.from_documents(
        docs,
        embeddings,
        distance_strategy=distance_strategy,
        normalize_L2=normalize_l2,
    )

    return vector_store
