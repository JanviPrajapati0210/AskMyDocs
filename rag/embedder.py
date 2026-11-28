import os
import shutil

import chromadb

from langchain_community.embeddings import (
    HuggingFaceEmbeddings
)

from langchain_community.vectorstores import Chroma

from langchain_community.retrievers import (
    BM25Retriever
)

from langchain.retrievers import EnsembleRetriever

from langchain_core.documents import Document


CHROMA_DIR = "chroma_db"

COLLECTION = "rag_documents"

EMBED_MODEL = "all-MiniLM-L6-v2"

TOP_K = 4


# Cached embedding model
_embeddings_instance = None

# Cached hybrid retriever
_hybrid_retriever = None


def get_embeddings():
    """
    Loads and caches the HuggingFace embedding model.
    """

    global _embeddings_instance

    if _embeddings_instance is None:

        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,

            model_kwargs={
                "device": "cpu"
            },

            encode_kwargs={
                "normalize_embeddings": True
            }
        )

    return _embeddings_instance


def get_vectorstore():
    """
    Creates or connects to the persistent ChromaDB store.
    """

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION,

        embedding_function=embeddings,

        persist_directory=CHROMA_DIR
    )

    return vectorstore


def refresh_hybrid_retriever():
    """
    Loads all stored chunks from ChromaDB.

    Creates:
        1. BM25 keyword retriever
        2. Vector semantic retriever
        3. Ensemble retriever

    The EnsembleRetriever combines rankings using
    reciprocal-rank fusion.
    """

    global _hybrid_retriever

    vectorstore = get_vectorstore()

    stored_data = vectorstore._collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    contents = stored_data.get("documents") or []

    metadatas = stored_data.get("metadatas") or []

    documents = []

    for content, metadata in zip(
        contents,
        metadatas
    ):

        if content and content.strip():

            documents.append(
                Document(
                    page_content=content,

                    metadata=metadata or {}
                )
            )

    if not documents:

        _hybrid_retriever = None

        return None

    # Keyword-based retrieval
    bm25_retriever = BM25Retriever.from_documents(
        documents
    )

    bm25_retriever.k = TOP_K

    # Semantic/vector retrieval
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": TOP_K
        }
    )

    # Combine retrieval methods
    _hybrid_retriever = EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            vector_retriever
        ],

        weights=[
            0.5,
            0.5
        ]
    )

    print(
        f"Hybrid retriever ready with "
        f"{len(documents)} chunks"
    )

    return _hybrid_retriever


def get_hybrid_retriever():
    """
    Returns the cached hybrid retriever.

    Builds it when it does not exist.
    """

    global _hybrid_retriever

    if _hybrid_retriever is None:

        return refresh_hybrid_retriever()

    return _hybrid_retriever


def add_documents(chunks):
    """
    Adds document chunks to ChromaDB.

    Refreshes the BM25 retriever after insertion
    so both retrievers use the updated corpus.
    """

    vectorstore = get_vectorstore()

    vectorstore.add_documents(chunks)

    refresh_hybrid_retriever()

    print(
        f"Added {len(chunks)} chunks to ChromaDB"
    )

    return vectorstore


def search(query: str, k: int = TOP_K):
    """
    Performs vector-only similarity search.

    Kept for baseline comparison and evaluation.
    """

    vectorstore = get_vectorstore()

    return vectorstore.similarity_search_with_score(
        query,
        k=k
    )


def reset_vectorstore():
    """
    Removes the persistent ChromaDB directory.

    Note:
        This currently resets the shared database.
        User-specific document isolation is planned
        for a later development phase.
    """

    global _hybrid_retriever

    if os.path.exists(CHROMA_DIR):

        shutil.rmtree(CHROMA_DIR)

        print("ChromaDB cleared.")

    _hybrid_retriever = None