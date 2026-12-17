
import os
import shutil
import hashlib
import uuid

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever

from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document


# ==========================================
# CONFIGURATION
# ==========================================

CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")

COLLECTION = "rag_documents"

EMBED_MODEL = "all-MiniLM-L6-v2"

TOP_K = 4

CANDIDATE_K = 12


# ==========================================
# CACHED INSTANCES
# ==========================================

_embeddings_instance = None
_hybrid_retrievers = {}


class WorkspaceRequiredError(ValueError):
    """Raised when a workspace-scoped operation has no owner."""


def _require_workspace(workspace_id):
    if not isinstance(workspace_id, str) or len(workspace_id) < 32:
        raise WorkspaceRequiredError("A valid workspace is required.")


# ==========================================
# EMBEDDINGS
# ==========================================

def get_embeddings():

    global _embeddings_instance

    if _embeddings_instance is None:

        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=EMBED_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings": True
            }
        )

    return _embeddings_instance


# ==========================================
# VECTOR DATABASE
# ==========================================

def get_vectorstore():

    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR
    )


# ==========================================
# DOCUMENT ID
# ==========================================

def generate_document_id(chunks):

    if not chunks:
        raise ValueError(
            "Cannot generate ID for empty document chunks."
        )

    source = chunks[0].metadata.get(
        "source",
        "unknown"
    )

    filename = os.path.basename(source).lower()

    return hashlib.sha256(
        filename.encode("utf-8")
    ).hexdigest()


# ==========================================
# LOAD STORED DOCUMENTS
# ==========================================

def load_stored_documents(workspace_id):

    _require_workspace(workspace_id)

    vectorstore = get_vectorstore()

    stored_data = vectorstore._collection.get(
        where={"workspace_id": workspace_id},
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

    return documents

# ==========================================
# GET UPLOADED DOCUMENT SUMMARY
# ==========================================

def get_document_summary(workspace_id):

    _require_workspace(workspace_id)

    vectorstore = get_vectorstore()

    stored_data = vectorstore._collection.get(
        where={"workspace_id": workspace_id},
        include=["metadatas"]
    )

    metadatas = stored_data.get("metadatas") or []

    documents = {}

    for metadata in metadatas:

        metadata = metadata or {}

        source = metadata.get("source", "Unknown")

        filename = os.path.basename(source)

        if filename not in documents:

            documents[filename] = {
                "filename": filename,
                "chunks": 0
            }

        documents[filename]["chunks"] += 1

    return {
        "total_documents": len(documents),
        "total_chunks": len(metadatas),
        "documents": list(documents.values())
    }


# ==========================================
# FIND AVAILABLE SOURCE
# ==========================================

def find_source_in_question(question, workspace_id):

    """
    Detect an explicitly mentioned document filename.

    Example:
        According to company_policy.txt,
        what is the leave allowance?

    Returns:
        company_policy.txt

    Returns None if no stored filename is mentioned.
    """

    documents = load_stored_documents(workspace_id)

    question_lower = question.lower()

    filenames = set()

    for doc in documents:

        source = doc.metadata.get("source", "")

        if source:

            filenames.add(
                os.path.basename(source)
            )

    matches = [
        filename
        for filename in filenames
        if filename.lower() in question_lower
    ]

    if not matches:
        return None

    # Prefer the longest match if filenames overlap.
    return max(matches, key=len)


# ==========================================
# BUILD HYBRID RETRIEVER
# ==========================================

def build_hybrid_retriever(
    documents,
    workspace_id,
    source_paths=None
):

    _require_workspace(workspace_id)

    if not documents:
        return None

    bm25_retriever = BM25Retriever.from_documents(
        documents
    )

    bm25_retriever.k = CANDIDATE_K

    vectorstore = get_vectorstore()

    metadata_filter = {"workspace_id": workspace_id}

    # Apply the same document restriction
    # to vector retrieval.
    if source_paths:

        if len(source_paths) == 1:

            source_filter = {
                "source": source_paths[0]
            }

        else:

            source_filter = {
                "source": {
                    "$in": source_paths
                }
            }

        metadata_filter = {"$and": [metadata_filter, source_filter]}

    search_kwargs = {"k": CANDIDATE_K, "filter": metadata_filter}

    vector_retriever = vectorstore.as_retriever(
        search_kwargs=search_kwargs
    )

    return EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            vector_retriever
        ],
        weights=[
            0.5,
            0.5
        ]
    )


# ==========================================
# REFRESH GENERAL HYBRID RETRIEVER
# ==========================================

def refresh_hybrid_retriever(workspace_id):

    _require_workspace(workspace_id)
    global _hybrid_retrievers
    documents = load_stored_documents(workspace_id)

    if not documents:

        _hybrid_retrievers.pop(workspace_id, None)

        print(
            "Hybrid retriever unavailable: "
            "No documents found."
        )

        return None

    retriever = build_hybrid_retriever(
        documents, workspace_id
    )
    _hybrid_retrievers[workspace_id] = retriever

    print(
        f"Hybrid retriever ready: "
        f"{len(documents)} document chunks"
    )

    return retriever


# ==========================================
# GET HYBRID RETRIEVER
# ==========================================

def get_hybrid_retriever(workspace_id, source_filename=None):

    _require_workspace(workspace_id)

    global _hybrid_retrievers

    # Normal retrieval across all documents.
    if source_filename is None:

        if workspace_id not in _hybrid_retrievers:

            return refresh_hybrid_retriever(workspace_id)

        return _hybrid_retrievers[workspace_id]

    # Document-specific retrieval.
    all_documents = load_stored_documents(workspace_id)

    filtered_documents = []

    source_paths = set()

    for doc in all_documents:

        source = doc.metadata.get(
            "source",
            ""
        )

        filename = os.path.basename(source)

        if filename.lower() == source_filename.lower():

            filtered_documents.append(doc)
            source_paths.add(source)

    if not filtered_documents:

        print(
            f"No chunks found for source: "
            f"{source_filename}"
        )

        return None

    print(
        f"Source-filtered retrieval: "
        f"{source_filename} "
        f"({len(filtered_documents)} chunks)"
    )

    return build_hybrid_retriever(
        filtered_documents,
        workspace_id,
        source_paths=list(source_paths)
    )


# ==========================================
# ADD OR REPLACE DOCUMENTS
# ==========================================


def add_documents(chunks, workspace_id, document_id=None):

    _require_workspace(workspace_id)

    if not chunks:
        return get_vectorstore()

    vectorstore = get_vectorstore()
    collection = vectorstore._collection

    if document_id is None:
        document_id = uuid.uuid4().hex

    # Identify the uploaded filename.
    source = chunks[0].metadata.get("source", "")
    filename = os.path.basename(source).lower()

    # Find ALL existing records for this filename.
    # This also catches older records without document_id.
    stored_data = collection.get(
        where={"workspace_id": workspace_id},
        include=["metadatas"]
    )

    existing_ids = stored_data.get("ids", [])
    existing_metadatas = stored_data.get("metadatas") or []

    ids_to_delete = []

    for stored_id, metadata in zip(
        existing_ids,
        existing_metadatas
    ):

        metadata = metadata or {}

        stored_source = metadata.get("source", "")
        stored_filename = os.path.basename(
            stored_source
        ).lower()

        if stored_filename == filename and metadata.get("workspace_id") == workspace_id:
            ids_to_delete.append(stored_id)

    # Remove old and legacy chunks.
    if ids_to_delete:

        collection.delete(
            ids=ids_to_delete
        )

        print(
            f"Removed {len(ids_to_delete)} existing chunks "
            f"for {filename}"
        )

    # Add document identifiers to new chunks.
    for index, chunk in enumerate(chunks):

        chunk.metadata["document_id"] = document_id
        chunk.metadata["workspace_id"] = workspace_id
        chunk.metadata["chunk_id"] = index

    # Insert fresh chunks.
    ids = [hashlib.sha256(f"{workspace_id}:{document_id}:{i}".encode()).hexdigest() for i in range(len(chunks))]
    vectorstore.add_documents(chunks, ids=ids)

    # Rebuild hybrid retrieval index.
    refresh_hybrid_retriever(workspace_id)

    print(
        f"Added {len(chunks)} fresh chunks "
        f"for {filename}"
    )

    return vectorstore


# ==========================================
# VECTOR SEARCH
# ==========================================

def search(query: str, k: int = TOP_K):

    vectorstore = get_vectorstore()

    return vectorstore.similarity_search_with_score(
        query,
        k=k
    )


# ==========================================
# DELETE DOCUMENT
# ==========================================

def delete_document(document_id: str, workspace_id: str):

    _require_workspace(workspace_id)

    if not document_id:

        raise ValueError(
            "document_id is required."
        )

    vectorstore = get_vectorstore()

    collection = vectorstore._collection

    existing = collection.get(
        where={
            "$and": [{"document_id": document_id}, {"workspace_id": workspace_id}]
        },
        include=[
            "metadatas"
        ]
    )

    existing_ids = existing.get("ids", [])

    if not existing_ids:
        return 0

    collection.delete(ids=existing_ids)

    refresh_hybrid_retriever(workspace_id)

    print(
        f"Deleted {len(existing_ids)} chunks "
        f"for document {document_id[:10]}"
    )

    return len(existing_ids)


# ==========================================
# RESET VECTOR DATABASE
# ==========================================

def reset_workspace(workspace_id):

    _require_workspace(workspace_id)

    global _hybrid_retrievers

    vectorstore = get_vectorstore()
    existing = vectorstore._collection.get(where={"workspace_id": workspace_id}, include=["metadatas"])
    ids = existing.get("ids", [])
    if ids:
        vectorstore._collection.delete(ids=ids)
    _hybrid_retrievers.pop(workspace_id, None)
    refresh_hybrid_retriever(workspace_id)
