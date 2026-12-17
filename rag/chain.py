
import os
import re

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

from langchain.retrievers import ContextualCompressionRetriever

from langchain.retrievers.document_compressors import (
    CrossEncoderReranker
)

from langchain_community.cross_encoders import (
    HuggingFaceCrossEncoder
)

from rag.embedder import (
    get_vectorstore,
    get_hybrid_retriever,
    find_source_in_question,
    TOP_K
)


load_dotenv()


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker_instance = None


# ==========================================
# PROMPT
# ==========================================

QA_PROMPT = PromptTemplate.from_template(
    """
You are a precise document question-answering assistant.

Answer using ONLY the information in the provided context.

IMPORTANT RULES:

1. Do not use outside knowledge.
2. Do not invent facts or missing policy details.
3. If the question explicitly identifies a document,
   answer only from that document's retrieved context.
4. If the context contains conflicting policies,
   do not combine them into one answer.
5. If multiple policies are present and no specific
   document is requested, identify which document
   supports each relevant figure.
6. Answer the exact question being asked.
7. Keep the answer concise and clear.

If the answer is not available in the context,
respond exactly:

"I don't have enough information to answer that."

Context:
{context}

Question:
{question}

Answer:
"""
)


# ==========================================
# MEMORY
# ==========================================

def create_memory():

    return ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )


# ==========================================
# RERANKER
# ==========================================

def get_reranker():

    global _reranker_instance

    if _reranker_instance is None:

        cross_encoder = HuggingFaceCrossEncoder(
            model_name=RERANKER_MODEL,
            model_kwargs={
                "device": "cpu"
            }
        )

        _reranker_instance = CrossEncoderReranker(
            model=cross_encoder,
            top_n=TOP_K
        )

    return _reranker_instance


# ==========================================
# BUILD RAG CHAIN
# ==========================================

def build_chain(memory, workspace_id, source_filename=None):

    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    # Step 1: Select the appropriate retriever.
    if source_filename is None:

        hybrid_retriever = get_hybrid_retriever(workspace_id)

    else:

        hybrid_retriever = get_hybrid_retriever(
            workspace_id,
            source_filename=source_filename
        )

    if hybrid_retriever is None:

        raise ValueError(
            "No documents available for retrieval."
        )

    # Step 2: Rerank retrieved candidates.
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=get_reranker(),
        base_retriever=hybrid_retriever
    )

    # Step 3: Build conversational RAG chain.
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=compression_retriever,
        memory=memory,
        combine_docs_chain_kwargs={
            "prompt": QA_PROMPT
        },
        return_source_documents=True,
        output_key="answer",
        verbose=False
    )

    return chain


# ==========================================
# CHECK EXPLICIT FILENAME
# ==========================================

def get_requested_source(question, workspace_id):

    """
    Returns:
        (filename, error)

    If no filename is mentioned:
        (None, None)

    If a filename exists:
        (filename, None)

    If a filename is mentioned but unavailable:
        (None, error)
    """

    filename_pattern = (
        r"\b[\w.-]+\.(?:pdf|docx|txt)\b"
    )

    mentioned = re.search(
        filename_pattern,
        question,
        flags=re.IGNORECASE
    )

    if not mentioned:
        return None, None

    filename = find_source_in_question(question, workspace_id)

    if filename is None:

        return None, (
            "The requested document was not found "
            "in the uploaded documents."
        )

    return filename, None


# ==========================================
# FORMAT CITATIONS
# ==========================================

def format_sources(source_documents):

    seen = set()
    sources = []

    for doc in source_documents:

        raw_source = doc.metadata.get(
            "source",
            "unknown"
        )

        filename = os.path.basename(raw_source)

        page = doc.metadata.get("page")

        clean_content = " ".join(
            doc.page_content.split()
        )

        if not clean_content:
            continue

        normalized_content = clean_content.lower()

        if page is not None:

            key = (
                filename,
                page
            )

        else:

            key = (
                filename,
                None,
                normalized_content
            )

        if key in seen:
            continue

        seen.add(key)

        excerpt = clean_content[:200]

        if len(clean_content) > 200:
            excerpt += "..."

        sources.append({
            "filename": filename,
            "page": (
                page + 1
                if page is not None
                else None
            ),
            "excerpt": excerpt
        })

    return sources


# ==========================================
# DEBUG RETRIEVED CHUNKS
# ==========================================

def print_retrieved_chunks(source_documents):

    print(
        "\n========== RETRIEVED SOURCE CHUNKS =========="
    )

    for index, doc in enumerate(source_documents):

        print(f"\nCHUNK {index + 1}")

        print("METADATA:", doc.metadata)

        print(
            "CONTENT:",
            doc.page_content[:400]
        )

    print(
        "\n=============================================\n"
    )


# ==========================================
# NORMAL QUESTION ANSWERING
# ==========================================

def ask(question: str, memory, workspace_id) -> dict:

    vectorstore = get_vectorstore()

    from rag.embedder import _require_workspace
    _require_workspace(workspace_id)
    if not vectorstore._collection.get(where={"workspace_id": workspace_id}, include=["metadatas"]).get("ids"):

        raise ValueError(
            "No documents uploaded yet. "
            "Please upload a PDF, DOCX, or TXT file first."
        )

    # Step 1: Identify explicitly requested source.
    source_filename, source_error = get_requested_source(
        question, workspace_id
    )

    if source_error:

        return {
            "answer": source_error,
            "sources": []
        }

    # Step 2: Build the chain using the selected source.
    if source_filename is None:

        chain = build_chain(memory, workspace_id)

    else:

        chain = build_chain(
            memory,
            workspace_id,
            source_filename=source_filename
        )

    # Step 3: Execute retrieval and generation.
    result = chain.invoke({
        "question": question
    })

    source_documents = result.get(
        "source_documents",
        []
    )

    print_retrieved_chunks(source_documents)

    return {
        "answer": result["answer"],
        "sources": format_sources(source_documents)
    }


# ==========================================
# STREAMING QUESTION ANSWERING
# ==========================================

def ask_stream(question: str, memory, workspace_id):

    vectorstore = get_vectorstore()

    from rag.embedder import _require_workspace
    _require_workspace(workspace_id)
    if not vectorstore._collection.get(where={"workspace_id": workspace_id}, include=["metadatas"]).get("ids"):

        yield {
            "error": (
                "No documents uploaded yet. "
                "Please upload a file first."
            )
        }

        return

    try:

        source_filename, source_error = get_requested_source(
            question, workspace_id
        )

        if source_error:

            yield {
                "error": source_error
            }

            return

        if source_filename is None:

                chain = build_chain(memory, workspace_id)

        else:

                chain = build_chain(
                    memory,
                    workspace_id,
                    source_filename=source_filename
                )

        source_documents = []

        for chunk in chain.stream({
            "question": question
        }):

            if "source_documents" in chunk:

                source_documents = chunk[
                    "source_documents"
                ]

            token = chunk.get("answer", "")

            if token:

                yield {
                    "token": token
                }

        yield {
            "done": True,
            "sources": format_sources(
                source_documents
            )
        }

    except Exception as e:

        print(
            f"Streaming error: {e}"
        )

        yield {
            "error": (
                "Unable to process your question."
            )
        }
