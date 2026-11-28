import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain.chains import (
    ConversationalRetrievalChain
)

from langchain.memory import (
    ConversationBufferMemory
)

from langchain.prompts import PromptTemplate

from rag.embedder import get_vectorstore


load_dotenv()


# Custom RAG prompt
QA_PROMPT = PromptTemplate.from_template(
    """
You are a helpful assistant.

Answer the question using ONLY the context below.

If the answer is not available in the context,
say:

"I don't have enough information to answer that."

Do NOT make up information.

Be concise and clear.

Context:
{context}

Question:
{question}

Answer:
"""
)


def create_memory():
    """
    Creates a new conversation memory object.

    The memory stores previous user questions
    and assistant answers.
    """

    return ConversationBufferMemory(
        memory_key="chat_history",

        return_messages=True,

        output_key="answer"
    )


def build_chain(memory):
    """
    Builds the ConversationalRetrievalChain.

    Current retrieval method:
        Vector similarity search.

    Hybrid retrieval integration is planned
    for Phase 2.
    """

    llm = ChatGroq(
        model="openai/gpt-oss-20b",

        temperature=0,

        api_key=os.getenv("GROQ_API_KEY")
    )

    vectorstore = get_vectorstore()

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 4
        }
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,

        retriever=retriever,

        memory=memory,

        combine_docs_chain_kwargs={
            "prompt": QA_PROMPT
        },

        return_source_documents=True,

        output_key="answer",

        verbose=False
    )

    return chain


def ask(question: str, memory) -> dict:
    """
    Executes a conversational RAG query.

    Returns:
        {
            "answer": "...",
            "sources": [...]
        }
    """

    vectorstore = get_vectorstore()

    if vectorstore._collection.count() == 0:

        raise ValueError(
            "No documents uploaded yet. "
            "Please upload a PDF, DOCX, or TXT file first."
        )

    chain = build_chain(memory)

    result = chain.invoke({
        "question": question
    })

    seen = set()

    sources = []

    for doc in result.get(
        "source_documents",
        []
    ):

        raw_source = doc.metadata.get(
            "source",
            "unknown"
        )

        filename = os.path.basename(raw_source)

        page = doc.metadata.get(
            "page",
            None
        )

        content = doc.page_content.strip()

        clean_content = " ".join(
            content.split()
        )

        excerpt = clean_content[:120]

        if len(clean_content) > 120:

            excerpt += "..."

        key = f"{filename}_{page}"

        if key in seen:

            continue

        seen.add(key)

        sources.append({

            "filename": filename,

            "page": (
                page + 1
                if page is not None
                else None
            ),

            "excerpt": excerpt
        })

    return {

        "answer": result["answer"],

        "sources": sources

    }


def ask_stream(question: str, memory):
    """
    Generator version of ask().

    Yields:
        {"token": "..."}
        {"done": True, "sources": [...]}
        {"error": "..."}
    """

    vectorstore = get_vectorstore()

    if vectorstore._collection.count() == 0:

        yield {
            "error": (
                "No documents uploaded yet. "
                "Please upload a file first."
            )
        }

        return

    try:

        chain = build_chain(memory)

        full_answer = ""

        for chunk in chain.stream({

            "question": question

        }):

            token = chunk.get(
                "answer",
                ""
            )

            if token:

                full_answer += token

                yield {
                    "token": token
                }

        # Current implementation retrieves citations
        # separately from the original question.
        # Citation consistency is a Phase 2/3 improvement.

        source_docs = vectorstore.similarity_search(
            question,
            k=4
        )

        seen = set()

        sources = []

        for doc in source_docs:

            filename = os.path.basename(
                doc.metadata.get(
                    "source",
                    "unknown"
                )
            )

            page = doc.metadata.get(
                "page",
                None
            )

            clean_content = " ".join(
                doc.page_content.split()
            )

            excerpt = clean_content[:120]

            if len(clean_content) > 120:

                excerpt += "..."

            key = f"{filename}_{page}"

            if key in seen:

                continue

            seen.add(key)

            sources.append({

                "filename": filename,

                "page": (
                    page + 1
                    if page is not None
                    else None
                ),

                "excerpt": excerpt

            })

        yield {

            "done": True,

            "sources": sources

        }

    except Exception as e:

        yield {
            "error": str(e)
        }