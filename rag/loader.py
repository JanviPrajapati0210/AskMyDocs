import os

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_document(file_path: str):
    """
    Loads PDF, DOCX, or TXT documents.

    Args:
        file_path: Path of the document.

    Returns:
        List of LangChain Document objects.
    """

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)

    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)

    elif ext == ".txt":
        loader = TextLoader(
            file_path,
            encoding="utf-8"
        )

    else:
        raise ValueError(
            f"Unsupported file type: {ext}"
        )

    documents = loader.load()

    return documents


def chunk_documents(documents):
    """
    Splits documents into smaller overlapping chunks.

    Current configuration:
        chunk_size = 1000
        chunk_overlap = 200

    Metadata is preserved during splitting.
    """

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    chunks = splitter.split_documents(documents)

    return chunks


def load_and_chunk(file_path: str):
    """
    Loads a document and splits it into chunks.

    This is the main function used by the application.
    """

    documents = load_document(file_path)

    chunks = chunk_documents(documents)

    print(
        f"Loaded: {len(documents)} page(s) "
        f"from {os.path.basename(file_path)}"
    )

    print(
        f"Chunked: {len(chunks)} chunks created"
    )

    return chunks