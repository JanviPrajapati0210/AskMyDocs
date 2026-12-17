
import os
import re

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter


CHUNK_SIZE = 600
CHUNK_OVERLAP = 80


# ==========================================
# DOCUMENT LOADING
# ==========================================

def load_document(file_path: str):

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

    return loader.load()


# ==========================================
# DOCUMENT CLEANING
# ==========================================

def clean_documents(documents):

    cleaned_documents = []

    for doc in documents:

        content = doc.page_content

        content = content.replace("\r\n", "\n")
        content = content.replace("\r", "\n")

        content = re.sub(
            r"\n{3,}",
            "\n\n",
            content
        )

        doc.page_content = content.strip()

        if doc.page_content:
            cleaned_documents.append(doc)

    return cleaned_documents


# ==========================================
# SECTION-AWARE SPLITTING
# ==========================================

def split_into_sections(documents):

    sections = []

    heading_pattern = re.compile(
        r"(?im)^(?:"
        r"\d+(?:\.\d+)*[.)]?\s+[A-Z][^\n.!?]{0,100}"
        r"|(?:section|chapter|article)\s+"
        r"(?:\d+(?:\.\d+)*|[IVXLCDM]+)\s*[:.)-]?\s+[^\n.!?]{1,100}"
        r")\s*$"
    )

    for doc in documents:

        content = doc.page_content

        matches = list(heading_pattern.finditer(content))
        starts = [0] + [match.start() for match in matches if match.start() > 0]
        starts = sorted(set(starts))

        for start, end in zip(starts, starts[1:] + [len(content)]):

            part = content[start:end]
            leading_whitespace = len(part) - len(part.lstrip())
            section_start = start + leading_whitespace
            part = part.strip()

            if not part:
                continue

            from langchain_core.documents import Document

            sections.append(
                Document(
                    page_content=part,
                    metadata={
                        **doc.metadata,
                        "_section_start_index": section_start,
                    }
                )
            )

    return sections


# ==========================================
# CHUNKING
# ==========================================

def chunk_documents(documents):

    if not documents:
        return []

    documents = clean_documents(documents)

    sections = split_into_sections(documents)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
        add_start_index=True
    )

    chunks = splitter.split_documents(sections)

    output_chunks = []

    for chunk in chunks:

        content = chunk.page_content.strip()

        if not content:
            continue

        # start_index is relative to the cleaned page text, not the original file.
        section_start = chunk.metadata.pop("_section_start_index", 0)
        chunk.metadata["start_index"] = section_start + chunk.metadata.get("start_index", 0)
        chunk.metadata["chunk_id"] = len(output_chunks)

        chunk.metadata["chunk_size"] = len(
            content
        )

        output_chunks.append(chunk)

    return output_chunks


# ==========================================
# LOAD AND CHUNK
# ==========================================

def load_and_chunk(file_path: str):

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
