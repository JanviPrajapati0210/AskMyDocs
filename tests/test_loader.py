import pytest

from langchain_core.documents import Document

from rag import loader


class FakeLoader:

    def __init__(self, path, **kwargs):

        self.path = path

        self.kwargs = kwargs

    def load(self):

        return [

            Document(

                page_content="sample content",

                metadata={
                    "source": self.path
                }

            )

        ]


@pytest.mark.parametrize(

    ("extension", "loader_name"),

    [

        (".pdf", "PyPDFLoader"),

        (".docx", "Docx2txtLoader"),

        (".txt", "TextLoader")

    ]

)
def test_load_document_selects_loader(
    monkeypatch,
    tmp_path,
    extension,
    loader_name
):

    path = tmp_path / f"sample{extension}"

    path.write_text(
        "placeholder",
        encoding="utf-8"
    )

    monkeypatch.setattr(
        loader,
        loader_name,
        FakeLoader
    )

    docs = loader.load_document(
        str(path)
    )

    assert len(docs) == 1

    assert docs[0].page_content == "sample content"

    assert docs[0].metadata["source"] == str(path)


def test_load_document_rejects_unsupported_extension(
    tmp_path
):

    path = tmp_path / "sample.csv"

    path.write_text(
        "a,b",
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Unsupported file type"
    ):

        loader.load_document(
            str(path)
        )


def test_chunk_documents_returns_chunks_and_preserves_metadata():

    text = " ".join(
        ["retrieval augmented generation"] * 180
    )

    source = Document(

        page_content=text,

        metadata={

            "source": "policy.txt",

            "page": 0

        }

    )

    chunks = loader.chunk_documents(
        [source]
    )

    assert len(chunks) > 1

    assert all(
        chunk.metadata["source"] == "policy.txt"
        for chunk in chunks
    )

    assert all(
        len(chunk.page_content) <= loader.CHUNK_SIZE
        for chunk in chunks
    )
    assert all(chunk.metadata["page"] == 0 for chunk in chunks)
    assert all(chunk.metadata["chunk_size"] == len(chunk.page_content) for chunk in chunks)


def test_chunk_documents_handles_empty_input():

    assert loader.chunk_documents([]) == []


@pytest.mark.parametrize("heading", [
    "1 Introduction",
    "2.1 Scope",
    "Section 3: Eligibility",
    "Chapter IV - Procedures",
    "ARTICLE 5. Records",
])
def test_section_splitter_recognizes_common_heading_formats(heading):
    sections = loader.split_into_sections([
        Document(page_content=f"Opening text.\n\n{heading}\nHeading content.")
    ])

    assert len(sections) == 2
    assert sections[1].page_content.startswith(heading)


def test_section_splitter_keeps_numbered_paragraphs_together():
    text = "1. Always submit a report.\n2. Keep a copy of the report."

    sections = loader.split_into_sections([Document(page_content=text)])

    assert len(sections) == 1
    assert sections[0].page_content == text


def test_repeated_passages_are_preserved():
    repeated = "Repeated eligibility evidence appears here."
    text = f"{repeated}\n\n{repeated}"

    chunks = loader.chunk_documents([
        Document(page_content=text, metadata={"source": "policy.txt"})
    ])

    assert len(chunks) == 1
    assert chunks[0].page_content.count(repeated) == 2


def test_cleaning_normalizes_line_endings_but_preserves_spacing():
    doc = Document(page_content="Column A\tColumn B\r\n\r\n\r\n  value  \t  12")

    cleaned = loader.clean_documents([doc])

    assert cleaned[0].page_content == "Column A\tColumn B\n\n  value  \t  12"


def test_start_index_is_offset_in_cleaned_page_text_across_sections():
    text = "Intro text.\n\n1 Overview\nDetails here.\n\n2 Scope\nScope details."
    chunks = loader.chunk_documents([
        Document(page_content=text, metadata={"source": "policy.txt", "page": 2})
    ])

    for chunk in chunks:
        start = chunk.metadata["start_index"]
        assert text[start:start + len(chunk.page_content)] == chunk.page_content
        assert chunk.metadata["page"] == 2
