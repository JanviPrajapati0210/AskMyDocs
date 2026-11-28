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
        len(chunk.page_content) <= 1000
        for chunk in chunks
    )


def test_chunk_documents_handles_empty_input():

    assert loader.chunk_documents([]) == []