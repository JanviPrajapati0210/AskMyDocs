import pytest

from langchain_core.documents import Document

from rag import chain


class FakeCollection:

    def __init__(self, count):

        self._count = count

    def count(self):

        return self._count

    def get(self, where=None, include=None):
        return {"ids": ["x"] * self._count}


class FakeVectorStore:

    def __init__(self, count):

        self._collection = FakeCollection(
            count
        )


class FakeRunnable:

    def __init__(self, result):

        self.result = result

        self.received = None

    def invoke(self, payload):

        self.received = payload

        return self.result


def test_ask_refuses_when_vector_store_is_empty(
    monkeypatch
):

    monkeypatch.setattr(

        chain,

        "get_vectorstore",

        lambda: FakeVectorStore(0)

    )

    with pytest.raises(
        ValueError,
        match="No documents uploaded"
    ):

        chain.ask(
            "question",
            memory=object(),
            workspace_id="a" * 40
        )


def test_ask_returns_answer_and_deduplicated_citations(
    monkeypatch
):

    docs = [

        Document(

            page_content=(
                "  Employees receive 18 days of leave.  "
            ),

            metadata={

                "source": "/uploads/policy.txt",

                "page": 0

            }

        ),

        Document(

            page_content="Duplicate page chunk",

            metadata={

                "source": "/uploads/policy.txt",

                "page": 0

            }

        ),

        Document(

            page_content="Manager approval is required.",

            metadata={

                "source": "/uploads/remote.pdf",

                "page": 2

            }

        )

    ]

    runnable = FakeRunnable({

        "answer": "18 days.",

        "source_documents": docs

    })

    monkeypatch.setattr(

        chain,

        "get_vectorstore",

        lambda: FakeVectorStore(3)

    )

    monkeypatch.setattr(

        chain,

        "build_chain",

        lambda memory, workspace_id: runnable

    )

    result = chain.ask(
        "How much leave?",
        memory="memory",
        workspace_id="a" * 40
    )

    assert runnable.received == {

        "question": "How much leave?"

    }

    assert result["answer"] == "18 days."

    assert len(result["sources"]) == 2

    assert result["sources"][0]["filename"] == "policy.txt"

    assert result["sources"][0]["page"] == 1

    assert (
        result["sources"][0]["excerpt"]
        == "Employees receive 18 days of leave."
    )

    assert result["sources"][1]["page"] == 3
