from langchain_core.documents import Document

from rag import embedder


class FakeCollection:

    def __init__(
        self,
        documents=None,
        metadatas=None
    ):

        self.documents = documents or []

        self.metadatas = metadatas or []

    def get(self, include=None):

        return {

            "documents": self.documents,

            "metadatas": self.metadatas

        }


class FakeVectorStore:

    def __init__(self, collection):

        self._collection = collection

        self.added = []

    def as_retriever(self, search_kwargs):

        return (
            "vector_retriever",
            search_kwargs
        )

    def add_documents(self, docs):

        self.added.extend(docs)

    def similarity_search_with_score(
        self,
        query,
        k
    ):

        return [

            (
                Document(
                    page_content="hit"
                ),
                0.2
            )

        ]


class FakeBM25:

    @classmethod
    def from_documents(cls, docs):

        instance = cls()

        instance.documents = docs

        return instance


class FakeEnsemble:

    def __init__(
        self,
        retrievers,
        weights
    ):

        self.retrievers = retrievers

        self.weights = weights


def test_refresh_hybrid_retriever_builds_bm25_and_vector(
    monkeypatch
):

    store = FakeVectorStore(

        FakeCollection(

            documents=[

                "annual leave is 18 days",

                "   "

            ],

            metadatas=[

                {
                    "source": "policy.txt"
                },

                {}

            ]

        )

    )

    monkeypatch.setattr(
        embedder,
        "get_vectorstore",
        lambda: store
    )

    monkeypatch.setattr(
        embedder,
        "BM25Retriever",
        FakeBM25
    )

    monkeypatch.setattr(
        embedder,
        "EnsembleRetriever",
        FakeEnsemble
    )

    result = embedder.refresh_hybrid_retriever()

    assert isinstance(
        result,
        FakeEnsemble
    )

    assert len(result.retrievers) == 2

    assert result.weights == [0.5, 0.5]

    assert result.retrievers[0].k == embedder.TOP_K

    assert len(
        result.retrievers[0].documents
    ) == 1


def test_refresh_hybrid_retriever_returns_none_for_empty_collection(
    monkeypatch
):

    store = FakeVectorStore(
        FakeCollection()
    )

    monkeypatch.setattr(
        embedder,
        "get_vectorstore",
        lambda: store
    )

    assert embedder.refresh_hybrid_retriever() is None

    assert embedder._hybrid_retriever is None


def test_add_documents_stores_chunks_and_refreshes(
    monkeypatch
):

    store = FakeVectorStore(
        FakeCollection()
    )

    docs = [
        Document(
            page_content="test"
        )
    ]

    refreshed = []

    monkeypatch.setattr(
        embedder,
        "get_vectorstore",
        lambda: store
    )

    monkeypatch.setattr(
        embedder,
        "refresh_hybrid_retriever",
        lambda: refreshed.append(True)
    )

    assert embedder.add_documents(docs) is store

    assert store.added == docs

    assert refreshed == [True]


def test_search_passes_query_and_k_to_vectorstore(
    monkeypatch
):

    store = FakeVectorStore(
        FakeCollection()
    )

    monkeypatch.setattr(
        embedder,
        "get_vectorstore",
        lambda: store
    )

    results = embedder.search(
        "leave policy",
        k=3
    )

    assert len(results) == 1

    assert results[0][0].page_content == "hit"