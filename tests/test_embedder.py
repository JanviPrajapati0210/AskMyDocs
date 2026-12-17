
from langchain_core.documents import Document

from rag import embedder


# ==========================================
# FAKE COLLECTION
# ==========================================

class FakeCollection:

    def __init__(
        self,
        documents=None,
        metadatas=None
    ):

        self.documents = documents or []
        self.metadatas = metadatas or []

    def get(self, include=None, where=None):
        indices = list(range(len(self.documents)))
        if where:
            def matches(metadata, condition):
                if "$and" in condition:
                    return all(matches(metadata, item) for item in condition["$and"])
                return metadata.get(next(iter(condition))) == next(iter(condition.values()))
            indices = [i for i in indices if matches(self.metadatas[i] or {}, where)]

        return {
            "ids": [str(index) for index in indices],
            "documents": [self.documents[i] for i in indices],
            "metadatas": [self.metadatas[i] for i in indices]
        }

    def delete(self, ids):
        indices = {int(item) for item in ids}
        self.documents = [doc for i, doc in enumerate(self.documents) if i not in indices]
        self.metadatas = [meta for i, meta in enumerate(self.metadatas) if i not in indices]


# ==========================================
# FAKE VECTOR STORE
# ==========================================

class FakeVectorStore:

    def __init__(self, collection):

        self._collection = collection
        self.added = []

    def as_retriever(self, search_kwargs):

        return (
            "vector_retriever",
            search_kwargs
        )

    def add_documents(self, docs, ids=None):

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


# ==========================================
# FAKE BM25
# ==========================================

class FakeBM25:

    @classmethod
    def from_documents(cls, docs):

        instance = cls()
        instance.documents = docs

        return instance


# ==========================================
# FAKE ENSEMBLE
# ==========================================

class FakeEnsemble:

    def __init__(
        self,
        retrievers,
        weights
    ):

        self.retrievers = retrievers
        self.weights = weights


# ==========================================
# TEST 1: BUILD HYBRID RETRIEVER
# ==========================================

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

    workspace = "a" * 40
    store._collection.metadatas[0]["workspace_id"] = workspace
    result = embedder.refresh_hybrid_retriever(workspace)

    assert isinstance(result, FakeEnsemble)

    assert len(result.retrievers) == 2

    assert result.weights == [0.5, 0.5]

    assert result.retrievers[0].k == embedder.CANDIDATE_K

    assert (
        result.retrievers[1][1]["k"]
        == embedder.CANDIDATE_K
    )

    assert len(result.retrievers[0].documents) == 1
    assert result.retrievers[1][1]["filter"] == {"workspace_id": workspace}


# ==========================================
# TEST 2: EMPTY COLLECTION
# ==========================================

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

    assert embedder.refresh_hybrid_retriever("a" * 40) is None

    assert "a" * 40 not in embedder._hybrid_retrievers


def test_hybrid_retriever_scopes_bm25_and_vector_by_workspace(monkeypatch):
    workspace_a = "a" * 40
    workspace_b = "b" * 40
    store = FakeVectorStore(FakeCollection(
        documents=["alpha private text", "bravo private text"],
        metadatas=[
            {"workspace_id": workspace_a, "source": "a.txt"},
            {"workspace_id": workspace_b, "source": "b.txt"},
        ],
    ))
    monkeypatch.setattr(embedder, "get_vectorstore", lambda: store)
    monkeypatch.setattr(embedder, "BM25Retriever", FakeBM25)
    monkeypatch.setattr(embedder, "EnsembleRetriever", FakeEnsemble)

    retriever = embedder.refresh_hybrid_retriever(workspace_a)

    assert [doc.page_content for doc in retriever.retrievers[0].documents] == ["alpha private text"]
    assert retriever.retrievers[1][1]["filter"] == {"workspace_id": workspace_a}


def test_newly_added_chunks_are_workspace_tagged_and_searchable(monkeypatch):
    workspace = "a" * 40
    docs = [Document(page_content="private searchable text", metadata={"source": "private.txt"})]
    store = FakeVectorStore(FakeCollection())
    monkeypatch.setattr(embedder, "get_vectorstore", lambda: store)
    monkeypatch.setattr(embedder, "refresh_hybrid_retriever", lambda workspace_id: None)

    embedder.add_documents(docs, workspace_id=workspace)

    assert docs[0].metadata["workspace_id"] == workspace
    assert docs[0].metadata["document_id"]
    assert len(store.added) == 1


def test_deleting_one_same_named_document_keeps_the_other(monkeypatch):
    workspace = "a" * 40
    store = FakeVectorStore(FakeCollection(
        documents=["first copy", "second copy"],
        metadatas=[
            {"workspace_id": workspace, "document_id": "doc-1", "filename": "same.txt", "source": "/one/same.txt"},
            {"workspace_id": workspace, "document_id": "doc-2", "filename": "same.txt", "source": "/two/same.txt"},
        ],
    ))
    monkeypatch.setattr(embedder, "get_vectorstore", lambda: store)
    monkeypatch.setattr(embedder, "refresh_hybrid_retriever", lambda workspace_id: None)

    assert embedder.delete_document("doc-1", workspace) == 1

    remaining = store._collection.get(
        where={"$and": [{"workspace_id": workspace}, {"document_id": "doc-2"}]}
    )
    assert remaining["documents"] == ["second copy"]


# ==========================================
# TEST 3: ADD DOCUMENTS
# ==========================================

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
        lambda workspace_id: refreshed.append(workspace_id)
    )

    workspace = "a" * 40
    assert embedder.add_documents(docs, workspace_id=workspace) is store

    assert store.added == docs

    assert refreshed == [workspace]


# ==========================================
# TEST 4: VECTOR SEARCH
# ==========================================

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
