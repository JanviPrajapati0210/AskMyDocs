import io
from pathlib import Path
import pytest
import zipfile

from langchain_core.documents import Document

import app as flask_app


def client():

    flask_app.app.config.update(

        TESTING=True,

        SECRET_KEY="test-secret"

    )

    return flask_app.app.test_client()


def test_home_page_returns_success():

    response = client().get("/")

    assert response.status_code == 200


def test_upload_requires_file():

    response = client().post(
        "/upload",
        data={}
    )

    assert response.status_code == 400

    assert "error" in response.get_json()


def test_upload_rejects_unsupported_extension():

    response = client().post(

        "/upload",

        data={

            "file": (

                io.BytesIO(b"data"),

                "notes.csv"

            )

        },

        content_type="multipart/form-data"

    )

    assert response.status_code == 400


def test_upload_processes_supported_file(
    monkeypatch,
    tmp_path
):

    flask_app.app.config["UPLOAD_FOLDER"] = str(
        tmp_path
    )

    monkeypatch.setattr(

        flask_app,

        "load_and_chunk",

        lambda path: [
            Document(page_content="chunk one", metadata={"source": path}),
            Document(page_content="chunk two", metadata={"source": path}),
        ]

    )

    added = []

    monkeypatch.setattr(

        flask_app,

        "add_documents",

        lambda chunks, **kwargs: added.extend(chunks)

    )

    response = client().post(

        "/upload",

        data={

            "file": (

                io.BytesIO(b"hello"),

                "notes.txt"

            )

        },

        content_type="multipart/form-data"

    )

    payload = response.get_json()

    assert response.status_code == 200

    assert payload["status"] == "success"

    assert payload["chunks"] == 2

    assert payload["files"] == ["notes.txt"]

    assert len(added) == 2
    assert added[0].metadata["document_id"] == added[1].metadata["document_id"]
    assert added[0].metadata["filename"] == "notes.txt"
    assert Path(added[0].metadata["source"]).parent.name == added[0].metadata["document_id"]


def _upload(client, filename="same.txt", payload=b"contents"):
    return client.post("/upload", data={"file": (io.BytesIO(payload), filename)},
                       content_type="multipart/form-data")


def _docx_bytes(required_parts=("word/document.xml", "[Content_Types].xml")):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name in required_parts:
            archive.writestr(name, "<root />")
    return stream.getvalue()


def test_request_body_over_limit_returns_json_413():
    assert flask_app.app.config["MAX_CONTENT_LENGTH"] == 32 * 1024 * 1024
    response = client().post(
        "/upload",
        data={"file": (io.BytesIO(b"x" * (32 * 1024 * 1024 + 1)), "large.txt")},
        content_type="multipart/form-data"
    )
    assert response.status_code == 413
    assert "error" in response.get_json()


def test_individual_file_over_limit_is_rejected_before_directory_creation(monkeypatch, tmp_path):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    monkeypatch.setattr(flask_app, "MAX_FILE_SIZE", 4)

    response = _upload(client(), payload=b"12345")

    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


def test_too_many_files_are_rejected_before_directory_creation(tmp_path):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    files = [(io.BytesIO(b"text"), f"{i}.txt") for i in range(6)]
    response = client().post("/upload", data={"file": files}, content_type="multipart/form-data")

    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


def test_combined_batch_over_limit_is_rejected_before_directory_creation(monkeypatch, tmp_path):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    monkeypatch.setattr(flask_app, "MAX_BATCH_SIZE", 5)
    files = [(io.BytesIO(b"123"), "a.txt"), (io.BytesIO(b"456"), "b.txt")]
    response = client().post("/upload", data={"file": files}, content_type="multipart/form-data")

    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("filename", ["...", "a" * 151 + ".txt"])
def test_invalid_or_long_sanitized_filename_is_rejected_without_directories(tmp_path, filename):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    response = _upload(client(), filename=filename)

    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


def test_pdf_signature_validation_accepts_valid_header():
    from werkzeug.datastructures import FileStorage
    upload = FileStorage(stream=io.BytesIO(b"%PDF-1.7\nrest"), filename="valid.pdf")
    flask_app._validate_file_content(upload, "pdf")
    assert upload.stream.tell() == 0


def test_pdf_signature_validation_rejects_mismatched_content(tmp_path):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    response = _upload(client(), filename="fake.pdf", payload=b"not a PDF")

    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


def test_pdf_parser_failure_after_valid_header_cleans_upload(monkeypatch, tmp_path):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    monkeypatch.setattr(flask_app, "load_and_chunk", lambda _path: (_ for _ in ()).throw(ValueError("corrupt PDF internals")))

    response = _upload(client(), filename="damaged.pdf", payload=b"%PDF-1.7\ninvalid body")

    assert response.status_code == 500
    assert "corrupt PDF internals" not in response.get_json()["error"]
    assert not list(tmp_path.rglob("damaged.pdf"))
    assert not list(tmp_path.iterdir())


def test_docx_validation_accepts_valid_archive():
    from werkzeug.datastructures import FileStorage
    upload = FileStorage(stream=io.BytesIO(_docx_bytes()), filename="valid.docx")
    flask_app._validate_file_content(upload, "docx")
    assert upload.stream.tell() == 0


@pytest.mark.parametrize("payload", [b"not a zip", _docx_bytes(("other.xml",))])
def test_docx_validation_rejects_invalid_or_non_docx_archives(tmp_path, payload):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    response = _upload(client(), filename="fake.docx", payload=payload)

    assert response.status_code == 400
    assert not list(tmp_path.iterdir())


def test_same_named_uploads_coexist_in_unique_paths(monkeypatch, tmp_path):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    indexed = []
    monkeypatch.setattr(flask_app, "load_and_chunk", lambda path: [
        Document(page_content=Path(path).read_text(), metadata={"source": path})
    ])
    monkeypatch.setattr(flask_app, "add_documents", lambda chunks, **kwargs: indexed.append((Path(chunks[0].metadata["source"]), kwargs)))

    test_client = client()
    assert _upload(test_client).status_code == 200
    assert _upload(test_client).status_code == 200

    assert len(indexed) == 2
    assert indexed[0][0] != indexed[1][0]
    assert indexed[0][0].name == indexed[1][0].name == "same.txt"
    assert indexed[0][1]["document_id"] != indexed[1][1]["document_id"]
    assert indexed[0][0].exists() and indexed[1][0].exists()


def test_same_named_uploads_use_separate_workspace_directories(monkeypatch, tmp_path):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    paths = []
    monkeypatch.setattr(flask_app, "load_and_chunk", lambda path: [
        Document(page_content="content", metadata={"source": path})
    ])
    monkeypatch.setattr(flask_app, "add_documents", lambda chunks, **kwargs: paths.append(Path(chunks[0].metadata["source"])))

    client_a = client()
    client_b = client()
    assert _upload(client_a).status_code == 200
    assert _upload(client_b).status_code == 200

    assert paths[0].name == paths[1].name == "same.txt"
    assert paths[0].parent.parent != paths[1].parent.parent
    assert paths[0].exists() and paths[1].exists()


@pytest.mark.parametrize("failure", ["parse", "index", "empty"])
def test_failed_upload_cleans_only_new_upload(monkeypatch, tmp_path, failure):
    flask_app.app.config["UPLOAD_FOLDER"] = str(tmp_path)
    previous_valid = tmp_path / "existing-valid-document.txt"
    previous_valid.write_text("keep", encoding="utf-8")
    deleted_ids = []

    if failure == "parse":
        def load(_path):
            raise RuntimeError("parser details")
    elif failure == "empty":
        load = lambda _path: []
    else:
        load = lambda path: [Document(page_content="valid", metadata={"source": path})]
        def fail_index(chunks, **kwargs):
            raise RuntimeError("index details")
        monkeypatch.setattr(flask_app, "add_documents", fail_index)

    monkeypatch.setattr(flask_app, "load_and_chunk", load)
    monkeypatch.setattr(flask_app, "delete_document", lambda document_id, workspace_id: deleted_ids.append(document_id))

    response = _upload(client())

    assert response.status_code == (400 if failure == "empty" else 500)
    assert previous_valid.read_text(encoding="utf-8") == "keep"
    assert list(tmp_path.rglob("same.txt")) == []
    if failure == "index":
        assert len(deleted_ids) == 1
    else:
        assert deleted_ids == []


def test_chat_requires_json():

    response = client().post(

        "/chat",

        data="not json",

        content_type="text/plain"

    )

    assert response.status_code == 400


def test_chat_rejects_empty_question():

    response = client().post(

        "/chat",

        json={

            "question": "  "

        }

    )

    assert response.status_code == 400


def test_chat_rejects_question_over_limit():

    response = client().post(

        "/chat",

        json={

            "question": "x" * 2001

        }

    )

    assert response.status_code == 400


def test_new_chat_returns_success():

    response = client().post(
        "/new-chat"
    )

    assert response.status_code == 200

    assert response.get_json()["status"] == "success"
