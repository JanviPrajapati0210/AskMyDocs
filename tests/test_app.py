import io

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
            object(),
            object()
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
