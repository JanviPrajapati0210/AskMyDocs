
import os
import traceback
import uuid
import json
import secrets

from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    session,
    Response
)

from werkzeug.utils import secure_filename

from dotenv import load_dotenv

from rag.loader import load_and_chunk

from rag.embedder import (
    add_documents,
    reset_workspace,
    get_document_summary,
    WorkspaceRequiredError
)

from rag.chain import (
    ask,
    create_memory
)


load_dotenv()


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

app.secret_key = os.getenv("SECRET_KEY")
if not app.secret_key:
    if os.getenv("FLASK_ENV") == "development" or os.getenv("PYTEST_CURRENT_TEST"):
        app.secret_key = secrets.token_hex(32)
    else:
        raise RuntimeError("SECRET_KEY must be configured before starting AskMyDocs.")


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

UPLOAD_FOLDER = "uploads"

ALLOWED_EXTENSIONS = {
    "pdf",
    "docx",
    "txt"
}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


# ==========================================
# CONVERSATION MEMORY
# ==========================================

conversation_memories = {}


def get_workspace_id():
    """Return the random workspace credential held in Flask's signed session."""
    workspace_id = session.get("workspace_id")
    if not isinstance(workspace_id, str) or len(workspace_id) < 32:
        workspace_id = secrets.token_urlsafe(32)
        session["workspace_id"] = workspace_id
    return workspace_id


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def get_memory():
    """
    Gets or creates memory for the current session.
    """

    sid = get_workspace_id()

    if sid not in conversation_memories:

        conversation_memories[sid] = create_memory()

    return conversation_memories[sid]


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# GET EXISTING DOCUMENTS
# ==========================================

@app.route("/documents", methods=["GET"])
def documents():

    """
    Returns previously uploaded documents
    stored in ChromaDB.

    This allows the frontend to display
    existing documents after Flask restarts.
    """

    try:

        summary = get_document_summary(get_workspace_id())

        return jsonify({

            "status": "success",

            **summary

        })

    except Exception:

        traceback.print_exc()

        return jsonify({

            "error": (
                "Unable to retrieve uploaded documents."
            )

        }), 500


# ==========================================
# UPLOAD DOCUMENTS
# ==========================================

@app.route("/upload", methods=["POST"])
def upload():

    if "file" not in request.files:

        return jsonify({

            "error": "No file attached to the request."

        }), 400

    files = request.files.getlist("file")

    if not files or all(
        f.filename == ""
        for f in files
    ):

        return jsonify({

            "error": "No files selected."

        }), 400

    uploaded = []

    total_chunks = 0

    for file in files:

        if file.filename == "":
            continue

        if not allowed_file(file.filename):

            return jsonify({

                "error": (
                    f"'{file.filename}' is not supported. "
                    "Use PDF, DOCX, or TXT."
                )

            }), 400

        filename = secure_filename(
            file.filename
        )

        workspace_id = get_workspace_id()
        workspace_folder = os.path.join(
            app.config["UPLOAD_FOLDER"], workspace_id
        )
        os.makedirs(workspace_folder, exist_ok=True)
        filepath = os.path.join(
            workspace_folder,
            filename
        )

        file.save(filepath)

        try:

            chunks = load_and_chunk(filepath)

            if len(chunks) == 0:

                return jsonify({

                    "error": (
                        f"'{filename}' appears to be "
                        "empty or unreadable."
                    )

                }), 400

            add_documents(chunks, workspace_id=workspace_id, document_id=uuid.uuid4().hex)

            total_chunks += len(chunks)

            uploaded.append(filename)

        except Exception as e:

            traceback.print_exc()

            return jsonify({

                "error": (
                    f"Failed to process '{filename}': {str(e)}"
                )

            }), 500

    return jsonify({

        "status": "success",

        "files": uploaded,

        "chunks": total_chunks,

        "message": (
            f"Ready! Processed {len(uploaded)} file(s) "
            f"into {total_chunks} searchable chunks."
        )

    })


# ==========================================
# CHAT
# ==========================================

@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True)

    if not data:

        return jsonify({

            "error": "Invalid request — expected JSON body."

        }), 400

    question = data.get(
        "question",
        ""
    ).strip()

    if not question:

        return jsonify({

            "error": "Question cannot be empty."

        }), 400

    if len(question) > 2000:

        return jsonify({

            "error": "Question too long (max 2000 characters)."

        }), 400

    try:

        memory = get_memory()

        result = ask(
            question,
            memory,
            get_workspace_id()
        )

        return jsonify({

            "answer": result["answer"],

            "sources": result["sources"]

        })

    except ValueError as e:

        return jsonify({

            "error": str(e)

        }), 400

    except Exception:

        traceback.print_exc()

        return jsonify({

            "error": (
                "Something went wrong generating the answer. "
                "Please try again."
            )

        }), 500


# ==========================================
# NEW CHAT
# ==========================================

@app.route("/new-chat", methods=["POST"])
def new_chat():

    """
    Clears conversation memory for this session.
    Keeps uploaded documents.
    """

    if "workspace_id" in session:

        sid = session["workspace_id"]

        conversation_memories[sid] = create_memory()

    return jsonify({

        "status": "success",

        "message": "Conversation cleared."

    })


# ==========================================
# RESET ALL DOCUMENTS
# ==========================================

@app.route("/reset", methods=["POST"])
def reset():

    try:

        workspace_id = get_workspace_id()
        reset_workspace(workspace_id)

        workspace_folder = os.path.join(app.config["UPLOAD_FOLDER"], workspace_id)
        if os.path.isdir(workspace_folder):
            import shutil
            shutil.rmtree(workspace_folder)

        if "workspace_id" in session:

            sid = session["workspace_id"]

            conversation_memories[sid] = create_memory()

        return jsonify({

            "status": "success",

            "message": "All documents and chat cleared."

        })

    except Exception as e:

        traceback.print_exc()

        return jsonify({

            "error": str(e)

        }), 500


# ==========================================
# STREAMING RESPONSE
# ==========================================

@app.route("/stream", methods=["GET"])
def stream():

    """
    SSE endpoint for streaming Groq tokens.
    """

    question = request.args.get(
        "q",
        ""
    ).strip()

    if not question:

        def error_gen():

            yield (
                f'data: {json.dumps({"error": "Question cannot be empty."})}\n\n'
            )

        return Response(
            error_gen(),
            mimetype="text/event-stream"
        )

    if len(question) > 2000:

        def error_gen():

            yield (
                f'data: {json.dumps({"error": "Question too long."})}\n\n'
            )

        return Response(
            error_gen(),
            mimetype="text/event-stream"
        )

    memory = get_memory()

    def generate():

        try:

            from rag.chain import ask_stream

            for chunk in ask_stream(
                question,
                memory,
                get_workspace_id()
            ):

                yield (
                    f"data: {json.dumps(chunk)}\n\n"
                )

        except Exception as e:

            traceback.print_exc()

            yield (
                f'data: {json.dumps({"error": "Streaming failed."})}\n\n'
            )

    return Response(

        generate(),

        mimetype="text/event-stream",

        headers={

            "Cache-Control": "no-cache",

            "X-Accel-Buffering": "no",

            "Connection": "keep-alive"

        }

    )


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000
    )
