
import os
import traceback
import uuid
import json
import secrets
import shutil
import zipfile

from flask import (
    Flask,
    request,
    jsonify,
    render_template,
    session,
    Response
)

from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

from dotenv import load_dotenv

from rag.loader import load_and_chunk

from rag.embedder import (
    add_documents,
    reset_workspace,
    get_document_summary,
    delete_document,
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
MAX_CONTENT_LENGTH = 32 * 1024 * 1024
MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_FILES_PER_REQUEST = 5
MAX_BATCH_SIZE = 30 * 1024 * 1024
MAX_FILENAME_LENGTH = 150
MAX_DOCX_UNCOMPRESSED_SIZE = 50 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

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


def _stream_size(stream):
    current_position = stream.tell()
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(current_position)
    return size


def _validate_file_content(file, extension):
    """Validate inexpensive format markers before invoking document parsers."""
    stream = file.stream
    stream.seek(0)
    try:
        if extension == "pdf":
            if stream.read(5) != b"%PDF-":
                raise ValueError("File content does not match PDF format.")

        elif extension == "docx":
            try:
                with zipfile.ZipFile(stream) as archive:
                    names = set(archive.namelist())
                    required = {"word/document.xml", "[Content_Types].xml"}
                    if not required.issubset(names):
                        raise ValueError("DOCX package is missing required parts.")
                    if sum(info.file_size for info in archive.infolist()) > MAX_DOCX_UNCOMPRESSED_SIZE:
                        raise ValueError("DOCX package expands beyond the permitted size.")
                    corrupt_entry = archive.testzip()
                    if corrupt_entry is not None:
                        raise ValueError("DOCX package integrity check failed.")
            except Exception as exc:
                raise ValueError("File content is not a valid DOCX archive.") from exc
    finally:
        stream.seek(0)


def _preflight_uploads(files):
    """Validate every file and the batch before any upload path is created."""
    if not files:
        raise ValueError("No files selected.")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise ValueError(f"Upload no more than {MAX_FILES_PER_REQUEST} files at a time.")

    prepared = []
    total_size = 0

    for file in files:
        original_name = file.filename or ""
        if not original_name.strip():
            raise ValueError("Every selected file must have a filename.")

        filename = secure_filename(original_name)
        if not filename:
            raise ValueError("A selected filename is invalid.")
        if len(filename) > MAX_FILENAME_LENGTH:
            raise ValueError(f"Filenames must be {MAX_FILENAME_LENGTH} characters or fewer.")
        if not allowed_file(filename):
            raise ValueError(f"'{filename}' is not supported. Use PDF, DOCX, or TXT.")

        extension = filename.rsplit(".", 1)[1].lower()
        try:
            size = _stream_size(file.stream)
        except (OSError, ValueError) as exc:
            raise ValueError("Unable to inspect an uploaded file stream.") from exc
        if size > MAX_FILE_SIZE:
            limit_mb = MAX_FILE_SIZE // (1024 * 1024)
            raise ValueError(f"'{filename}' exceeds the {limit_mb} MB per-file limit.")
        total_size += size
        if total_size > MAX_BATCH_SIZE:
            limit_mb = MAX_BATCH_SIZE // (1024 * 1024)
            raise ValueError(f"The combined upload exceeds the {limit_mb} MB batch limit.")

        try:
            _validate_file_content(file, extension)
        except (ValueError, zipfile.BadZipFile) as exc:
            raise ValueError(f"'{filename}' is not a valid {extension.upper()} file.") from exc

        prepared.append((file, filename))

    return prepared


def _cleanup_new_upload(document_folder, workspace_folder, workspace_folder_created):
    shutil.rmtree(document_folder, ignore_errors=True)
    if workspace_folder_created:
        try:
            os.rmdir(workspace_folder)
        except OSError:
            # It may contain another valid upload; leave it intact.
            pass


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_error):
    limit_mb = MAX_CONTENT_LENGTH // (1024 * 1024)
    return jsonify({"error": f"Upload request exceeds the {limit_mb} MB limit."}), 413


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

    try:
        prepared_files = _preflight_uploads(files)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    uploaded = []

    total_chunks = 0

    for file, filename in prepared_files:

        workspace_id = get_workspace_id()
        document_id = str(uuid.uuid4())
        workspace_folder = os.path.join(app.config["UPLOAD_FOLDER"], workspace_id)
        document_folder = os.path.join(workspace_folder, document_id)
        filepath = os.path.join(document_folder, filename)
        workspace_folder_created = not os.path.isdir(workspace_folder)
        indexing_attempted = False

        try:

            os.makedirs(document_folder, exist_ok=False)
            file.save(filepath)

            chunks = load_and_chunk(filepath)

            if len(chunks) == 0:
                _cleanup_new_upload(document_folder, workspace_folder, workspace_folder_created)
                return jsonify({

                    "error": (
                        f"'{filename}' appears to be "
                        "empty or unreadable."
                    )

                }), 400

            for chunk in chunks:
                chunk.metadata["filename"] = filename
                chunk.metadata["document_id"] = document_id

            indexing_attempted = True
            add_documents(chunks, workspace_id=workspace_id, document_id=document_id)

            total_chunks += len(chunks)

            uploaded.append(filename)

        except Exception:

            traceback.print_exc()

            if indexing_attempted:
                try:
                    delete_document(document_id, workspace_id)
                except Exception:
                    traceback.print_exc()

            _cleanup_new_upload(document_folder, workspace_folder, workspace_folder_created)

            return jsonify({

                "error": (
                    f"Failed to process '{filename}'. Please try again."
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
