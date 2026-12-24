import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from zipfile import BadZipFile

import chromadb
import fitz
from docx import Document as WordDocument
from docx.opc.exceptions import PackageNotFoundError
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore

if __package__:
    from .config import (
        CHROMA_DIR,
        CHUNK_OVERLAP,
        CHUNK_SIZE,
        ROOT_DIR,
        get_embed_model,
    )
else:
    from config import (
        CHROMA_DIR,
        CHUNK_OVERLAP,
        CHUNK_SIZE,
        ROOT_DIR,
        get_embed_model,
    )

USER_DATA_DIR = Path(os.getenv("RAGX_DATA_DIR", os.path.join(ROOT_DIR, "user_data")))
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown", ".txt", ".docx"}
MARKDOWN_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
USER_KEY_PATTERN = re.compile(r"^[a-f0-9]{64}$")
DOCUMENT_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")


class DocumentUploadError(ValueError):
    pass


def user_storage_key(subject: str) -> str:
    if not subject:
        raise ValueError("The signed-in user has no OIDC subject.")
    return hashlib.sha256(subject.encode("utf-8")).hexdigest()


def user_collection_name(user_key: str) -> str:
    _validate_user_key(user_key)
    return f"ragx_{user_key[:48]}"


def _validate_user_key(user_key: str) -> None:
    if not USER_KEY_PATTERN.fullmatch(user_key):
        raise ValueError("Invalid user storage key.")


def _user_directory(user_key: str, data_dir: Optional[Path] = None) -> Path:
    _validate_user_key(user_key)
    root = data_dir or USER_DATA_DIR
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)
    directory = root / user_key
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    return directory


def _manifest_path(user_key: str, data_dir: Optional[Path] = None) -> Path:
    return _user_directory(user_key, data_dir) / "documents.json"


def _write_private_json(path: Path, value: object) -> None:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def list_user_documents(
    user_key: str, data_dir: Optional[Path] = None
) -> list[dict[str, object]]:
    path = _manifest_path(user_key, data_dir)
    if not path.exists():
        return []
    try:
        with path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
    except json.JSONDecodeError as error:
        raise RuntimeError("The document library manifest is invalid.") from error
    if not isinstance(manifest, list) or any(not isinstance(item, dict) for item in manifest):
        raise RuntimeError("The document library manifest has an invalid structure.")
    return manifest


def save_user_documents(
    user_key: str,
    documents: list[dict[str, object]],
    data_dir: Optional[Path] = None,
) -> None:
    _write_private_json(_manifest_path(user_key, data_dir), documents)


def _safe_filename(filename: str) -> str:
    basename = filename.replace("\\", "/").split("/")[-1].strip()
    if not basename or basename in {".", ".."}:
        raise DocumentUploadError("The uploaded file has an invalid name.")
    if Path(basename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise DocumentUploadError("Upload a PDF, Markdown, TXT, or DOCX file.")
    return basename


def _make_document(
    text: str,
    filename: str,
    document_id: str,
    page_number: Optional[int] = None,
    section_heading: Optional[str] = None,
) -> Document:
    metadata: dict[str, object] = {
        "file_name": filename,
        "ragx_document_id": document_id,
        "document_status": "indexing",
    }
    if page_number is not None:
        metadata["page_number"] = page_number
    if section_heading:
        metadata["section_heading"] = section_heading
    return Document(text=text, metadata=metadata)


def _parse_markdown(
    filename: str, content: bytes, document_id: str
) -> list[Document]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentUploadError(f"{filename} is not valid UTF-8 text.") from error

    sections: list[Document] = []
    heading = filename
    lines: list[str] = []

    def add_section() -> None:
        section_text = "\n".join(lines).strip()
        if section_text:
            sections.append(_make_document(
                section_text, filename, document_id, section_heading=heading
            ))

    for line in text.splitlines():
        match = MARKDOWN_HEADING.match(line)
        if match:
            add_section()
            heading = match.group(1).strip()
            lines = [line]
        else:
            lines.append(line)
    add_section()
    return sections


def _parse_docx(filename: str, content: bytes, document_id: str) -> list[Document]:
    from io import BytesIO

    try:
        word_document = WordDocument(BytesIO(content))
    except (BadZipFile, PackageNotFoundError) as error:
        raise DocumentUploadError(f"{filename} is not a readable DOCX file.") from error

    sections: list[Document] = []
    heading = filename
    lines: list[str] = []

    def add_section() -> None:
        section_text = "\n".join(lines).strip()
        if section_text:
            sections.append(_make_document(
                section_text, filename, document_id, section_heading=heading
            ))

    for paragraph in word_document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style_name = paragraph.style.name if paragraph.style else ""
        if style_name.startswith("Heading"):
            add_section()
            heading = text
        lines.append(text)

    table_text = [
        " | ".join(cell.text.strip() for cell in row.cells)
        for table in word_document.tables
        for row in table.rows
    ]
    lines.extend(text for text in table_text if text.strip())
    add_section()
    return sections


def parse_uploaded_file(
    filename: str, content: bytes, document_id: str
) -> list[Document]:
    safe_name = _safe_filename(filename)
    if not content:
        raise DocumentUploadError(f"{safe_name} is empty.")

    extension = Path(safe_name).suffix.lower()
    if extension == ".pdf":
        try:
            with fitz.open(stream=content, filetype="pdf") as pdf:
                documents = [
                    _make_document(page_text, safe_name, document_id, page_number=page_number)
                    for page_number, page in enumerate(pdf, start=1)
                    if (page_text := page.get_text()).strip()
                ]
        except (fitz.FileDataError, RuntimeError) as error:
            raise DocumentUploadError(f"{safe_name} is not a readable PDF file.") from error
    elif extension in {".md", ".markdown"}:
        documents = _parse_markdown(safe_name, content, document_id)
    elif extension == ".docx":
        documents = _parse_docx(safe_name, content, document_id)
    else:
        documents = _parse_markdown(safe_name, content, document_id)

    if not documents:
        raise DocumentUploadError(f"No readable text was found in {safe_name}.")
    return documents


def add_user_document(
    user_key: str,
    filename: str,
    content: bytes,
    data_dir: Optional[Path] = None,
    chroma_dir: str = CHROMA_DIR,
) -> dict[str, object]:
    safe_name = _safe_filename(filename)
    checksum = hashlib.sha256(content).hexdigest()
    documents = list_user_documents(user_key, data_dir)
    for existing in documents:
        if existing.get("content_sha256") == checksum:
            raise DocumentUploadError(
                f"{safe_name} is already in your library as {existing['file_name']}."
            )

    document_id = uuid.uuid4().hex
    parsed_documents = parse_uploaded_file(safe_name, content, document_id)
    splitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    nodes = splitter.get_nodes_from_documents(parsed_documents)
    if not nodes:
        raise DocumentUploadError(f"No searchable chunks could be made from {safe_name}.")
    for index, node in enumerate(nodes):
        node.id_ = f"{document_id}-{index:06d}"

    user_directory = _user_directory(user_key, data_dir)
    document_directory = user_directory / "documents" / document_id
    document_directory.mkdir(parents=True, mode=0o700)
    document_directory.chmod(0o700)
    file_path = document_directory / safe_name

    record: dict[str, object] = {
        "document_id": document_id,
        "file_name": safe_name,
        "content_sha256": checksum,
        "size_bytes": len(content),
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "status": "indexing",
    }
    documents.append(record)
    save_user_documents(user_key, documents, data_dir)
    file_descriptor = os.open(file_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(file_descriptor, "wb") as stream:
        stream.write(content)

    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    collection = chroma_client.get_or_create_collection(
        user_collection_name(user_key)
    )
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    embed_model = get_embed_model()
    Settings.embed_model = embed_model
    VectorStoreIndex(
        nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=False,
    )

    stored = collection.get(
        ids=[node.node_id for node in nodes],
        include=["metadatas"],
    )
    if len(stored["ids"]) != len(nodes):
        raise RuntimeError(f"Not all chunks were stored for {safe_name}.")
    ready_metadata = []
    for metadata in stored["metadatas"]:
        ready_metadata.append({**metadata, "document_status": "ready"})
    collection.update(ids=stored["ids"], metadatas=ready_metadata)

    record["status"] = "ready"
    save_user_documents(user_key, documents, data_dir)
    return record


def remove_user_document(
    user_key: str,
    document_id: str,
    data_dir: Optional[Path] = None,
    chroma_dir: str = CHROMA_DIR,
) -> None:
    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise ValueError("Invalid document identifier.")

    documents = list_user_documents(user_key, data_dir)
    record = next(
        (item for item in documents if item.get("document_id") == document_id),
        None,
    )
    if record is None:
        raise ValueError("The document is not in this user's library.")

    chroma_client = chromadb.PersistentClient(path=chroma_dir)
    collection = chroma_client.get_or_create_collection(
        user_collection_name(user_key)
    )
    collection.delete(where={"ragx_document_id": document_id})

    file_path = (
        _user_directory(user_key, data_dir)
        / "documents"
        / document_id
        / str(record["file_name"])
    )
    if file_path.exists():
        file_path.unlink()
        file_path.parent.rmdir()

    documents.remove(record)
    save_user_documents(user_key, documents, data_dir)


def _history_path(user_key: str, data_dir: Optional[Path] = None) -> Path:
    return _user_directory(user_key, data_dir) / "history.sqlite3"


def _connect_history(
    user_key: str, data_dir: Optional[Path] = None
) -> sqlite3.Connection:
    connection = sqlite3.connect(_history_path(user_key, data_dir), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            content TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )
    return connection


def list_conversations(
    user_key: str, data_dir: Optional[Path] = None
) -> list[dict[str, str]]:
    with closing(_connect_history(user_key, data_dir)) as connection, connection:
        rows = connection.execute(
            "SELECT id, title, created_at, updated_at "
            "FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def create_conversation(user_key: str, data_dir: Optional[Path] = None) -> str:
    conversation_id = uuid.uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect_history(user_key, data_dir)) as connection, connection:
        connection.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (conversation_id, "New conversation", now, now),
        )
    return conversation_id


def load_conversation(
    user_key: str,
    conversation_id: str,
    data_dir: Optional[Path] = None,
) -> list[dict[str, object]]:
    with closing(_connect_history(user_key, data_dir)) as connection, connection:
        rows = connection.execute(
            "SELECT role, content, metadata_json FROM messages "
            "WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    messages = []
    for row in rows:
        message: dict[str, object] = {
            "role": row["role"],
            "content": row["content"],
        }
        message.update(json.loads(row["metadata_json"]))
        messages.append(message)
    return messages


def save_conversation_message(
    user_key: str,
    conversation_id: str,
    role: str,
    content: str,
    metadata: Optional[dict[str, object]] = None,
    data_dir: Optional[Path] = None,
) -> None:
    if role not in {"user", "assistant"}:
        raise ValueError("Conversation messages must have a user or assistant role.")
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect_history(user_key, data_dir)) as connection, connection:
        connection.execute(
            "INSERT INTO messages "
            "(conversation_id, role, content, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                conversation_id,
                role,
                content,
                json.dumps(metadata or {}, ensure_ascii=False),
                now,
            ),
        )
        if role == "user":
            connection.execute(
                "UPDATE conversations SET title = ?, updated_at = ? "
                "WHERE id = ? AND title = 'New conversation'",
                (content[:80], now, conversation_id),
            )
        else:
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
