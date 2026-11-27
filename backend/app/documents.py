"""Secure Document Upload, Extraction, Persistence & Hybrid Retrieval.

Supports `.pdf`, `.txt`, and `.md` uploads up to enterprise limits:
- Strict extension whitelist + MIME + magic-byte signature validation
- Bounded streaming read to enforce file size ceilings without memory exhaustion
- Local PDF text extraction using `pypdfium2` (Apache-2.0/BSD-3-Clause)
- Heading/paragraph chunking and SQLite TTL persistence via active Tracker
- Hybrid full-context injection or TF-IDF chunk retrieval with prompt-injection delimiting
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
import uuid

from fastapi import UploadFile

from .config import settings
from .context import ContextManager, estimate_tokens
from .tiers_store import _get_active_tracker

logger = logging.getLogger("smartllm.documents")

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
ALLOWED_TEXT_MIME_PREFIXES = ("text/", "application/octet-stream", "application/x-markdown", "application/markdown")
ALLOWED_PDF_MIMES = {"application/pdf", "application/x-pdf", "application/octet-stream"}

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ()]+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_DOC_TAG_ESCAPE_RE = re.compile(r"</?\s*document\b", re.IGNORECASE)
_PAGE_SEP_RE = re.compile(r"\n{3,}")


class DocumentValidationError(Exception):
    """Typed document upload validation error carrying HTTP status code."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def sanitize_filename(filename: Optional[str]) -> str:
    """Strips directory paths and unsafe characters while keeping readable extension."""
    base = os.path.basename(filename or "document.txt").strip()
    cleaned = _UNSAFE_FILENAME_RE.sub("_", base).strip("._ ")
    if not cleaned:
        cleaned = "document.txt"
    return cleaned[:180]


def validate_extension(filename: str) -> str:
    """Validates file extension against the strict allowlist (`.pdf`, `.txt`, `.md`)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise DocumentValidationError(
            415,
            f"Unsupported file type '{ext or 'none'}'. Only .pdf, .txt, and .md files are allowed.",
        )
    return ext


async def validate_and_read_upload(
    file: UploadFile,
    max_bytes: Optional[int] = None,
) -> Tuple[str, str, str, bytes]:
    """Reads an UploadFile in bounded chunks while validating size, extension, and magic bytes.

    Returns:
        `(safe_filename, extension, normalized_mime_type, raw_bytes)`
    """
    limit_bytes = max_bytes if max_bytes is not None else settings.max_upload_file_bytes
    safe_name = sanitize_filename(file.filename)
    ext = validate_extension(safe_name)
    content_type = (file.content_type or "").split(";")[0].strip().lower()

    if ext == ".pdf":
        if content_type and content_type not in ALLOWED_PDF_MIMES:
            raise DocumentValidationError(
                415, f"Unsupported MIME type '{content_type}' for .pdf upload."
            )
    else:
        if content_type and not any(content_type.startswith(p) for p in ALLOWED_TEXT_MIME_PREFIXES):
            raise DocumentValidationError(
                415, f"Unsupported MIME type '{content_type}' for '{ext}' upload."
            )

    buf = bytearray()
    chunk_size = 1024 * 1024  # 1 MiB streaming slices
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > limit_bytes:
            mb = max(1, limit_bytes // (1024 * 1024))
            raise DocumentValidationError(
                413,
                f"File '{safe_name}' exceeds maximum size limit of {limit_bytes} bytes ({mb} MB).",
            )

    raw = bytes(buf)
    if not raw:
        raise DocumentValidationError(400, f"Uploaded file '{safe_name}' is empty.")

    if ext == ".pdf":
        header_probe = raw[:1024].lstrip()
        if not header_probe.startswith(b"%PDF-"):
            raise DocumentValidationError(
                415,
                f"Invalid PDF file '{safe_name}': missing '%PDF-' magic signature.",
            )
        norm_mime = "application/pdf"
    else:
        if b"\x00" in raw:
            raise DocumentValidationError(
                415,
                f"File '{safe_name}' appears to be binary (contains NUL bytes), expected plain text.",
            )
        norm_mime = "text/markdown" if ext == ".md" else "text/plain"

    return safe_name, ext, norm_mime, raw


def _clean_extracted_text(text: str) -> str:
    """Normalizes line endings, strips illegal control characters, and tightens excess blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS_RE.sub("", normalized)
    normalized = _PAGE_SEP_RE.sub("\n\n", normalized)
    return normalized.strip()


def decode_text_bytes(raw: bytes, max_chars: Optional[int] = None) -> Tuple[str, bool]:
    """Decodes `.txt`/`.md` bytes safely with BOM & common encoding support."""
    limit = max_chars if max_chars is not None else settings.max_extracted_doc_chars
    decoded: Optional[str] = None
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            decoded = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        decoded = raw.decode("utf-8", errors="replace")

    cleaned = _clean_extracted_text(decoded)
    if not cleaned:
        raise DocumentValidationError(400, "Uploaded text document contains no readable characters.")

    truncated = False
    if len(cleaned) > limit:
        cleaned = cleaned[:limit].rstrip()
        truncated = True
    return cleaned, truncated


def extract_pdf_sync(
    raw: bytes,
    max_pages: Optional[int] = None,
    max_chars: Optional[int] = None,
) -> Tuple[str, int, bool]:
    """Extracts readable text and page count from a PDF buffer using `pypdfium2`.

    Runs synchronously and should be awaited via `asyncio.to_thread` on request handlers.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise DocumentValidationError(
            500, "PDF extraction dependency (pypdfium2) is not installed on the server."
        ) from exc

    page_cap = max_pages if max_pages is not None else settings.max_pdf_pages
    char_cap = max_chars if max_chars is not None else settings.max_extracted_doc_chars

    try:
        pdf_doc = pdfium.PdfDocument(raw)
    except Exception as exc:
        raise DocumentValidationError(415, f"Malformed or encrypted PDF document: {exc}") from exc

    page_parts: List[str] = []
    total_chars = 0
    truncated = False
    try:
        page_count = len(pdf_doc)
        if page_count <= 0:
            raise DocumentValidationError(422, "PDF contains 0 pages.")
        if page_count > page_cap:
            raise DocumentValidationError(
                413,
                f"PDF has {page_count} pages, exceeding the server maximum of {page_cap} pages.",
            )

        for idx in range(page_count):
            page = pdf_doc[idx]
            textpage = None
            try:
                textpage = page.get_textpage()
                txt = (textpage.get_text_range() or "").strip()
            finally:
                if textpage is not None:
                    textpage.close()
                page.close()

            if not txt:
                continue
            cleaned_page = _clean_extracted_text(txt)
            if not cleaned_page:
                continue
            section = f"[Page {idx + 1}]\n{cleaned_page}"
            remaining = char_cap - total_chars
            if remaining <= 0:
                truncated = True
                break
            if len(section) > remaining:
                page_parts.append(section[:remaining].rstrip())
                total_chars += remaining
                truncated = True
                break
            page_parts.append(section)
            total_chars += len(section) + 2
    finally:
        pdf_doc.close()

    combined = "\n\n".join(page_parts).strip()
    if not combined:
        raise DocumentValidationError(
            422,
            "PDF contains no extractable text (scanned/image-only PDFs without embedded text are unsupported).",
        )
    return combined, page_count, truncated


def chunk_document_text(
    text: str,
    chunk_chars: int = 2400,
    overlap_chars: int = 250,
) -> List[Dict[str, Any]]:
    """Splits document text along paragraph/heading boundaries into overlapping chunks."""
    if not text:
        return []
    chunk_chars = max(400, chunk_chars)
    overlap_chars = max(0, min(overlap_chars, chunk_chars // 3))

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[Dict[str, Any]] = []
    current_parts: List[str] = []
    current_len = 0
    char_cursor = 0
    chunk_start = 0

    def _flush(buf_parts: List[str], start_pos: int, end_pos: int) -> None:
        body = "\n\n".join(buf_parts).strip()
        if not body:
            return
        chunks.append({
            "chunk_index": len(chunks),
            "char_start": start_pos,
            "char_end": end_pos,
            "token_count": estimate_tokens(body),
            "text": body,
        })

    for para in paragraphs:
        # Handle single huge paragraph cleanly by slicing into windows
        if len(para) > chunk_chars:
            if current_parts:
                _flush(current_parts, chunk_start, char_cursor)
                current_parts = []
                current_len = 0
            step = max(200, chunk_chars - overlap_chars)
            for off in range(0, len(para), step):
                sub = para[off : off + chunk_chars].strip()
                if sub:
                    chunks.append({
                        "chunk_index": len(chunks),
                        "char_start": char_cursor + off,
                        "char_end": char_cursor + off + len(sub),
                        "token_count": estimate_tokens(sub),
                        "text": sub,
                    })
                if off + chunk_chars >= len(para):
                    break
            char_cursor += len(para) + 2
            chunk_start = char_cursor
            continue

        added_len = len(para) + (2 if current_parts else 0)
        if current_parts and current_len + added_len > chunk_chars:
            _flush(current_parts, chunk_start, char_cursor)
            # Keep overlap tail from the previous buffer
            tail_text = "\n\n".join(current_parts)
            overlap_slice = tail_text[-overlap_chars:].strip() if overlap_chars > 0 else ""
            if overlap_slice:
                current_parts = [overlap_slice, para]
                current_len = len(overlap_slice) + 2 + len(para)
                chunk_start = max(0, char_cursor - len(overlap_slice))
            else:
                current_parts = [para]
                current_len = len(para)
                chunk_start = char_cursor
        else:
            if not current_parts:
                chunk_start = char_cursor
            current_parts.append(para)
            current_len += added_len

        char_cursor += len(para) + 2

    if current_parts:
        _flush(current_parts, chunk_start, char_cursor)

    return chunks


def _escape_untrusted_delimiters(text: str) -> str:
    """Prevents untrusted document text from closing prompt-injection XML delimiters."""
    return _DOC_TAG_ESCAPE_RE.sub(lambda m: m.group(0).replace("<", "&lt;"), text)


def format_full_documents_context(
    doc_records: List[Dict[str, Any]],
    token_budget: Optional[int] = None,
) -> Tuple[str, int]:
    """Formats full extracted text of documents within `<document>` security wrappers."""
    blocks: List[str] = []
    remaining_chars = (token_budget * 4) if (token_budget and token_budget > 0) else None

    for doc in doc_records:
        raw_text = doc.get("extracted_text") or ""
        safe_text = _escape_untrusted_delimiters(raw_text)
        if remaining_chars is not None:
            if remaining_chars <= 0:
                break
            if len(safe_text) > remaining_chars:
                safe_text = safe_text[:remaining_chars].rstrip() + "\n[...truncated to fit context window...]"
            remaining_chars -= len(safe_text)

        safe_name = sanitize_filename(doc.get("filename"))
        doc_id = str(doc.get("doc_id") or "")
        ext = str(doc.get("extension") or "")
        pages = int(doc.get("page_count") or 1)
        blocks.append(
            f'<document id="{doc_id}" name="{safe_name}" type="{ext}" pages="{pages}" mode="full_text">\n'
            f"{safe_text}\n"
            f"</document>"
        )

    joined = "\n\n".join(blocks)
    return joined, estimate_tokens(joined)


def retrieve_relevant_chunks(
    doc_records: List[Dict[str, Any]],
    query: str,
    token_budget: int = 12000,
) -> str:
    """Selects query-relevant excerpts across uploaded docs using TF-IDF cosine similarity.

    Always retains the first intro chunk of each attached document so titles/headings
    and global context remain visible alongside the highest-scoring excerpts.
    """
    flat_chunks: List[Dict[str, Any]] = []
    for doc_idx, doc in enumerate(doc_records):
        chunks = doc.get("chunks") or []
        if not chunks and doc.get("extracted_text"):
            chunks = chunk_document_text(doc["extracted_text"])
        for ch in chunks:
            flat_chunks.append({
                "doc_idx": doc_idx,
                "doc_id": doc.get("doc_id", ""),
                "filename": sanitize_filename(doc.get("filename")),
                "chunk_index": int(ch.get("chunk_index", 0)),
                "token_count": int(ch.get("token_count") or estimate_tokens(ch.get("text", ""))),
                "text": str(ch.get("text") or ""),
            })

    if not flat_chunks:
        return ""

    # Score chunks with TF-IDF cosine similarity; fall back to keyword overlap on tiny corpora
    scores = [0.0] * len(flat_chunks)
    if query and len(flat_chunks) > 1:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            corpus = [c["text"] for c in flat_chunks]
            vec = TfidfVectorizer(stop_words="english", max_features=8192)
            mat = vec.fit_transform(corpus + [query])
            sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
            scores = [float(s) for s in sims]
        except Exception:
            q_terms = {t for t in re.findall(r"\w{3,}", query.lower())}
            for i, c in enumerate(flat_chunks):
                c_terms = set(re.findall(r"\w{3,}", c["text"].lower()))
                scores[i] = float(len(q_terms & c_terms))

    # Always pin intro chunk (chunk_index == 0) for each doc, then rank remaining by similarity
    selected_indices: List[int] = []
    used_tokens = 0
    budget = max(800, int(token_budget))

    for i, c in enumerate(flat_chunks):
        if c["chunk_index"] == 0 and used_tokens + c["token_count"] <= budget:
            selected_indices.append(i)
            used_tokens += c["token_count"]

    ranked = sorted(
        (i for i in range(len(flat_chunks)) if i not in selected_indices),
        key=lambda idx: scores[idx],
        reverse=True,
    )
    for idx in ranked:
        tok = flat_chunks[idx]["token_count"]
        if used_tokens + tok > budget:
            continue
        selected_indices.append(idx)
        used_tokens += tok
        if used_tokens >= budget * 0.96:
            break

    # Emit selected chunks in natural document reading order grouped by document
    selected_indices.sort(key=lambda idx: (flat_chunks[idx]["doc_idx"], flat_chunks[idx]["chunk_index"]))
    by_doc: Dict[int, List[Dict[str, Any]]] = {}
    for idx in selected_indices:
        c = flat_chunks[idx]
        by_doc.setdefault(c["doc_idx"], []).append(c)

    blocks: List[str] = []
    for doc_idx in sorted(by_doc.keys()):
        items = by_doc[doc_idx]
        first = items[0]
        excerpt_text = "\n\n[...]\n\n".join(_escape_untrusted_delimiters(it["text"]) for it in items)
        blocks.append(
            f'<document id="{first["doc_id"]}" name="{first["filename"]}" mode="retrieved_excerpts" chunks="{len(items)}">\n'
            f"{excerpt_text}\n"
            f"</document>"
        )

    return "\n\n".join(blocks)


class DocumentService:
    """Persists uploaded documents and chunks in the active SQLite Tracker database."""

    def __init__(self, context_manager: Optional[ContextManager] = None):
        self.context_manager = context_manager or ContextManager()

    def purge_expired(self) -> int:
        tracker = _get_active_tracker()
        now = time.time()
        with tracker._lock, tracker._connect() as conn:
            cur = conn.execute("DELETE FROM uploaded_documents WHERE expires_at < ?", (now,))
            conn.commit()
            return int(cur.rowcount or 0)

    async def process_and_store_upload(self, file: UploadFile) -> Dict[str, Any]:
        """Validates, extracts, chunks, registers in ContextManager, and stores in SQLite."""
        import asyncio

        safe_name, ext, mime_type, raw = await validate_and_read_upload(file)
        truncated = False
        page_count = 1

        if ext == ".pdf":
            extracted_text, page_count, truncated = await asyncio.to_thread(extract_pdf_sync, raw)
        else:
            extracted_text, truncated = decode_text_bytes(raw)

        char_count = len(extracted_text)
        token_count = estimate_tokens(extracted_text)
        chunks = chunk_document_text(extracted_text)
        sha256 = hashlib.sha256(raw).hexdigest()
        doc_id = f"doc_{uuid.uuid4().hex[:16]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        expires_at = time.time() + float(settings.document_ttl_seconds)
        preview_text = extracted_text[:400]

        # Register provenance in ContextManager ledger
        self.context_manager.ingest_document(
            content=extracted_text[:4000],
            source_id=doc_id,
            doc_type=ext.lstrip("."),
            metadata={"filename": safe_name, "sha256": sha256},
        )

        tracker = _get_active_tracker()
        with tracker._lock, tracker._connect() as conn:
            conn.execute("DELETE FROM uploaded_documents WHERE expires_at < ?", (time.time(),))
            conn.execute(
                """
                INSERT INTO uploaded_documents (
                    doc_id, filename, mime_type, extension, byte_size,
                    page_count, char_count, token_count, sha256,
                    extracted_text, chunks_json, preview_text, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    safe_name,
                    mime_type,
                    ext,
                    len(raw),
                    page_count,
                    char_count,
                    token_count,
                    sha256,
                    extracted_text,
                    json.dumps(chunks, ensure_ascii=False),
                    preview_text,
                    now_iso,
                    expires_at,
                ),
            )
            conn.commit()

        return {
            "doc_id": doc_id,
            "filename": safe_name,
            "mime_type": mime_type,
            "extension": ext,
            "byte_size": len(raw),
            "page_count": page_count,
            "char_count": char_count,
            "token_count": token_count,
            "chunks_count": len(chunks),
            "sha256": sha256,
            "preview_text": preview_text,
            "truncated": truncated,
            "created_at": now_iso,
        }

    def get_document(self, doc_id: str, include_text: bool = False) -> Optional[Dict[str, Any]]:
        if not doc_id:
            return None
        tracker = _get_active_tracker()
        now = time.time()
        with tracker._lock, tracker._connect() as conn:
            row = conn.execute(
                "SELECT * FROM uploaded_documents WHERE doc_id = ? AND expires_at >= ?",
                (doc_id, now),
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        chunks = json.loads(d.get("chunks_json") or "[]")
        item: Dict[str, Any] = {
            "doc_id": d["doc_id"],
            "filename": d["filename"],
            "mime_type": d["mime_type"],
            "extension": d["extension"],
            "byte_size": int(d["byte_size"]),
            "page_count": int(d["page_count"]),
            "char_count": int(d["char_count"]),
            "token_count": int(d["token_count"]),
            "chunks_count": len(chunks),
            "sha256": d["sha256"],
            "preview_text": d["preview_text"],
            "created_at": d["created_at"],
        }
        if include_text:
            item["extracted_text"] = d["extracted_text"]
            item["chunks"] = chunks
        return item

    def get_documents_by_ids(self, doc_ids: Iterable[str], include_text: bool = True) -> List[Dict[str, Any]]:
        """Loads ordered unique document records by ID, raising 404 if any requested ID is missing/expired."""
        ordered_ids: List[str] = []
        seen = set()
        for raw_id in doc_ids or []:
            did = str(raw_id or "").strip()
            if did and did not in seen:
                seen.add(did)
                ordered_ids.append(did)
        if not ordered_ids:
            return []

        docs: List[Dict[str, Any]] = []
        missing: List[str] = []
        for did in ordered_ids:
            rec = self.get_document(did, include_text=include_text)
            if rec is None:
                missing.append(did)
            else:
                docs.append(rec)
        if missing:
            raise DocumentValidationError(
                404, f"Attached document(s) not found or expired: {', '.join(missing)}"
            )
        return docs

    def list_documents(self, limit: int = 50) -> List[Dict[str, Any]]:
        tracker = _get_active_tracker()
        now = time.time()
        with tracker._lock, tracker._connect() as conn:
            conn.execute("DELETE FROM uploaded_documents WHERE expires_at < ?", (now,))
            rows = conn.execute(
                """
                SELECT doc_id, filename, mime_type, extension, byte_size, page_count,
                       char_count, token_count, sha256, chunks_json, preview_text, created_at
                FROM uploaded_documents
                WHERE expires_at >= ?
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (now, max(1, min(limit, 200))),
            ).fetchall()
            conn.commit()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            chunks = json.loads(d.pop("chunks_json", "[]") or "[]")
            d["chunks_count"] = len(chunks)
            out.append(d)
        return out

    def delete_document(self, doc_id: str) -> bool:
        tracker = _get_active_tracker()
        with tracker._lock, tracker._connect() as conn:
            cur = conn.execute("DELETE FROM uploaded_documents WHERE doc_id = ?", (doc_id,))
            conn.commit()
            return int(cur.rowcount or 0) > 0


document_service = DocumentService()
