"""Tests for document upload validation, extraction, persistence, and retrieval."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import settings
from backend.app.main import app


def _make_minimal_pdf(text_lines: list[str]) -> bytes:
    """Builds a standards-compliant PDF 1.4 containing real extractable text."""
    stream_cmds = ["BT", "/F1 12 Tf", "72 720 Td"]
    for idx, line in enumerate(text_lines):
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx > 0:
            stream_cmds.append("0 -16 Td")
        stream_cmds.append(f"({escaped}) Tj")
    stream_cmds.append("ET")
    stream_bytes = "\n".join(stream_cmds).encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(buf)


client = TestClient(app)


def test_upload_txt_and_md_documents():
    txt_content = b"Quarterly Architecture Review.\nSection 1: Context Routing Limits.\n" * 40
    md_content = b"# Spec Notes\n\n- Benchmark cliff at 32K tokens on Groq.\n- Use 1M Gemini for long docs.\n"

    res = client.post(
        "/api/documents",
        files=[
            ("files", ("notes.txt", txt_content, "text/plain")),
            ("files", ("spec.md", md_content, "text/markdown")),
        ],
    )
    assert res.status_code == 201, res.text
    payload = res.json()
    docs = payload.get("documents", [])
    assert len(docs) == 2

    txt_doc, md_doc = docs[0], docs[1]
    assert txt_doc["filename"] == "notes.txt"
    assert txt_doc["extension"] == ".txt"
    assert txt_doc["token_count"] > 100
    assert txt_doc["char_count"] == len(txt_content.decode("utf-8").strip())
    assert txt_doc["doc_id"]

    assert md_doc["filename"] == "spec.md"
    assert md_doc["extension"] == ".md"
    assert "Benchmark cliff" in md_doc["preview_text"]

    # Retrieve & delete lifecycle
    get_res = client.get(f"/api/documents/{txt_doc['doc_id']}")
    assert get_res.status_code == 200
    assert get_res.json()["doc_id"] == txt_doc["doc_id"]

    list_res = client.get("/api/documents")
    assert list_res.status_code == 200
    listed_ids = {d["doc_id"] for d in list_res.json().get("documents", [])}
    assert txt_doc["doc_id"] in listed_ids
    assert md_doc["doc_id"] in listed_ids

    del_res = client.delete(f"/api/documents/{txt_doc['doc_id']}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    after_del = client.get(f"/api/documents/{txt_doc['doc_id']}")
    assert after_del.status_code == 404

    client.delete(f"/api/documents/{md_doc['doc_id']}")


def test_upload_valid_pdf_extracts_text_and_pages():
    pdf_bytes = _make_minimal_pdf([
        "Smart LLM Switcher Long Document Report",
        "Key Finding: GPT-OSS 120B degrades above 32K tokens.",
    ])
    res = client.post(
        "/api/documents",
        files=[("files", ("report.pdf", pdf_bytes, "application/pdf"))],
    )
    assert res.status_code == 201, res.text
    doc = res.json()["documents"][0]
    assert doc["filename"] == "report.pdf"
    assert doc["extension"] == ".pdf"
    assert doc["page_count"] == 1
    assert doc["token_count"] > 5
    assert "Smart LLM Switcher" in doc["preview_text"] or "32K" in doc["preview_text"]
    client.delete(f"/api/documents/{doc['doc_id']}")


def test_upload_rejects_unsupported_extension_spoofing_nul_and_oversize():
    # Unsupported extension
    bad_ext = client.post(
        "/api/documents",
        files=[("files", ("malware.exe", b"MZ\x90\x00", "application/octet-stream"))],
    )
    assert bad_ext.status_code == 415

    # Spoofed PDF magic bytes
    bad_pdf = client.post(
        "/api/documents",
        files=[("files", ("fake.pdf", b"NOT A REAL PDF FILE", "application/pdf"))],
    )
    assert bad_pdf.status_code in (400, 415, 422)

    # NUL bytes inside .txt
    bad_txt = client.post(
        "/api/documents",
        files=[("files", ("binary.txt", b"hello\x00world", "text/plain"))],
    )
    assert bad_txt.status_code in (400, 415, 422)

    # Empty file
    empty_res = client.post(
        "/api/documents",
        files=[("files", ("empty.md", b"   \n  ", "text/markdown"))],
    )
    assert empty_res.status_code in (400, 422)

    # Oversize upload check (temporarily tighten max_upload_file_bytes)
    orig_max = settings.max_upload_file_bytes
    object.__setattr__(settings, "max_upload_file_bytes", 128)
    try:
        too_big = client.post(
            "/api/documents",
            files=[("files", ("big.txt", b"A" * 512, "text/plain"))],
        )
        assert too_big.status_code == 413
    finally:
        object.__setattr__(settings, "max_upload_file_bytes", orig_max)


def test_chunk_retrieval_ranks_relevant_sections_highest():
    from backend.app.documents import chunk_document_text, retrieve_relevant_chunks

    sections = [
        ("Alpha logistics warehouse inventory report for Q1. " * 40),
        ("CRITICAL ANOMALY: Reactor cooling pressure spiked to 940 PSI on Tuesday. " * 25),
        ("Beta payroll HR holiday calendar and benefits summary. " * 40),
    ]
    full_text = "\n\n".join(sections)
    chunks = chunk_document_text(full_text, chunk_chars=1200, overlap_chars=150)
    assert len(chunks) >= 3

    doc_record = {
        "doc_id": "doc_test_rag",
        "filename": "plant_logs.md",
        "extracted_text": full_text,
        "chunks": chunks,
    }
    retrieved = retrieve_relevant_chunks(
        [doc_record],
        query="What caused the reactor cooling pressure spike on Tuesday?",
        token_budget=1500,
    )
    assert "940 PSI" in retrieved
