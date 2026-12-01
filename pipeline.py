"""Scrape-data cleansing pipeline with structured JSON audit logging (GCS backend).

The script is split into small sub-logics so every step can be audited on its
own:

    1. imports + constants + configuration
    2. structured JSON audit log
    3. Gemini client
    4. GCS object processing (including PDF text extraction)
    5. pipeline orchestration
    6. CLI entry point

Each sub-logic wraps its work in try/except and writes one structured log line
per outcome: `info` when it succeeds, `error` when it fails (plus `warning` and
`debug` where useful). Each line is emitted as single-line JSON on stdout so
Cloud Logging can parse it when the job runs on Cloud Run.
"""

import json
import logging
import os
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.cloud import storage

# --- 1. CONSTANTS & CONFIGURATION ---
load_dotenv()

# This is where you define what "cleaning" means for your scrape data
SYSTEM_PROMPT = """
You are a data cleansing assistant for a Retrieval-Augmented Generation (RAG) corpus.

The input is raw text scraped from a web page, or text already extracted from a PDF. PDF text
often contains layout artifacts: hard line breaks mid-sentence, hyphenated words split across
lines, running headers/footers, page numbers, and OCR noise. Repair those artifacts while
cleaning.

Your job:
1. If the input starts with a source URL line, keep that URL exactly as written on its own line at the top.
2. Keep ONLY the main content: the actual information from the center of the page or document.
3. Remove: navigation menus, headers, footers, cookie banners, ads, breadcrumbs, repeated links,
   sidebars, boilerplate, page numbers, running headers/footers, and scanner/OCR noise.
4. Preserve factual content verbatim: do not summarise, translate, invent, or add commentary.
5. Fix extraction artifacts: join words hyphenated across line breaks, collapse broken sentences,
   normalise whitespace, and keep headings, lists, and tables readable (use simple pipe tables
   for tabular data).
6. The result must be plain text or simple Markdown that is safe to chunk and embed in a RAG system.

Return ONLY the cleaned content, nothing else. No explanations, no preamble, no code fences.
"""


def parse_log_level(raw: str | None) -> int:
    """Translate LOG_LEVEL=DEBUG|INFO|... into a logging level, defaulting to INFO."""
    level = logging.getLevelName((raw or "").strip().upper())
    return level if isinstance(level, int) else logging.INFO


def parse_positive_int(raw: str | None, default: int) -> int:
    """Parse a positive integer setting, falling back to the default when invalid."""
    try:
        value = int((raw or "").strip())
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


# Configuration is read once, straight from the environment / .env file.
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "")
MODEL = os.getenv("GEMINI_MODEL", "")
INPUT_BUCKET = os.getenv("GCS_INPUT_BUCKET", "pmu-admission-rag-ingestion-input")
OUTPUT_BUCKET = os.getenv("GCS_OUTPUT_BUCKET", "pmu-admission-rag-ingestion-output")
LOG_LEVEL = parse_log_level(os.getenv("LOG_LEVEL"))

# Files are independent, so process several at once to hide network/model latency.
MAX_WORKERS = parse_positive_int(os.getenv("MAX_WORKERS"), 8)

# Model thinking budget. gemini-4-hydrogen does not support MINIMAL, so LOW is the fastest
# valid setting for cleaning. Raise it if quality drops.
CLEANING_THINKING_LEVEL = os.getenv("CLEANING_THINKING_LEVEL", "LOW").strip().upper()
# PDF OCR benefits from a little more thinking, but still much less than full reasoning.
PDF_THINKING_LEVEL = os.getenv("PDF_THINKING_LEVEL", "LOW").strip().upper()
# gemini-4-hydrogen rejects MINIMAL, so LOW is the fastest valid level.
THINKING_LEVELS = {"LOW", "MEDIUM", "HIGH", "XHIGH"}

# PDF extraction strategy:
#   hybrid    -> try PyMuPDF's text layer first; fall back to Gemini multimodal for scanned PDFs
#   pymupdf   -> text layer only (fast/cheap, but scanned PDFs produce no text)
#   multimodal-> always let Gemini read the PDF (best for scans/tables, slower and billable)
PDF_EXTRACTION_MODE = os.getenv("PDF_EXTRACTION_MODE", "hybrid").strip().lower()
PDF_EXTRACTION_MODES = {"hybrid", "pymupdf", "multimodal"}
# A real text layer normally yields well over this many characters per page. Below it the PDF is
# treated as scanned/image-only and handed to Gemini.
PDF_MIN_CHARS_PER_PAGE = 40
# Keep small PDFs inline (single request). Larger ones are referenced by their gs:// URI so the
# model reads them from Cloud Storage without a second upload.
PDF_INLINE_LIMIT_BYTES = 15 * 1024 * 1024
# Highest visual resolution for PDF pages improves OCR and small-print/table recognition.
PDF_MEDIA_RESOLUTION = "MEDIA_RESOLUTION_HIGH"

PDF_MULTIMODAL_PROMPT = """
You are an OCR and data-cleansing engine for a Retrieval-Augmented Generation (RAG) corpus.
Read this PDF and do transcription and cleansing in one pass.

Transcription:
- Preserve the original language; do not translate.
- Read pages in order and keep the natural reading order.
- Keep headings, paragraphs, lists, footnotes, captions, and table content.
- Render tables as simple pipe-separated rows, one row per line.

Cleansing:
- Keep ONLY the main content of the document.
- Remove repeated running headers/footers, page numbers, watermarks, navigation/boilerplate,
  scanner noise, and other non-content text.
- Fix extraction artifacts: join words hyphenated across line breaks, collapse broken sentences,
  normalise whitespace, and keep headings and lists readable.
- Preserve factual content verbatim: do not summarise, translate, invent, or add commentary.

Return ONLY the cleansed text, nothing else. No explanations, no preamble, no code fences.
"""
SEVERITY_BY_LEVEL = {
    logging.DEBUG:    "DEBUG",
    logging.INFO:     "INFO",
    logging.WARNING:  "WARNING",
    logging.ERROR:    "ERROR",
    logging.CRITICAL: "CRITICAL",
}


def validate_settings(audit: "AuditLog") -> bool:
    """Sub-logic: fail fast with one clear error row if config is incomplete."""
    missing = [
        name
        for name, value in (
            ("GOOGLE_CLOUD_PROJECT", PROJECT_ID),
            ("GOOGLE_CLOUD_LOCATION", LOCATION),
            ("GEMINI_MODEL", MODEL),
            ("GCS_INPUT_BUCKET", INPUT_BUCKET),
            ("GCS_OUTPUT_BUCKET", OUTPUT_BUCKET),
        )
        if not value
    ]
    if missing:
        audit.error(f"Configuration invalid: missing environment variables {', '.join(missing)} (check .env)")
        return False
    if PDF_EXTRACTION_MODE not in PDF_EXTRACTION_MODES:
        audit.error(
            f"Configuration invalid: PDF_EXTRACTION_MODE='{PDF_EXTRACTION_MODE}' "
            f"(expected one of {', '.join(sorted(PDF_EXTRACTION_MODES))})"
        )
        return False
    invalid_levels = [
        f"{name}='{value}'"
        for name, value in (
            ("CLEANING_THINKING_LEVEL", CLEANING_THINKING_LEVEL),
            ("PDF_THINKING_LEVEL", PDF_THINKING_LEVEL),
        )
        if value not in THINKING_LEVELS
    ]
    if invalid_levels:
        audit.error(
            f"Configuration invalid: {', '.join(invalid_levels)} "
            f"(expected one of {', '.join(sorted(THINKING_LEVELS))})"
        )
        return False
    audit.info(
        f"Configuration loaded (project={PROJECT_ID}, location={LOCATION}, model={MODEL}, "
        f"pdf_extraction_mode={PDF_EXTRACTION_MODE}, max_workers={MAX_WORKERS}, "
        f"cleaning_thinking_level={CLEANING_THINKING_LEVEL}, "
        f"pdf_thinking_level={PDF_THINKING_LEVEL})"
    )
    return True


# --- 2. AUDIT LOGGING ---


class AuditLog:
    def __init__(self, session_id: str, log_level: int = LOG_LEVEL):
        self.session_id = session_id
        self._log_level = log_level

    def _emit(self, level: int, message: str, **extra) -> None:
        if level < self._log_level:
            return
        entry = {
            "severity": SEVERITY_BY_LEVEL.get(level, "DEFAULT"),
            "message": message,
            "session_id": self.session_id,
            "timestamp": datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "logging.googleapis.com/labels": {"session_id": self.session_id},
            **extra,
        }
        print(json.dumps(entry, default=str), file=sys.stdout, flush=True)

    def debug(self, message: str) -> None:
        self._emit(logging.DEBUG, message)

    def info(self, message: str) -> None:
        self._emit(logging.INFO, message)

    def warning(self, message: str) -> None:
        self._emit(logging.WARNING, message)

    def error(self, message: str) -> None:
        self._emit(logging.ERROR, message)

    def failure(self, message: str, exc: BaseException) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        self._emit(
            logging.ERROR,
            f"{message}: {type(exc).__name__}: {exc}",
            stack_trace=tb,
        )


# --- 3. GEMINI CLIENT ---


def create_client(audit: AuditLog) -> genai.Client:
    """Sub-logic: build the Gemini Enterprise client."""
    try:
        client = genai.Client(
            enterprise=True,
            project=PROJECT_ID,
            location=LOCATION,
        )
    except Exception as exc:
        audit.failure("Failed to create Gemini client", exc)
        raise
    audit.info(f"Gemini client created (project={PROJECT_ID}, location={LOCATION})")
    return client


# --- 4. GCS OBJECT PROCESSING ---


def clean_text(client: genai.Client, audit: AuditLog, file_name: str, raw_text: str) -> str:
    """Sub-logic: send one raw object's text to Gemini."""
    try:
        audit.debug(f"Sending file '{file_name}' to {MODEL} ({len(raw_text)} chars)")

        response = client.models.generate_content(
            model=MODEL,
            contents=f"{SYSTEM_PROMPT}\n\n--- RAW TEXT ---\n{raw_text}",
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=CLEANING_THINKING_LEVEL),
            ),
        )
        cleaned = response.text
        if not cleaned or not cleaned.strip():
            raise ValueError("the model returned an empty response")
        return cleaned
    except Exception as exc:
        audit.failure(f"Failed to clean file '{file_name}'", exc)
        raise


def is_master_urls(file_name: str) -> bool:
    """True for a crawler master_urls.json file (copied verbatim, never cleansed)."""
    return file_name.rsplit("/", 1)[-1].lower() == "master_urls.json"


def add_source_url(cleaned: str, url: str) -> str:
    """Put the PDF's source URL on the first line without duplicating an existing one."""
    body = cleaned.lstrip()
    first_line, separator, rest = body.partition("\n")
    if first_line.strip().lower().startswith("source:"):
        return f"Source: {url}\n{rest}" if separator else f"Source: {url}"
    return f"Source: {url}\n\n{body}"


def resolve_pdf_path(
    base: str,
    relative_path: str,
    input_name_set: set[str],
    input_names: list[str],
) -> str | None:
    """Resolve a master_urls.json relative PDF path to its real input object name."""
    relative_path = relative_path.replace("\\", "/").lstrip("/")
    parts = relative_path.split("/")

    # Crawler output sometimes includes one extra leading folder (e.g. "academics/").
    for index in range(len(parts)):
        suffix = "/".join(parts[index:])
        candidate = f"{base}{suffix}" if base else suffix
        if candidate in input_name_set:
            return candidate

    # Last resort: unique suffix match inside the same crawl directory.
    for index in range(len(parts)):
        suffix = "/".join(parts[index:])
        matches = [
            name
            for name in input_names
            if name.startswith(base) and name.endswith(f"/{suffix}")
        ]
        if len(matches) == 1:
            return matches[0]
    return None


def build_pdf_url_map(
    input_bucket: storage.Bucket,
    input_names: list[str],
    audit: AuditLog,
) -> dict[str, str]:
    """Map input PDF object paths to their original URLs using master_urls.json."""
    pdf_urls: dict[str, str] = {}
    master_files = [name for name in input_names if is_master_urls(name)]
    if not master_files:
        audit.warning("No master_urls.json found; PDF outputs will not contain a source URL")
        return pdf_urls

    input_name_set = set(input_names)
    unresolved = 0
    for master_name in master_files:
        try:
            data = json.loads(
                input_bucket.blob(master_name).download_as_text(encoding="utf-8")
            )
        except Exception as exc:
            audit.failure(f"Failed to read PDF URL map from '{master_name}'", exc)
            continue

        entries = data.get("urls", []) if isinstance(data, dict) else data
        if not isinstance(entries, list):
            audit.warning(f"Skipping '{master_name}': 'urls' is not a list")
            continue

        base = f"{master_name.rsplit('/', 1)[0]}/" if "/" in master_name else ""
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("type") != "pdf":
                continue
            url = entry.get("url")
            relative_path = (entry.get("files") or {}).get("pdf")
            if not url or not relative_path:
                continue
            resolved = resolve_pdf_path(
                base, str(relative_path), input_name_set, input_names
            )
            if resolved is None:
                unresolved += 1
                audit.warning(
                    f"Could not resolve PDF path '{relative_path}' from '{master_name}'"
                )
                continue
            previous = pdf_urls.get(resolved)
            if previous and previous != url:
                audit.warning(
                    f"PDF '{resolved}' has conflicting URLs in master_urls.json; "
                    f"using '{url}'"
                )
            pdf_urls[resolved] = url

    audit.info(
        f"Mapped {len(pdf_urls)} PDF file(s) to source URLs from "
        f"{len(master_files)} master_urls.json file(s)"
    )
    if unresolved:
        audit.warning(f"Could not map {unresolved} PDF file(s) in master_urls.json")
    return pdf_urls


def discover_gcs_files(
    audit: AuditLog,
) -> tuple[storage.Bucket, storage.Bucket, list[str], dict[str, str]]:
    """List input objects, skip Markdown, and return files needing processing plus PDF URLs."""
    try:
        storage_client = storage.Client(project=PROJECT_ID)
        input_bucket = storage_client.bucket(INPUT_BUCKET)
        output_bucket = storage_client.bucket(OUTPUT_BUCKET)

        input_blobs_by_name = {
            blob.name: blob
            for blob in storage_client.list_blobs(input_bucket)
            if not blob.name.endswith("/")
        }
        all_input_names = sorted(input_blobs_by_name)
        input_names = [name for name in all_input_names if not name.lower().endswith(".md")]
        skipped_md = [name for name in all_input_names if name.lower().endswith(".md")]
        output_blobs_by_name = {
            blob.name: blob
            for blob in storage_client.list_blobs(output_bucket)
            if not blob.name.endswith("/")
        }
    except Exception as exc:
        audit.failure(
            f"Failed to compare GCS buckets '{INPUT_BUCKET}' and '{OUTPUT_BUCKET}'",
            exc,
        )
        raise

    if skipped_md:
        audit.info(
            f"Skipped {len(skipped_md)} Markdown file(s) in input bucket '{INPUT_BUCKET}'"
        )
        for name in skipped_md:
            audit.debug(f"Skipped Markdown file '{name}'")

    pdf_urls = build_pdf_url_map(input_bucket, input_names, audit)
    pending = []
    for name in input_names:
        output_blob = output_blobs_by_name.get(name)
        if output_blob is None:
            pending.append(name)
        elif is_master_urls(name):
            # master_urls.json must be an exact copy; refresh it if the source changed.
            if input_blobs_by_name[name].md5_hash != output_blob.md5_hash:
                pending.append(name)
        elif name.lower().endswith(".pdf"):
            # Re-queue PDFs whose output was created before the source URL was added.
            source_url = pdf_urls.get(name)
            if source_url and (output_blob.metadata or {}).get("source_url") != source_url:
                pending.append(name)

    audit.info(
        f"Compared GCS buckets (input_files={len(input_names)}, skipped_md={len(skipped_md)}, "
        f"output_files={len(output_blobs_by_name)}, pending_files={len(pending)}, "
        f"input_bucket='{INPUT_BUCKET}', output_bucket='{OUTPUT_BUCKET}')"
    )
    if not input_names:
        audit.warning(f"No processable raw files found in input bucket '{INPUT_BUCKET}'")
    elif not pending:
        audit.info("No new files require processing")
    else:
        for name in pending:
            audit.info(f"Queued file '{name}' for processing")
    return input_bucket, output_bucket, pending, pdf_urls


def extract_text_with_pymupdf(
    pdf_bytes: bytes, file_name: str, audit: AuditLog
) -> tuple[str, int]:
    """Sub-logic: read the embedded text layer of a PDF with PyMuPDF."""
    try:
        import pymupdf as fitz  # current package name
    except ImportError:
        try:
            import fitz  # older PyMuPDF releases
        except ImportError as exc:
            raise RuntimeError(
                "pymupdf is not installed (add 'pymupdf' to requirements.txt)"
            ) from exc

    doc = None
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = doc.page_count
        text = "\n".join(page.get_text("text", sort=True) for page in doc)
        audit.debug(f"PyMuPDF read {pages} pages / {len(text)} chars from '{file_name}'")
        return text, pages
    except Exception as exc:
        raise RuntimeError(
            f"PyMuPDF could not read PDF '{file_name}': {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        if doc is not None:
            doc.close()


def clean_pdf_with_multimodal(
    client: genai.Client,
    audit: AuditLog,
    file_name: str,
    pdf_bytes: bytes,
    gcs_uri: str,
) -> str:
    """Sub-logic: transcribe AND cleanse a PDF in one model call (works for scans and tables)."""
    try:
        if len(pdf_bytes) <= PDF_INLINE_LIMIT_BYTES:
            pdf_part = types.Part.from_bytes(
                data=pdf_bytes,
                mime_type="application/pdf",
                media_resolution=PDF_MEDIA_RESOLUTION,
            )
            source = f"inline bytes ({len(pdf_bytes)} bytes)"
        else:
            pdf_part = types.Part.from_uri(
                file_uri=gcs_uri,
                mime_type="application/pdf",
                media_resolution=PDF_MEDIA_RESOLUTION,
            )
            source = gcs_uri

        audit.debug(f"Sending PDF '{file_name}' to {MODEL} for OCR + cleansing ({source})")
        response = client.models.generate_content(
            model=MODEL,
            contents=[PDF_MULTIMODAL_PROMPT, pdf_part],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level=PDF_THINKING_LEVEL),
            ),
        )
        text = response.text
        if not text or not text.strip():
            raise ValueError("the model returned no text for the PDF")
        audit.info(
            f"Cleansed {len(text)} chars from PDF '{file_name}' with {MODEL} in one pass ({source})"
        )
        return text
    except Exception as exc:
        audit.failure(f"Failed to cleanse PDF '{file_name}' with {MODEL}", exc)
        raise


def extract_pdf_text(
    client: genai.Client,
    audit: AuditLog,
    file_name: str,
    pdf_bytes: bytes,
    gcs_uri: str,
) -> tuple[str, bool]:
    """Return PDF text plus whether it is already cleansed.

    PyMuPDF output still needs the normal cleansing call. The multimodal path does OCR and
    cleansing together, so its output must not be sent to the model a second time.
    """
    if PDF_EXTRACTION_MODE == "multimodal":
        return clean_pdf_with_multimodal(client, audit, file_name, pdf_bytes, gcs_uri), True

    if PDF_EXTRACTION_MODE == "pymupdf":
        text, pages = extract_text_with_pymupdf(pdf_bytes, file_name, audit)
        if not text.strip():
            raise ValueError(
                f"PDF '{file_name}' has no extractable text layer; set PDF_EXTRACTION_MODE=hybrid "
                "or multimodal to read scanned PDFs"
            )
        audit.info(f"Extracted {len(text.strip())} chars from PDF '{file_name}' with PyMuPDF ({pages} pages)")
        return text, False

    # hybrid (default): PyMuPDF is exact and free, so use it when the PDF has a real text layer.
    try:
        text, pages = extract_text_with_pymupdf(pdf_bytes, file_name, audit)
    except Exception as exc:
        audit.warning(
            f"PyMuPDF could not parse PDF '{file_name}' ({type(exc).__name__}: {exc}); "
            f"falling back to {MODEL}"
        )
        text, pages = "", 0

    stripped = text.strip()
    chars_per_page = len(stripped) / pages if pages else 0
    if stripped and chars_per_page >= PDF_MIN_CHARS_PER_PAGE:
        audit.info(
            f"Extracted {len(stripped)} chars from PDF '{file_name}' with PyMuPDF "
            f"({pages} pages, {chars_per_page:.0f} chars/page)"
        )
        return text, False

    if pages and stripped:
        reason = f"has only {chars_per_page:.0f} chars/page (likely a scan or image-only PDF)"
    elif pages:
        reason = "has no text layer (scanned or image-only PDF)"
    else:
        reason = "could not be parsed locally"
    audit.warning(f"PDF '{file_name}' {reason}; falling back to {MODEL} OCR + cleansing")
    return clean_pdf_with_multimodal(client, audit, file_name, pdf_bytes, gcs_uri), True


def process_gcs_file(
    client: genai.Client,
    audit: AuditLog,
    input_bucket: storage.Bucket,
    output_bucket: storage.Bucket,
    file_name: str,
    pdf_urls: dict[str, str],
) -> str:
    """Download, cleanse, and upload one GCS object."""
    started = time.perf_counter()
    try:
        blob = input_bucket.blob(file_name)

        # master_urls.json is source metadata: copy it byte-for-byte.
        if is_master_urls(file_name):
            input_bucket.copy_blob(blob, output_bucket, file_name)
            duration = time.perf_counter() - started
            audit.info(
                f"Copied master index unchanged from gs://{INPUT_BUCKET}/{file_name} "
                f"to gs://{OUTPUT_BUCKET}/{file_name} in {duration:.2f}s"
            )
            return "processed"

        is_pdf = file_name.lower().endswith(".pdf")
        if is_pdf:
            pdf_bytes = blob.download_as_bytes()
            pdf_text, already_cleaned = extract_pdf_text(
                client,
                audit,
                file_name,
                pdf_bytes,
                f"gs://{INPUT_BUCKET}/{file_name}",
            )
            cleaned = pdf_text if already_cleaned else clean_text(client, audit, file_name, pdf_text)
        else:
            raw_text = blob.download_as_text(encoding="utf-8")
            cleaned = clean_text(client, audit, file_name, raw_text)

        metadata = None
        if is_pdf:
            source_url = pdf_urls.get(file_name)
            if source_url:
                cleaned = add_source_url(cleaned, source_url)
                metadata = {"source_url": source_url}
            else:
                audit.warning(
                    f"No source URL found for PDF '{file_name}' in master_urls.json"
                )

        output_blob = output_bucket.blob(file_name)
        if metadata:
            output_blob.metadata = metadata
        output_blob.upload_from_string(
            cleaned, content_type="text/plain; charset=utf-8"
        )
    except Exception as exc:
        audit.failure(f"Failed to process file '{file_name}'", exc)
        return "failed"

    duration = time.perf_counter() - started
    audit.info(
        f"Cleansed file '{file_name}' from gs://{INPUT_BUCKET}/{file_name} "
        f"to gs://{OUTPUT_BUCKET}/{file_name} ({len(cleaned)} chars in {duration:.2f}s)"
    )
    return "processed"


# --- 5. PIPELINE ORCHESTRATION ---


def run_pipeline(audit: AuditLog) -> int:
    """Sub-logic: drive the whole run and return the process exit code."""
    started = time.perf_counter()
    audit.info(
        f"Pipeline started (session_id={audit.session_id}, model={MODEL}, "
        f"input_bucket='{INPUT_BUCKET}', output_bucket='{OUTPUT_BUCKET}')"
    )

    try:
        client = create_client(audit)
        input_bucket, output_bucket, raw_files, pdf_urls = discover_gcs_files(audit)
    except Exception:
        audit.error("Pipeline aborted before processing any file")
        return 1

    counts = {"processed": 0, "failed": 0}
    if raw_files:
        workers = min(MAX_WORKERS, len(raw_files))
        audit.info(f"Processing {len(raw_files)} file(s) with {workers} worker(s)")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    process_gcs_file,
                    client,
                    audit,
                    input_bucket,
                    output_bucket,
                    raw_file,
                    pdf_urls,
                ): raw_file
                for raw_file in raw_files
            }
            for future in as_completed(futures):
                raw_file = futures[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    audit.failure(f"Unhandled error while processing file '{raw_file}'", exc)
                    outcome = "failed"
                counts[outcome] += 1

    duration = time.perf_counter() - started
    summary = (
        f"Pipeline finished (processed={counts['processed']}, failed={counts['failed']}, "
        f"duration={duration:.2f}s)"
    )
    if counts["failed"]:
        audit.error(summary)
        return 1
    audit.info(summary)
    return 0


# --- 6. CLI ENTRY POINT ---


def main() -> int:
    session_id = uuid.uuid4().hex

    audit = AuditLog(session_id)

    audit.info(
        f"Application run started (session_id={session_id}, model={MODEL}, "
        f"log_level={logging.getLevelName(LOG_LEVEL)})"
    )

    if not validate_settings(audit):
        return 1

    audit.info(
        f"GCS storage ready (input='gs://{INPUT_BUCKET}', output='gs://{OUTPUT_BUCKET}')"
    )

    return run_pipeline(audit)


if __name__ == "__main__":
    sys.exit(main())
