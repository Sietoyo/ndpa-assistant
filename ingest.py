import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import pdfplumber
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document


# ============================================================
# Configuration
# ============================================================
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", PROJECT_ROOT / "vectorstore"))

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Chunking settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "950"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "180"))
MIN_CHUNK_SIZE = int(os.getenv("MIN_CHUNK_SIZE", "220"))

# Extraction settings
TEXT_PREVIEW_CHARS = int(os.getenv("TEXT_PREVIEW_CHARS", "180"))
MAX_SUBSECTION_MARKERS = int(os.getenv("MAX_SUBSECTION_MARKERS", "12"))
PREFERRED_PDF_GLOB = os.getenv("PDF_GLOB", "*.pdf")

# Manifest filename
MANIFEST_FILENAME = "manifest.json"


# ============================================================
# Regex patterns
# ============================================================
PART_PATTERN = re.compile(
    r"^\s*(PART|CHAPTER)\s+([IVXLC0-9A-Z]+)\b[\s\-\–\—:]*?(.*)$",
    re.IGNORECASE,
)

SECTION_INLINE_PATTERN = re.compile(
    r"^\s*(?:section\s+)?(\d{1,3}[A-Za-z]?)\s*[\.\-:)]\s+(.+?)\s*$",
    re.IGNORECASE,
)

SECTION_WORD_PATTERN = re.compile(
    r"^\s*section\s+(\d{1,3}[A-Za-z]?)\s+(.+?)\s*$",
    re.IGNORECASE,
)

SECTION_NUMBER_ONLY_PATTERN = re.compile(
    r"^\s*(?:section\s+)?(\d{1,3}[A-Za-z]?)\s*[\.\-:)]?\s*$",
    re.IGNORECASE,
)

SUBSECTION_MARKER_PATTERN = re.compile(
    r"\(([0-9]+|[a-z]+|[ivxlcdm]+)\)",
    re.IGNORECASE,
)

WHITESPACE_PATTERN = re.compile(r"[ \t]+")
MULTI_BLANK_LINES_PATTERN = re.compile(r"\n{3,}")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


# ============================================================
# Data containers
# ============================================================
@dataclass
class PageRecord:
    source_file: str
    source_name: str
    page_number: int
    text: str
    extraction_method: str


@dataclass
class SegmentBuilder:
    source_file: str
    source_name: str
    segment_type: str = "section"
    part_heading: Optional[str] = None
    chapter_heading: Optional[str] = None
    section_number: Optional[str] = None
    section_heading: Optional[str] = None
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    lines: List[str] = field(default_factory=list)

    def add_line(self, line: str, page_number: int) -> None:
        cleaned = clean_line(line)
        if not cleaned:
            return
        self.lines.append(cleaned)
        if self.start_page is None:
            self.start_page = page_number
        self.end_page = page_number

    def has_meaningful_text(self) -> bool:
        combined = "\n".join(self.lines).strip()
        return len(clean_text_inline(combined)) > 0

    def to_segment_dict(self) -> Dict:
        content = normalize_block_text("\n".join(self.lines))
        subsection_markers = extract_subsection_markers(content)
        return {
            "source_file": self.source_file,
            "source_name": self.source_name,
            "segment_type": self.segment_type,
            "part_heading": self.part_heading,
            "chapter_heading": self.chapter_heading,
            "section_number": self.section_number,
            "section_heading": self.section_heading,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "page_span": format_page_span(self.start_page, self.end_page),
            "subsection_markers": subsection_markers,
            "text": content,
            "text_preview": short_preview(content, TEXT_PREVIEW_CHARS),
        }


# ============================================================
# General helpers
# ============================================================
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_text_inline(text: str) -> str:
    text = text or ""
    text = text.replace("\x00", " ")
    text = text.replace("\u00A0", " ")
    text = MULTI_SPACE_PATTERN.sub(" ", text)
    return text.strip()


def clean_line(text: str) -> str:
    text = text or ""
    text = text.replace("\x00", " ")
    text = text.replace("\u00A0", " ")
    text = WHITESPACE_PATTERN.sub(" ", text)
    return text.strip()


def normalize_block_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", " ").replace("\u00A0", " ")

    normalized_lines = []
    for raw_line in text.splitlines():
        line = clean_line(raw_line)
        normalized_lines.append(line)

    text = "\n".join(normalized_lines)
    text = MULTI_BLANK_LINES_PATTERN.sub("\n\n", text)
    return text.strip()


def short_preview(text: str, max_chars: int = 180) -> str:
    cleaned = clean_text_inline(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "..."


def looks_upperish(text: str) -> bool:
    stripped = clean_line(text)
    if not stripped:
        return False
    letters = [ch for ch in stripped if ch.isalpha()]
    if not letters:
        return False
    upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters)
    return upper_ratio >= 0.7


def format_page_span(start_page: Optional[int], end_page: Optional[int]) -> Optional[str]:
    if start_page is None and end_page is None:
        return None
    if start_page == end_page:
        return str(start_page)
    return f"{start_page}-{end_page}"


def extract_subsection_markers(text: str) -> List[str]:
    markers = []
    seen = set()

    for match in SUBSECTION_MARKER_PATTERN.finditer(text or ""):
        marker = match.group(0)
        if marker not in seen:
            seen.add(marker)
            markers.append(marker)

    return markers[:MAX_SUBSECTION_MARKERS]


def safe_int(value) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ensure_clean_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


# ============================================================
# PDF extraction
# ============================================================
def score_extracted_text(text: str) -> int:
    if not text:
        return 0
    cleaned = normalize_block_text(text)
    alpha_count = sum(1 for ch in cleaned if ch.isalpha())
    digit_count = sum(1 for ch in cleaned if ch.isdigit())
    return len(cleaned) + alpha_count + digit_count


def extract_text_from_pdf(pdf_path: Path) -> List[PageRecord]:
    """
    Extract page text using pdfplumber as the primary extractor,
    with PyMuPDF fallback per page when it appears stronger.
    """
    page_records: List[PageRecord] = []

    with pdfplumber.open(str(pdf_path)) as plumber_pdf, fitz.open(str(pdf_path)) as fitz_pdf:
        page_count = max(len(plumber_pdf.pages), len(fitz_pdf))

        for page_index in range(page_count):
            page_number = page_index + 1

            plumber_text = ""
            fitz_text = ""

            if page_index < len(plumber_pdf.pages):
                try:
                    plumber_text = plumber_pdf.pages[page_index].extract_text() or ""
                except Exception:
                    plumber_text = ""

            if page_index < len(fitz_pdf):
                try:
                    fitz_text = fitz_pdf[page_index].get_text("text") or ""
                except Exception:
                    fitz_text = ""

            plumber_score = score_extracted_text(plumber_text)
            fitz_score = score_extracted_text(fitz_text)

            if plumber_score >= fitz_score:
                chosen_text = plumber_text
                chosen_method = "pdfplumber"
            else:
                chosen_text = fitz_text
                chosen_method = "pymupdf"

            chosen_text = normalize_block_text(chosen_text)

            page_records.append(
                PageRecord(
                    source_file=str(pdf_path),
                    source_name=pdf_path.name,
                    page_number=page_number,
                    text=chosen_text,
                    extraction_method=chosen_method,
                )
            )

    return page_records


# ============================================================
# Structural detection
# ============================================================
def detect_part_or_chapter(lines: List[str], index: int) -> Tuple[Optional[str], Optional[str], int]:
    """
    Returns:
    - detected kind: 'part' or 'chapter' or None
    - detected heading text
    - number of lines consumed
    """
    line = clean_line(lines[index])
    if not line:
        return None, None, 0

    match = PART_PATTERN.match(line)
    if not match:
        return None, None, 0

    kind = match.group(1).strip().lower()
    numeral = match.group(2).strip()
    remainder = clean_line(match.group(3) or "")

    heading = f"{match.group(1).upper()} {numeral}"
    consumed = 1

    if remainder:
        heading = f"{heading} - {remainder}"
    else:
        next_index = index + 1
        if next_index < len(lines):
            next_line = clean_line(lines[next_index])
            if (
                next_line
                and len(next_line) <= 140
                and not SECTION_INLINE_PATTERN.match(next_line)
                and not SECTION_WORD_PATTERN.match(next_line)
                and not PART_PATTERN.match(next_line)
            ):
                heading = f"{heading} - {next_line}"
                consumed = 2

    return kind, heading, consumed


def looks_like_section_title(text: str) -> bool:
    line = clean_line(text)
    if not line:
        return False

    if len(line) > 180:
        return False

    if line.endswith(";"):
        return False

    if line.lower().startswith(("whereas", "provided that", "subject to")):
        return False

    return True


def detect_section_heading(lines: List[str], index: int) -> Tuple[Optional[str], Optional[str], int]:
    """
    Returns:
    - section_number
    - section_heading
    - consumed_lines
    """
    line = clean_line(lines[index])
    if not line:
        return None, None, 0

    # Case 1: "Section 5 Right to ... "
    word_match = SECTION_WORD_PATTERN.match(line)
    if word_match:
        section_number = word_match.group(1).strip()
        section_heading = clean_line(word_match.group(2))
        if looks_like_section_title(section_heading):
            return section_number, section_heading, 1

    # Case 2: "5. Right to ..." or "5 - Right to ..."
    inline_match = SECTION_INLINE_PATTERN.match(line)
    if inline_match:
        section_number = inline_match.group(1).strip()
        section_heading = clean_line(inline_match.group(2))
        if looks_like_section_title(section_heading):
            return section_number, section_heading, 1

    # Case 3: line is only "5" or "Section 5", next line is title
    only_number_match = SECTION_NUMBER_ONLY_PATTERN.match(line)
    if only_number_match and index + 1 < len(lines):
        next_line = clean_line(lines[index + 1])
        if (
            next_line
            and looks_like_section_title(next_line)
            and not PART_PATTERN.match(next_line)
            and not SECTION_INLINE_PATTERN.match(next_line)
            and not SECTION_WORD_PATTERN.match(next_line)
        ):
            section_number = only_number_match.group(1).strip()
            section_heading = next_line
            return section_number, section_heading, 2

    return None, None, 0


# ============================================================
# Segment building
# ============================================================
def flush_segment_if_needed(
    segments: List[Dict],
    current_segment: Optional[SegmentBuilder],
) -> Optional[SegmentBuilder]:
    if current_segment and current_segment.has_meaningful_text():
        segments.append(current_segment.to_segment_dict())
    return None


def parse_segments_from_pages(page_records: List[PageRecord]) -> List[Dict]:
    segments: List[Dict] = []
    current_segment: Optional[SegmentBuilder] = None

    current_part_heading: Optional[str] = None
    current_chapter_heading: Optional[str] = None

    if not page_records:
        return segments

    source_file = page_records[0].source_file
    source_name = page_records[0].source_name

    for page in page_records:
        page_lines = [clean_line(line) for line in page.text.splitlines()]
        page_lines = [line for line in page_lines if line]

        if not page_lines:
            continue

        line_index = 0
        while line_index < len(page_lines):
            line = page_lines[line_index]

            # Detect PART / CHAPTER headings
            kind, heading, consumed = detect_part_or_chapter(page_lines, line_index)
            if kind and heading:
                if kind == "part":
                    current_part_heading = heading
                elif kind == "chapter":
                    current_chapter_heading = heading

                # Preserve heading text inside the current segment if one exists,
                # otherwise start a front-matter / contextual segment.
                if current_segment is None:
                    current_segment = SegmentBuilder(
                        source_file=source_file,
                        source_name=source_name,
                        segment_type="front_matter",
                        part_heading=current_part_heading,
                        chapter_heading=current_chapter_heading,
                    )
                else:
                    current_segment.part_heading = current_part_heading
                    current_segment.chapter_heading = current_chapter_heading

                current_segment.add_line(heading, page.page_number)
                line_index += consumed
                continue

            # Detect section headings
            section_number, section_heading, consumed = detect_section_heading(page_lines, line_index)
            if section_number and section_heading:
                current_segment = flush_segment_if_needed(segments, current_segment)

                current_segment = SegmentBuilder(
                    source_file=source_file,
                    source_name=source_name,
                    segment_type="section",
                    part_heading=current_part_heading,
                    chapter_heading=current_chapter_heading,
                    section_number=section_number,
                    section_heading=section_heading,
                )

                canonical_heading = f"Section {section_number} - {section_heading}"
                current_segment.add_line(canonical_heading, page.page_number)

                line_index += consumed
                continue

            # Default path: add content
            if current_segment is None:
                current_segment = SegmentBuilder(
                    source_file=source_file,
                    source_name=source_name,
                    segment_type="front_matter",
                    part_heading=current_part_heading,
                    chapter_heading=current_chapter_heading,
                )

            current_segment.add_line(line, page.page_number)
            line_index += 1

    flush_segment_if_needed(segments, current_segment)
    return segments


# ============================================================
# Chunking
# ============================================================
def find_best_breakpoint(text: str, start: int, tentative_end: int) -> int:
    """
    Try to break near the end of the chunk at a natural boundary.
    """
    if tentative_end >= len(text):
        return len(text)

    lower_bound = start + int((tentative_end - start) * 0.65)
    search_window = text[lower_bound:tentative_end]

    break_candidates = [
        "\n\n",
        "\n",
        ". ",
        "; ",
        ": ",
        ", ",
        " ",
    ]

    best_break = -1
    best_length = -1

    for candidate in break_candidates:
        pos = search_window.rfind(candidate)
        if pos != -1 and pos > best_length:
            best_length = pos
            best_break = lower_bound + pos + len(candidate)

    if best_break > start:
        return best_break

    return tentative_end


def chunk_text_safely(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    text = normalize_block_text(text)
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        tentative_end = min(start + chunk_size, text_len)
        end = find_best_breakpoint(text, start, tentative_end)

        if end <= start:
            end = min(start + chunk_size, text_len)

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = max(0, end - chunk_overlap)
        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def merge_tiny_tail_chunk(chunks: List[str], min_chunk_size: int) -> List[str]:
    if len(chunks) < 2:
        return chunks

    if len(clean_text_inline(chunks[-1])) < min_chunk_size:
        merged = chunks[:-2] + [f"{chunks[-2]}\n\n{chunks[-1]}"]
        return merged

    return chunks


# ============================================================
# Document construction
# ============================================================
def build_chunk_documents_from_segments(segments: List[Dict]) -> List[Document]:
    documents: List[Document] = []
    global_chunk_id = 1

    for segment_index, segment in enumerate(segments, start=1):
        segment_text = segment.get("text", "")
        if not segment_text.strip():
            continue

        raw_chunks = chunk_text_safely(
            text=segment_text,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        raw_chunks = merge_tiny_tail_chunk(raw_chunks, MIN_CHUNK_SIZE)

        for segment_chunk_index, chunk_text in enumerate(raw_chunks, start=1):
            chunk_markers = extract_subsection_markers(chunk_text)

            metadata = {
                "source": segment["source_file"],
                "source_file": segment["source_file"],
                "source_name": segment["source_name"],
                "page": segment["start_page"],
                "page_number": segment["start_page"],
                "page_start": segment["start_page"],
                "page_end": segment["end_page"],
                "page_span": segment["page_span"],
                "segment_type": segment["segment_type"],
                "segment_id": f"seg-{segment_index:04d}",
                "chunk_id": f"chunk-{global_chunk_id:04d}",
                "chunk_index_within_segment": segment_chunk_index,
                "chunk_char_count": len(chunk_text),
                "section_number": segment["section_number"],
                "section_heading": segment["section_heading"],
                "section_title": segment["section_heading"],  # helpful alias
                "part_heading": segment["part_heading"],
                "chapter_heading": segment["chapter_heading"],
                "subsection_markers": chunk_markers or segment["subsection_markers"],
                "text_preview": short_preview(chunk_text, TEXT_PREVIEW_CHARS),
            }

            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata=metadata,
                )
            )
            global_chunk_id += 1

    return documents


# ============================================================
# Manifest helpers
# ============================================================
def summarize_file_stats(
    pdf_path: Path,
    page_records: List[PageRecord],
    segments: List[Dict],
    chunk_documents: List[Document],
) -> Dict:
    extraction_counts = Counter(page.extraction_method for page in page_records)
    section_segments = [s for s in segments if s.get("segment_type") == "section"]

    return {
        "source_name": pdf_path.name,
        "source_file": str(pdf_path),
        "page_count": len(page_records),
        "segment_count": len(segments),
        "section_segment_count": len(section_segments),
        "chunk_count": len(chunk_documents),
        "extraction_methods": dict(extraction_counts),
    }


def write_manifest(
    vectorstore_dir: Path,
    manifest_data: Dict,
) -> None:
    manifest_path = vectorstore_dir / MANIFEST_FILENAME
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)


# ============================================================
# Main ingestion flow
# ============================================================
def discover_pdf_files(data_dir: Path) -> List[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(data_dir.glob(PREFERRED_PDF_GLOB))
    pdf_files = [path for path in pdf_files if path.is_file()]

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in {data_dir} matching pattern '{PREFERRED_PDF_GLOB}'."
        )

    return pdf_files


def build_vectorstore(documents: List[Document], vectorstore_dir: Path) -> None:
    if not documents:
        raise ValueError("No documents were produced for vectorstore creation.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(documents, embeddings)

    ensure_clean_directory(vectorstore_dir)
    vectorstore.save_local(str(vectorstore_dir))


def run_ingestion() -> None:
    print("=" * 72)
    print("NDPA Assistant - Ingestion Pipeline")
    print("=" * 72)
    print(f"Project root:    {PROJECT_ROOT}")
    print(f"Data directory:  {DATA_DIR}")
    print(f"Vectorstore dir: {VECTORSTORE_DIR}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Chunk size:      {CHUNK_SIZE}")
    print(f"Chunk overlap:   {CHUNK_OVERLAP}")
    print("-" * 72)

    pdf_files = discover_pdf_files(DATA_DIR)
    print(f"Found {len(pdf_files)} PDF file(s).")

    all_page_records: List[PageRecord] = []
    all_segments: List[Dict] = []
    all_documents: List[Document] = []
    per_file_summaries: List[Dict] = []

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        page_records = extract_text_from_pdf(pdf_path)
        print(f"  Extracted page records: {len(page_records)}")

        non_empty_pages = sum(1 for page in page_records if page.text.strip())
        print(f"  Non-empty pages:        {non_empty_pages}")

        segments = parse_segments_from_pages(page_records)
        print(f"  Parsed segments:        {len(segments)}")

        chunk_documents = build_chunk_documents_from_segments(segments)
        print(f"  Chunk documents:        {len(chunk_documents)}")

        all_page_records.extend(page_records)
        all_segments.extend(segments)
        all_documents.extend(chunk_documents)

        per_file_summaries.append(
            summarize_file_stats(
                pdf_path=pdf_path,
                page_records=page_records,
                segments=segments,
                chunk_documents=chunk_documents,
            )
        )

    print("\n" + "-" * 72)
    print(f"Total pages extracted:    {len(all_page_records)}")
    print(f"Total segments parsed:    {len(all_segments)}")
    print(f"Total chunks generated:   {len(all_documents)}")
    print("-" * 72)

    build_vectorstore(all_documents, VECTORSTORE_DIR)

    manifest = {
        "created_at_utc": utc_now_iso(),
        "project_name": "NDPA 2023 Q&A Assistant",
        "embedding_model": EMBEDDING_MODEL,
        "data_dir": str(DATA_DIR),
        "vectorstore_dir": str(VECTORSTORE_DIR),
        "pdf_glob": PREFERRED_PDF_GLOB,
        "settings": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "min_chunk_size": MIN_CHUNK_SIZE,
            "text_preview_chars": TEXT_PREVIEW_CHARS,
            "max_subsection_markers": MAX_SUBSECTION_MARKERS,
        },
        "totals": {
            "pdf_count": len(pdf_files),
            "page_count": len(all_page_records),
            "segment_count": len(all_segments),
            "chunk_count": len(all_documents),
        },
        "files": per_file_summaries,
        "metadata_fields_stored_per_chunk": [
            "source",
            "source_file",
            "source_name",
            "page",
            "page_number",
            "page_start",
            "page_end",
            "page_span",
            "segment_type",
            "segment_id",
            "chunk_id",
            "chunk_index_within_segment",
            "chunk_char_count",
            "section_number",
            "section_heading",
            "section_title",
            "part_heading",
            "chapter_heading",
            "subsection_markers",
            "text_preview",
        ],
        "notes": [
            "Extraction uses pdfplumber with per-page PyMuPDF fallback when stronger.",
            "Segments are built using heuristic detection of PART/CHAPTER and section headings.",
            "Chunking is section-aware first, then character-window chunking with overlap.",
            "Section detection is heuristic and should be validated against the actual NDPA PDF output.",
        ],
    }

    write_manifest(VECTORSTORE_DIR, manifest)

    print("Vectorstore saved successfully.")
    print(f"Saved vectorstore to: {VECTORSTORE_DIR}")
    print(f"Saved manifest to:    {VECTORSTORE_DIR / MANIFEST_FILENAME}")
    print("=" * 72)


if __name__ == "__main__":
    run_ingestion()