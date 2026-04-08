import os
import re
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()


def get_setting(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value

    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass

    return default


# ============================================================
# Configuration
# ============================================================
APP_TITLE = "NDPA 2023 Q&A Assistant"
APP_DESCRIPTION = (
    "Ask plain-English questions about the Nigeria Data Protection Act, 2023. "
    "Answers are grounded in retrieved excerpts from the Act."
)
DISCLAIMER = (
    "This assistant provides general information about the Nigeria Data Protection Act, 2023. "
    "It is not legal advice."
)

VECTORSTORE_DIR = get_setting("VECTORSTORE_DIR", "vectorstore")
EMBEDDING_MODEL = get_setting(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

GEMINI_API_KEY = get_setting("GEMINI_API_KEY", "")
GEMINI_MODEL = get_setting("GEMINI_MODEL", "gemini-3-flash-preview")

TOP_K = int(get_setting("TOP_K", "6"))
RELEVANCE_THRESHOLD = float(get_setting("RELEVANCE_THRESHOLD", "1.15"))
MAX_CONTEXT_CHARS = int(get_setting("MAX_CONTEXT_CHARS", "12000"))
MIN_QUERY_LEN = int(get_setting("MIN_QUERY_LEN", "12"))

SEARCH_MULTIPLIER = int(get_setting("SEARCH_MULTIPLIER", "3"))
NEIGHBOR_WINDOW = int(get_setting("NEIGHBOR_WINDOW", "1"))
MAX_RETRIEVAL_CANDIDATES = int(get_setting("MAX_RETRIEVAL_CANDIDATES", "24"))
MAX_EXPANDED_SOURCES = int(get_setting("MAX_EXPANDED_SOURCES", "8"))

DEFAULT_SOURCE_PREVIEW_CHARS = 700

APP_QUESTION_PATTERNS = [
    "who are you",
    "what can you do",
    "how do you work",
    "how does this app work",
    "what is this app",
    "how should i use this",
    "are you a lawyer",
    "can you give legal advice",
]

OFF_TOPIC_PATTERNS = [
    r"\bweather\b",
    r"\bfootball\b",
    r"\bpremier league\b",
    r"\bmovie\b",
    r"\bmusic\b",
    r"\bbitcoin\b",
    r"\brecipe\b",
    r"\brelationship\b",
    r"\bpython\b",
    r"\bpolitics\b",
    r"\bpresident\b",
    r"\bnet worth\b",
]

NDPA_HINT_TERMS = [
    "ndpa",
    "nigeria data protection act",
    "data protection",
    "personal data",
    "sensitive personal data",
    "data subject",
    "data controller",
    "data processor",
    "controller",
    "processor",
    "consent",
    "breach",
    "privacy",
    "child",
    "rights",
    "penalty",
    "commission",
    "transfer",
    "complaint",
    "retention",
    "objective",
    "objectives",
    "definition",
    "defined",
]

STOPWORDS = {
    "the",
    "a",
    "an",
    "of",
    "under",
    "and",
    "or",
    "to",
    "for",
    "in",
    "on",
    "by",
    "with",
    "what",
    "who",
    "when",
    "where",
    "why",
    "how",
    "is",
    "are",
    "does",
    "do",
    "can",
    "counts",
    "count",
    "mean",
    "means",
    "about",
    "act",
    "ndpa",
    "2023",
}

OBJECTIVE_HINTS = [
    "objective",
    "objectives",
    "aim",
    "aims",
    "purpose",
    "purposes",
]

DEFINITION_HINTS = [
    "what is",
    "what are",
    "what counts as",
    "what does",
    "define",
    "definition",
    "meaning of",
    "who is",
    "who are",
]


# ============================================================
# Streamlit page setup
# ============================================================
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ NDPA 2023 Q&A Assistant")
st.caption(APP_DESCRIPTION)
st.info(DISCLAIMER)


# ============================================================
# Helper functions
# ============================================================
def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def truncate_text(text: str, max_chars: int) -> str:
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def clean_source_preview(text: str, max_chars: int) -> str:
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return ""

    if cleaned and cleaned[0].islower():
        boundary_matches = [
            cleaned.find(". "),
            cleaned.find("; "),
            cleaned.find(": "),
            cleaned.find("? "),
            cleaned.find("! "),
            cleaned.find(" "),
        ]
        boundary_matches = [pos for pos in boundary_matches if pos != -1]
        if boundary_matches:
            cut = min(boundary_matches) + 1
            cleaned = cleaned[cut:].lstrip()

    if len(cleaned) <= max_chars:
        return cleaned

    return cleaned[: max_chars - 3].rstrip() + "..."


def normalize_for_match(text: str) -> str:
    return normalize_whitespace(text).lower()


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z][a-zA-Z\-]{1,}", (text or "").lower())


def keyword_terms(text: str) -> List[str]:
    tokens = tokenize(text)
    return [tok for tok in tokens if tok not in STOPWORDS]


def overlap_count(query_terms: List[str], text: str) -> int:
    haystack = normalize_for_match(text)
    return sum(1 for term in query_terms if term in haystack)


def is_app_question(query: str) -> bool:
    q = normalize_for_match(query)
    return any(pattern in q for pattern in APP_QUESTION_PATTERNS)


def is_off_topic(query: str) -> bool:
    q = normalize_for_match(query)

    if any(term in q for term in NDPA_HINT_TERMS):
        return False

    return any(re.search(pattern, q) for pattern in OFF_TOPIC_PATTERNS)


def is_vague_question(query: str) -> bool:
    q = normalize_for_match(query)

    if len(q) < MIN_QUERY_LEN:
        return True

    vague_exact = {
        "explain",
        "help",
        "more",
        "tell me more",
        "can you explain",
        "explain this",
        "what about this",
    }
    if q in vague_exact:
        return True

    if len(q.split()) <= 3 and not any(term in q for term in NDPA_HINT_TERMS):
        return True

    return False


def safe_response_text(response: Any) -> str:
    try:
        if getattr(response, "text", None):
            return response.text.strip()
    except Exception:
        pass

    try:
        candidates = getattr(response, "candidates", None)
        if candidates:
            parts = []
            for candidate in candidates:
                content = getattr(candidate, "content", None)
                if not content:
                    continue
                for part in getattr(content, "parts", []):
                    text = getattr(part, "text", None)
                    if text:
                        parts.append(text)
            if parts:
                return "\n".join(parts).strip()
    except Exception:
        pass

    return ""


def classify_confidence(best_score: float, source_count: int) -> str:
    if source_count == 0:
        return "Low"
    if best_score <= 0.70 and source_count >= 3:
        return "High"
    if best_score <= 1.00 and source_count >= 2:
        return "Medium"
    return "Low"


def metadata_to_citation(metadata: Dict[str, Any], index: int) -> str:
    section_number = metadata.get("section_number")
    section_heading = metadata.get("section_heading")
    page_span = metadata.get("page_span")
    page_number = metadata.get("page_number")

    bits = []
    if section_number:
        bits.append(f"Section {section_number}")
    if section_heading:
        bits.append(str(section_heading))
    if page_span:
        bits.append(f"pp. {page_span}")
    elif page_number:
        bits.append(f"p. {page_number}")

    if bits:
        return f"[S{index}] " + " — ".join(bits)
    return f"[S{index}] NDPA source chunk"


def metadata_to_label(metadata: Dict[str, Any], index: int) -> str:
    part_heading = metadata.get("part_heading")
    chapter_heading = metadata.get("chapter_heading")
    section_heading = metadata.get("section_heading")
    segment_type = metadata.get("segment_type")
    page_span = metadata.get("page_span")

    bits = []
    if part_heading:
        bits.append(str(part_heading))
    if chapter_heading:
        bits.append(str(chapter_heading))
    if section_heading:
        bits.append(str(section_heading))
    elif segment_type:
        bits.append(str(segment_type).replace("_", " ").title())
    if page_span:
        bits.append(f"pp. {page_span}")

    if bits:
        return " | ".join(bits)

    return f"Source {index}"


def app_help_response() -> str:
    return (
        "I answer questions about the Nigeria Data Protection Act, 2023 using retrieved excerpts from the Act. "
        "I can help explain rights, duties, consent, personal data, breaches, transfers, penalties, "
        "and other NDPA topics. I do not provide case-specific legal advice.\n\n"
        "This is not legal advice."
    )


def vague_question_response() -> str:
    return (
        "Please ask a more specific question so I can retrieve the right part of the Act. "
        "For example: 'What rights does a data subject have under the NDPA?' "
        "or 'When can personal data be processed without consent under the NDPA?'\n\n"
        "This is not legal advice."
    )


def off_topic_response() -> str:
    return (
        "I can only help with questions about the Nigeria Data Protection Act, 2023 and related "
        "data-protection topics covered by the Act. Please ask an NDPA-related question.\n\n"
        "This is not legal advice."
    )


def weak_evidence_response() -> str:
    return (
        "I could not find strong enough support in the retrieved NDPA excerpts to answer that confidently. "
        "Please try asking the question more specifically or verify the cited sections of the Act directly.\n\n"
        "This is not legal advice."
    )


# ============================================================
# Query understanding
# ============================================================
def detect_query_intent(query: str) -> str:
    q = normalize_for_match(query)

    if any(term in q for term in OBJECTIVE_HINTS):
        return "objectives"

    if any(phrase in q for phrase in DEFINITION_HINTS):
        return "definition"

    return "general"


def extract_subject_hint(query: str) -> str:
    q = normalize_whitespace(query)
    lowered = q.lower()

    patterns = [
        r"what counts as (.+?) under the act\??$",
        r"what counts as (.+?) under the ndpa\??$",
        r"what is (.+?) under the act\??$",
        r"what is (.+?) under the ndpa\??$",
        r"who is (.+?) under the act\??$",
        r"who is (.+?) under the ndpa\??$",
        r"define (.+?)\??$",
        r"what does (.+?) mean\??$",
        r"meaning of (.+?)\??$",
    ]

    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            subject = normalize_whitespace(match.group(1))
            subject = re.sub(r"\bthe\b", "", subject).strip()
            return subject

    return ""


def build_query_variants(query: str) -> List[str]:
    cleaned = normalize_whitespace(query)
    lowered = cleaned.lower()
    intent = detect_query_intent(cleaned)
    subject = extract_subject_hint(cleaned)

    variants: List[str] = [cleaned]

    if "ndpa" not in lowered and "nigeria data protection act" not in lowered:
        variants.append(f"{cleaned} Nigeria Data Protection Act 2023")

    if intent == "objectives":
        variants.extend(
            [
                "Objectives of the Nigeria Data Protection Act 2023",
                "Section 1 Objectives Nigeria Data Protection Act 2023",
                "NDPA 2023 objectives section",
            ]
        )

    if intent == "definition" and subject:
        variants.extend(
            [
                f'"{subject}" definition NDPA 2023',
                f'"{subject}" means NDPA 2023',
                f'Section interpretation "{subject}" NDPA 2023',
                f"{subject} definition Nigeria Data Protection Act 2023",
            ]
        )

    if "personal data" in lowered:
        variants.extend(
            [
                '"personal data" definition NDPA 2023',
                "personal data means Nigeria Data Protection Act 2023",
            ]
        )

    if "sensitive personal data" in lowered:
        variants.extend(
            [
                '"sensitive personal data" definition NDPA 2023',
                "sensitive personal data means Nigeria Data Protection Act 2023",
            ]
        )

    if "data processor" in lowered:
        variants.extend(
            [
                '"data processor" definition NDPA 2023',
                "data processor means Nigeria Data Protection Act 2023",
            ]
        )

    deduped: List[str] = []
    seen = set()
    for item in variants:
        norm = normalize_for_match(item)
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(item)

    return deduped[:6]


# ============================================================
# Resource loading
# ============================================================
@st.cache_resource(show_spinner=True)
def load_vectorstore() -> FAISS:
    vectorstore_path = Path(VECTORSTORE_DIR)
    if not vectorstore_path.exists():
        raise FileNotFoundError(
            f"Vectorstore folder not found: {vectorstore_path.resolve()}"
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = FAISS.load_local(
        folder_path=str(vectorstore_path),
        embeddings=embeddings,
        allow_dangerous_deserialization=True,
    )
    return db


@st.cache_resource(show_spinner=False)
def load_gemini_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing from local environment or Streamlit secrets."
        )
    return genai.Client()


@st.cache_resource(show_spinner=False)
def load_doc_indexes(_db: FAISS) -> Tuple[Dict[str, Any], Dict[str, List[Any]]]:
    docs_by_chunk_id: Dict[str, Any] = {}
    docs_by_segment_id: Dict[str, List[Any]] = defaultdict(list)

    raw_store = getattr(_db.docstore, "_dict", {})
    for doc in raw_store.values():
        metadata = doc.metadata or {}
        chunk_id = str(metadata.get("chunk_id") or "").strip()
        segment_id = str(metadata.get("segment_id") or "").strip()

        if chunk_id:
            docs_by_chunk_id[chunk_id] = doc

        if segment_id:
            docs_by_segment_id[segment_id].append(doc)

    for segment_id, docs in docs_by_segment_id.items():
        docs.sort(
            key=lambda d: int((d.metadata or {}).get("chunk_index_within_segment", 0) or 0)
        )

    return docs_by_chunk_id, docs_by_segment_id


# ============================================================
# Retrieval helpers
# ============================================================
def make_source_dict(doc: Any, score: float, index: int = 0) -> Dict[str, Any]:
    metadata = doc.metadata or {}
    page_content = normalize_whitespace(doc.page_content)

    return {
        "index": index,
        "score": float(score),
        "content": page_content,
        "metadata": metadata,
        "citation": metadata_to_citation(metadata, index) if index else "",
        "label": metadata_to_label(metadata, index) if index else "",
    }


def compute_rerank_score(source: Dict[str, Any], query: str) -> float:
    base_score = float(source["score"])
    metadata = source["metadata"] or {}
    content = source["content"]
    heading = str(metadata.get("section_heading") or "")
    section_number = str(metadata.get("section_number") or "")
    segment_type = str(metadata.get("segment_type") or "")
    terms = keyword_terms(query)
    intent = detect_query_intent(query)

    heading_overlap = overlap_count(terms, heading)
    content_overlap = overlap_count(terms, content)

    adjusted = base_score

    adjusted -= min(heading_overlap, 4) * 0.12
    adjusted -= min(content_overlap, 5) * 0.05

    if segment_type == "section":
        adjusted -= 0.04

    if intent == "objectives":
        if "objective" in heading.lower() or "objectives" in heading.lower():
            adjusted -= 0.35
        if section_number == "1":
            adjusted -= 0.18
        if "objective" in content.lower() or "objectives" in content.lower():
            adjusted -= 0.08

    if intent == "definition":
        if "interpretation" in heading.lower() or "definition" in heading.lower():
            adjusted -= 0.22
        if "means" in content.lower():
            adjusted -= 0.06

    subject = extract_subject_hint(query)
    if subject and subject in heading.lower():
        adjusted -= 0.25
    elif subject and subject in content.lower():
        adjusted -= 0.10

    return adjusted


def retrieve_candidate_sources(
    db: FAISS,
    query: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    search_k = min(MAX_RETRIEVAL_CANDIDATES, max(top_k * SEARCH_MULTIPLIER, top_k))
    query_variants = build_query_variants(query)

    deduped: Dict[str, Dict[str, Any]] = {}

    for variant in query_variants:
        results = db.similarity_search_with_score(variant, k=search_k)

        for doc, score in results:
            metadata = doc.metadata or {}
            content = normalize_whitespace(doc.page_content)
            if not content:
                continue

            chunk_id = str(metadata.get("chunk_id") or "")
            dedupe_key = chunk_id or f"{metadata.get('segment_id')}::{content[:120]}"

            source = make_source_dict(doc=doc, score=float(score))
            source["matched_query"] = variant
            source["rerank_score"] = compute_rerank_score(source, query)

            existing = deduped.get(dedupe_key)
            if existing is None or source["rerank_score"] < existing["rerank_score"]:
                deduped[dedupe_key] = source

    ranked = sorted(
        deduped.values(),
        key=lambda item: (item["rerank_score"], item["score"]),
    )

    return ranked[:MAX_RETRIEVAL_CANDIDATES]


def expand_sources_with_neighbors(
    candidate_sources: List[Dict[str, Any]],
    docs_by_segment_id: Dict[str, List[Any]],
    neighbor_window: int,
) -> List[Dict[str, Any]]:
    expanded: Dict[str, Dict[str, Any]] = {}

    for source in candidate_sources:
        metadata = source["metadata"] or {}
        segment_id = str(metadata.get("segment_id") or "")
        chunk_id = str(metadata.get("chunk_id") or "")
        chunk_index = int(metadata.get("chunk_index_within_segment", 0) or 0)

        if chunk_id and chunk_id not in expanded:
            expanded[chunk_id] = source

        if not segment_id or chunk_index < 0:
            continue

        segment_docs = docs_by_segment_id.get(segment_id, [])
        if not segment_docs:
            continue

        lower = chunk_index - neighbor_window
        upper = chunk_index + neighbor_window

        for doc in segment_docs:
            doc_meta = doc.metadata or {}
            doc_chunk_index = int(doc_meta.get("chunk_index_within_segment", 0) or 0)
            if lower <= doc_chunk_index <= upper:
                neighbor_chunk_id = str(doc_meta.get("chunk_id") or "")
                if not neighbor_chunk_id:
                    continue

                if neighbor_chunk_id not in expanded:
                    neighbor_source = make_source_dict(doc=doc, score=source["score"] + 0.02)
                    neighbor_source["matched_query"] = source.get("matched_query", "")
                    neighbor_source["rerank_score"] = source.get(
                        "rerank_score",
                        source["score"],
                    ) + 0.01
                    expanded[neighbor_chunk_id] = neighbor_source

    expanded_list = sorted(
        expanded.values(),
        key=lambda item: (
            int((item["metadata"] or {}).get("page_start", 0) or 0),
            str((item["metadata"] or {}).get("segment_id", "")),
            int((item["metadata"] or {}).get("chunk_index_within_segment", 0) or 0),
        ),
    )

    return expanded_list


def filter_relevant_sources(
    sources: List[Dict[str, Any]],
    threshold: float,
) -> List[Dict[str, Any]]:
    if not sources:
        return []

    filtered = [source for source in sources if source["rerank_score"] <= threshold]

    if not filtered:
        filtered = sources[:3]

    return filtered


def assign_display_fields(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    assigned: List[Dict[str, Any]] = []

    for idx, source in enumerate(sources, start=1):
        item = dict(source)
        item["index"] = idx
        item["citation"] = metadata_to_citation(item["metadata"], idx)
        item["label"] = metadata_to_label(item["metadata"], idx)
        assigned.append(item)

    return assigned


def build_context_block(sources: List[Dict[str, Any]], max_chars: int) -> str:
    blocks = []
    total_len = 0

    for source in sources:
        block = f"{source['citation']}\n{source['content']}\n"
        if total_len + len(block) > max_chars:
            break
        blocks.append(block)
        total_len += len(block)

    return "\n".join(blocks).strip()


def retrieve_sources(
    db: FAISS,
    query: str,
    top_k: int,
    docs_by_segment_id: Dict[str, List[Any]],
) -> List[Dict[str, Any]]:
    candidates = retrieve_candidate_sources(db=db, query=query, top_k=top_k)
    relevant = filter_relevant_sources(candidates, threshold=RELEVANCE_THRESHOLD)
    expanded = expand_sources_with_neighbors(
        candidate_sources=relevant[:top_k],
        docs_by_segment_id=docs_by_segment_id,
        neighbor_window=NEIGHBOR_WINDOW,
    )

    if not expanded:
        expanded = relevant[:top_k]

    expanded = expanded[:MAX_EXPANDED_SOURCES]
    return assign_display_fields(expanded)


# ============================================================
# Gemini generation
# ============================================================
def build_system_instruction() -> str:
    return textwrap.dedent(
        """
        You are an NDPA 2023 legal-text explainer assistant.

        Your job:
        - Answer questions about the Nigeria Data Protection Act, 2023 in plain English.
        - Use ONLY the provided retrieved source excerpts as your legal basis.
        - Do NOT invent rules, penalties, procedures, or interpretations not supported by the excerpts.
        - Do NOT provide case-specific legal advice.
        - If the excerpts are insufficient, say so clearly.
        - If the question is outside the Act or outside the app's scope, refuse briefly and redirect.
        - Keep the tone professional, careful, serious, and trustworthy.

        Answering rules:
        - Start with a direct answer in plain English.
        - Then explain briefly using only the retrieved text.
        - For definition questions, prefer quoted or paraphrased definitions grounded in the excerpts.
        - For section-heading questions, use the body text of the cited section if present.
        - Cite sources inline using the source tags exactly as provided, e.g. [S1], [S2].
        - Do not cite a source tag unless it appears in the context.
        - If support is limited, say so explicitly.
        - Do not overclaim certainty.
        - End with this exact sentence:
          This is not legal advice.
        """
    ).strip()


def build_user_prompt(query: str, context_block: str) -> str:
    return textwrap.dedent(
        f"""
        User question:
        {query}

        Retrieved NDPA excerpts:
        {context_block}

        Write a grounded answer that:
        1. answers the question in plain English,
        2. stays within the retrieved excerpts,
        3. cites the relevant source tags like [S1], [S2],
        4. clearly says if the excerpts are insufficient,
        5. ends with: This is not legal advice.
        """
    ).strip()


def generate_answer(client: genai.Client, query: str, context_block: str) -> str:
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=build_user_prompt(query, context_block),
            config=types.GenerateContentConfig(
                system_instruction=build_system_instruction(),
                temperature=0.2,
            ),
        )
    except genai_errors.ClientError as exc:
        message = str(exc).strip() or "Gemini request failed."

        if "api key" in message.lower():
            return (
                "Gemini API configuration error. Please check your GEMINI_API_KEY "
                "in the local .env file or Streamlit secrets.\n\n"
                "This is not legal advice."
            )

        if (
            "quota" in message.lower()
            or "rate" in message.lower()
            or "503" in message.lower()
            or "unavailable" in message.lower()
            or "high demand" in message.lower()
        ):
            return (
                "The AI model is temporarily unavailable due to high demand. "
                "Please try again in a moment.\n\n"
                "This is not legal advice."
            )

        return (
            f"Gemini request failed: {message}\n\n"
            "This is not legal advice."
        )

    except Exception as exc:
        return (
            f"Unexpected error while generating the answer: {exc}\n\n"
            "This is not legal advice."
        )

    text = safe_response_text(response)
    if not text:
        return (
            "I could not generate a reliable answer from the retrieved NDPA excerpts. "
            "Please try rephrasing your question more specifically.\n\n"
            "This is not legal advice."
        )

    if "This is not legal advice." not in text:
        text = text.rstrip() + "\n\nThis is not legal advice."

    return text.strip()


# ============================================================
# Rendering
# ============================================================
def render_source_cards(
    sources: List[Dict[str, Any]],
    preview_chars: int = DEFAULT_SOURCE_PREVIEW_CHARS,
) -> None:
    st.markdown("### Sources")
    for source in sources:
        with st.container(border=True):
            st.markdown(f"**{source['citation']}**")
            st.caption(
                f"{source['label']} • retrieval score: {source['score']:.3f}"
            )
            st.write(clean_source_preview(source["content"], preview_chars))


def render_example_prompts() -> None:
    st.markdown("### Example prompts")
    examples = [
        "What are the objectives of the NDPA, 2023?",
        "What counts as personal data under the Act?",
        "What is sensitive personal data under the NDPA?",
        "Who is a data processor under the NDPA?",
    ]

    cols = st.columns(2)
    for i, prompt in enumerate(examples):
        with cols[i % 2]:
            if st.button(prompt, key=f"example_{i}", use_container_width=True):
                st.session_state.pending_prompt = prompt


def render_question_guide() -> None:
    with st.expander("How to ask better questions"):
        st.markdown(
            """
            Ask about **one NDPA issue at a time** and name the topic clearly.

            **Good examples**
            - What are the objectives of the NDPA, 2023?
            - What counts as personal data under the Act?
            - What is sensitive personal data under the NDPA?
            - Who is a data processor under the NDPA?

            **Less helpful**
            - Explain
            - Tell me more
            - What about this?

            **Tip**
            Instead of `Explain consent`, try:
            `Under the NDPA, when is consent required for processing personal data?`
            """
        )


# ============================================================
# Session state
# ============================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("## Controls")

    if st.button("Reset chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_prompt = None
        st.rerun()

    with st.expander("Advanced settings"):
        top_k_ui = st.slider(
            "Retrieved chunks",
            min_value=3,
            max_value=10,
            value=TOP_K,
            step=1,
        )
        relevance_threshold_ui = st.slider(
            "Relevance threshold",
            min_value=0.50,
            max_value=2.00,
            value=float(RELEVANCE_THRESHOLD),
            step=0.05,
        )
        preview_chars_ui = st.slider(
            "Source preview length",
            min_value=120,
            max_value=1200,
            value=DEFAULT_SOURCE_PREVIEW_CHARS,
            step=40,
        )

    st.markdown("---")
    st.caption("Retrieval stays local. Gemini is used only for answer generation.")


# ============================================================
# Load core resources
# ============================================================
try:
    db = load_vectorstore()
    gemini_client = load_gemini_client()
    _, docs_by_segment_id = load_doc_indexes(db)
except Exception as exc:
    st.error(f"Startup error: {exc}")
    st.stop()


# ============================================================
# Display guide and existing chat history
# ============================================================
render_question_guide()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            render_source_cards(
                message["sources"],
                preview_chars=preview_chars_ui,
            )


# ============================================================
# Show example prompts when chat is empty
# ============================================================
if not st.session_state.messages:
    render_example_prompts()


# ============================================================
# Input handling
# ============================================================
user_query = st.chat_input("Ask a question about the Nigeria Data Protection Act, 2023")

if st.session_state.pending_prompt and not user_query:
    user_query = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_query:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant sections and drafting answer."):
            cleaned_query = normalize_whitespace(user_query)

            if is_app_question(cleaned_query):
                answer = app_help_response()
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": []}
                )
                st.stop()

            if is_vague_question(cleaned_query):
                answer = vague_question_response()
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": []}
                )
                st.stop()

            if is_off_topic(cleaned_query):
                answer = off_topic_response()
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": []}
                )
                st.stop()

            retrieved_sources = retrieve_sources(
                db=db,
                query=cleaned_query,
                top_k=top_k_ui,
                docs_by_segment_id=docs_by_segment_id,
            )

            relevant_sources = [
                source
                for source in retrieved_sources
                if source.get("rerank_score", source["score"]) <= relevance_threshold_ui
            ]

            if not relevant_sources:
                relevant_sources = retrieved_sources[: min(4, len(retrieved_sources))]

            if not relevant_sources:
                answer = weak_evidence_response()
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": []}
                )
                st.stop()

            best_score = min(
                source.get("rerank_score", source["score"]) for source in relevant_sources
            )
            confidence = classify_confidence(best_score, len(relevant_sources))

            context_block = build_context_block(
                relevant_sources,
                max_chars=MAX_CONTEXT_CHARS,
            )

            if not context_block:
                answer = weak_evidence_response()
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": relevant_sources}
                )
                render_source_cards(relevant_sources, preview_chars=preview_chars_ui)
                st.stop()

            answer = generate_answer(
                client=gemini_client,
                query=cleaned_query,
                context_block=context_block,
            )

            st.markdown(answer)
            st.caption(f"Confidence: {confidence}")
            render_source_cards(relevant_sources, preview_chars=preview_chars_ui)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer + f"\n\n*Confidence: {confidence}*",
                    "sources": relevant_sources,
                }
            )