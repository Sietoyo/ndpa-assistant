import os
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors as genai_errors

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
    "data subject",
    "data controller",
    "data processor",
    "controller",
    "processor",
    "consent",
    "breach",
    "privacy",
    "sensitive personal data",
    "child",
    "rights",
    "penalty",
    "commission",
    "transfer",
    "complaint",
    "retention",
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


def is_app_question(query: str) -> bool:
    q = normalize_whitespace(query).lower()
    return any(pattern in q for pattern in APP_QUESTION_PATTERNS)


def is_off_topic(query: str) -> bool:
    q = normalize_whitespace(query).lower()

    if any(term in q for term in NDPA_HINT_TERMS):
        return False

    return any(re.search(pattern, q) for pattern in OFF_TOPIC_PATTERNS)


def is_vague_question(query: str) -> bool:
    q = normalize_whitespace(query).lower()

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
    if best_score <= 0.65 and source_count >= 3:
        return "High"
    if best_score <= 0.95 and source_count >= 2:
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


# ============================================================
# Retrieval
# ============================================================
def retrieve_sources(db: FAISS, query: str, top_k: int) -> List[Dict[str, Any]]:
    results = db.similarity_search_with_score(query, k=top_k)

    sources: List[Dict[str, Any]] = []
    for idx, (doc, score) in enumerate(results, start=1):
        metadata = doc.metadata or {}
        page_content = normalize_whitespace(doc.page_content)

        if not page_content:
            continue

        sources.append(
            {
                "index": idx,
                "score": float(score),
                "content": page_content,
                "metadata": metadata,
                "citation": metadata_to_citation(metadata, idx),
                "label": metadata_to_label(metadata, idx),
            }
        )

    return sources


def filter_relevant_sources(
    sources: List[Dict[str, Any]],
    threshold: float,
) -> List[Dict[str, Any]]:
    if not sources:
        return []

    filtered = [source for source in sources if source["score"] <= threshold]

    if not filtered:
        filtered = sources[:2]

    return filtered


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
        message = str(exc)

        if "API key not valid" in message or "API_KEY_INVALID" in message:
            return (
                "Gemini authentication failed. Please check the configured API key.\n\n"
                "This is not legal advice."
            )

        if "429" in message or "RESOURCE_EXHAUSTED" in message:
            return (
                "The app has hit a Gemini usage limit or rate limit. Please try again shortly.\n\n"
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
            st.write(truncate_text(source["content"], preview_chars))


def render_example_prompts() -> None:
    st.markdown("### Example prompts")
    examples = [
        "What rights does a data subject have under the NDPA?",
        "When can personal data be processed without consent under the NDPA?",
        "What does the Act say about personal data breaches?",
        "Who is a data controller under the NDPA?",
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
            - What rights does a data subject have under the NDPA?
            - When can personal data be processed without consent?
            - What does the Act say about personal data breaches?
            - Who is a data controller under the NDPA?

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
            min_value=250,
            max_value=1200,
            value=DEFAULT_SOURCE_PREVIEW_CHARS,
            step=50,
        )

    st.markdown("---")
    st.caption("Retrieval stays local. Gemini is used only for answer generation.")


# ============================================================
# Load core resources
# ============================================================
try:
    db = load_vectorstore()
    gemini_client = load_gemini_client()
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
        with st.spinner("Retrieving relevant sections and drafting answer..."):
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
            )

            relevant_sources = filter_relevant_sources(
                sources=retrieved_sources,
                threshold=relevance_threshold_ui,
            )

            if not relevant_sources:
                answer = weak_evidence_response()
                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": []}
                )
                st.stop()

            best_score = min(source["score"] for source in relevant_sources)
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