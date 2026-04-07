# NDPA 2023 Q&A Assistant

## Live demo
## Screenshot

![NDPA 2023 Q&A Assistant screenshot](assets/ndpa-assistant-demo.png)

[Open the hosted app](https://ndpa-assistant-4sdfc9nuvmfszc5qbuofeb.streamlit.app/)

A retrieval-augmented AI assistant that answers plain-English questions about the **Nigeria Data Protection Act, 2023** using the text of the Act itself.

## What it does

- ingests the NDPA 2023 PDF
- extracts and chunks the legal text
- embeds chunks locally
- stores them in a FAISS vector index
- retrieves relevant sections for each user question
- uses Gemini API for response generation
- answers in plain English
- shows source-grounded excerpts
- refuses off-topic questions
- includes a clear disclaimer that it is not legal advice

## Stack

- Python
- Streamlit
- PyMuPDF
- pdfplumber
- LangChain Community
- FAISS
- sentence-transformers
- Gemini API
- python-dotenv

## How it works

1. The NDPA PDF is parsed and segmented with a structure-aware ingestion pipeline.
2. The extracted text is chunked and embedded locally.
3. Chunks are stored in a FAISS vectorstore.
4. When a user asks a question, the app retrieves the most relevant chunks.
5. Gemini generates an answer grounded in the retrieved text.
6. The app shows source cards and adds a legal disclaimer.

## Project goals

This project was built to create a practical, source-grounded legal-text assistant that is:
- faster to demo than local LLM inference
- more trustworthy through retrieval grounding
- more usable through a simpler interface
- publishable on GitHub and LinkedIn

## Important limitations

- This assistant is limited to the Nigeria Data Protection Act, 2023.
- It does not provide case-specific legal advice.
- It may refuse vague or off-topic questions.
- The hosted demo may sleep after inactivity and wake on first visit.

## Run locally

1. Clone the repo
2. Create and activate a Python virtual environment
3. Install dependencies
4. Add a valid Gemini API key to `.env`
5. Run:

```powershell
streamlit run app.py
