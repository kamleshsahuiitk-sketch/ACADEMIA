# ACADEMIA — IIT Kharagpur Academic Intelligence Platform

A centralized academic ecosystem for IIT Kharagpur students starting as a **PYQ RAG Assistant (v0.1)** and scaling toward an AI-powered study hub combining course libraries, PYQ analytics, community discussions, and personalized progress tracking.

## Current Status (v0.1 Prototype)

- **PYQ RAG Pipeline:** Loads local `.pdf` papers via `PyPDFLoader`, splits with `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=200`), embeds with `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`), and persists to ChromaDB (`chroma_pyqs`).
- **Agent & API:** FastAPI (`POST /chat`, `GET /`) backed by a LangGraph `StateGraph` and `ChatGroq` (`openai/gpt-oss-120b`, `temperature=0`) with source/page citations.
- **UI:** Serves `practice.html` locally; a separate React + Vite frontend (`ReactFacts`) is being developed for future integration.

## Planned Roadmap

- **Phase 1 — Stabilize & Wire Frontend:** Fix LangGraph tool/graph wiring, move `pyq_dir` to config/env, add CORS, and connect React + Vite to FastAPI.
- **Phase 2 — Auth & Persistence:** Student registration/auth, department/course/semester profiles, PostgreSQL storage, and PDF upload/download pipelines.
- **Phase 3 — Study Intelligence:** Automatic PDF summaries, AI-generated quizzes & revision notes, and PYQ repeated-question / topic-frequency analytics.
- **Phase 4 — Community & Ecosystem:** Curated imports from Drive/KGPalance/Meta KGP workflows, Reddit-like discussions & prof/course reviews, student chat, online tests, and mastery dashboards.

## Project Structure

```text
ACADEMIA/
├── main.py          # FastAPI app, Chroma ingestion, LangGraph prototype, routes
├── practice.html    # Current frontend served at GET /
├── .env             # Local secrets (GROQ_API_KEY) — do not commit
└── chroma_pyqs/     # Local vector index — do not commit
