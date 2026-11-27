# Enterprise Agentic RAG (Scalable Pipeline)

A question-answering assistant for technical documentation, built with **LangGraph**, **Google Gemini**,
**Qdrant** and **Jina AI**. It answers Kubernetes and Databricks questions from trusted documents, cites its
sources, remembers the conversation, and says "I don't know" when the documents don't hold the answer.

---

## Problem

Technical knowledge is spread across long manuals, HTML pages, slide decks and PDFs. Finding one command or setting
is slow, and a general chatbot will guess. The knowledge base also holds unrelated "noisy" documents
(57 noisy files next to 6 trusted ones) that must never end up in an answer.

## Solution

An agentic RAG pipeline that:

- blocks jailbreak, prompt-injection and off-topic messages before they reach the pipeline;
- splits questions that ask two things and searches for each part separately;
- searches only trusted documents, by meaning **and** by exact keywords;
- answers only from what it found, with a source number after each sentence, and refuses when the answer isn't there;
- keeps memory per user, so follow-up questions work.

---

## Architecture

The project has two parts. **Ingestion** runs once, offline, and fills the vector database. The **question flow**
runs on every request and reads from that database. The three diagrams below show the system as a whole, then
ingestion, then retrieval.

### 1. RAG overall system architecture

```mermaid
%%{init: {"flowchart": {"curve": "linear", "htmlLabels": true}}}%%
flowchart TD
    subgraph SYS["RAG Overall System Architecture"]
        direction TB
        User(("User"))
        UI["Streamlit UI"]
        API["FastAPI /query<br/>API key + rate limit"]
        Redis[("Upstash Redis<br/>rate limits")]
        Obs["Logfire +<br/>LangSmith +<br/>Prometheus"]
        Guard{"NeMo<br/>Guardrails"}
        Planner{"Planner<br/>split question +<br/>write search query"}
        Retriever["Retriever<br/>hybrid search + rerank"]
        Responder["Responder<br/>answer with citations"]
        Jina["Jina AI<br/>embeddings + reranker"]
        Qdrant[("Qdrant Cloud<br/>dense + BM25 vectors")]
        Neon[("Neon Postgres<br/>conversation memory")]
        Gateway["LLM Gateway<br/>Gemini, OpenAI backup"]

        User --> UI --> API
        API --> Redis
        API --> Obs
        API --> Guard
        Guard -->|Blocked| UI
        Guard -->|Pass| Planner
        Planner -->|Technical| Retriever
        Retriever --> Jina
        Retriever --> Qdrant
        Retriever --> Responder
        Planner -->|"Greeting or memory question"| Responder
        Responder --> UI
        Responder --> Neon
        Planner -.-> Gateway
        Responder -.-> Gateway
    end

    classDef node fill:#E9E9FF,stroke:#7B7BDB,stroke-width:2px,color:#1F1F2E
    class User,UI,API,Redis,Obs,Guard,Planner,Retriever,Responder,Jina,Qdrant,Neon,Gateway node
    style SYS fill:#ffffff,stroke:#7B7BDB,stroke-width:2px,color:#1F1F2E
```

### 2. Ingestion pipeline

```mermaid
%%{init: {"flowchart": {"curve": "linear", "htmlLabels": true}}}%%
flowchart LR
    subgraph ING["Ingestion Pipeline"]
        direction LR
        Docs["Documents<br/>(PDF, HTML, DOCX, PPTX, TXT)"]
        Loaders["Loaders"]
        Split["Parent-Child Splitter<br/>(Parent: 1600 chars,<br/>Child: 500 chars)"]
        Proc["Processed Data<br/>(JSON)"]
        Emb["Jina Meaning<br/>Embeddings"]
        BM25["BM25 Keyword<br/>Vector"]
        Qdrant[("Qdrant Cloud<br/>(enterprise_rag)<br/>(child + parent metadata)")]

        Docs --> Loaders --> Split --> Proc
        Proc --> Emb
        Proc --> BM25
        Emb --> Qdrant
        BM25 --> Qdrant
    end

    classDef node fill:#E9E9FF,stroke:#7B7BDB,stroke-width:2px,color:#1F1F2E
    class Docs,Loaders,Split,Proc,Emb,BM25,Qdrant node
    style ING fill:#ffffff,stroke:#7B7BDB,stroke-width:2px,color:#1F1F2E
```

### 3. Retrieval pipeline

```mermaid
%%{init: {"flowchart": {"curve": "linear", "htmlLabels": true}}}%%
flowchart TD
    subgraph RET["Retrieval Pipeline"]
        direction TB
        Query["Search Query"]
        Planner["Planner<br/>(Generate search query<br/>per question part)"]

        subgraph PART["&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;Repeated for each question part"]
            Hybrid["Hybrid Search in Qdrant<br/>(with trusted source_type = true)"]
            Meaning["Meaning Search<br/>(Jina embeddings)"]
            Keyword["Keyword Search<br/>(BM25)"]
            RRF["Reciprocal Rank Fusion"]
            Swap["Swap Child Chunks for Parent Sections<br/>(Retain 15 Candidate Sections)"]
            Rerank["Jina Reranker<br/>(Select Top 5)"]
        end

        Join["Join Parts with Citations<br/>(25,000 Character Limit)"]
        Responder["Responder<br/>(Answer only from retrieved sources)"]

        Query --> Planner --> Hybrid
        Hybrid --> Meaning
        Hybrid --> Keyword
        Meaning --> RRF
        Keyword --> RRF
        RRF --> Swap --> Rerank --> Join --> Responder
    end

    classDef node fill:#E9E9FF,stroke:#7B7BDB,stroke-width:2px,color:#1F1F2E
    class Query,Planner,Hybrid,Meaning,Keyword,RRF,Swap,Rerank,Join,Responder node
    style RET fill:#ffffff,stroke:#7B7BDB,stroke-width:2px,color:#1F1F2E
    style PART fill:none,stroke:#7B7BDB,stroke-width:1.5px,stroke-dasharray:6 4,color:#1F1F2E
```

---

## Key Design Decisions

| Decision | Why |
|---|---|
| **Parent-child chunks** (search 500-character pieces, send their 1,600-character parent to the LLM) | Small pieces match questions closely; the parent gives the LLM full context |
| **Hybrid search** (meaning + BM25 keywords, merged with reciprocal rank fusion) | Meaning search misses exact terms like `batch/v1` or `./hack/vpa-up.sh`; keyword search catches them |
| **Trusted-documents filter** on every search | The 57 noisy documents can never reach an answer |
| **Question splitting** (decomposition) | Two-part questions get one search per part, so neither part is lost |
| **Jina reranker** | Picks the 5 best sections per part from 15 candidates |
| **Grounded prompt with refusal** | The LLM answers only from numbered sources and says "I don't know based on the documents." otherwise |
| **LLM gateway** (`app/gateway/`) | One place for every LLM call: retries short failures, then switches to the OpenAI backup |
| **Guardrails before the agent** | Attacks are stopped before any search or LLM spend |
| **Embedding fallback** | If the Jina API is down, a local `mxbai-embed-large-v1` model takes over |
| **Rate limiting with Upstash Redis** | Each user (IP address) gets 20 requests a minute; the counts live in Redis, so every running copy of the API shares them (kept in memory if Redis is down) |
| **Production safety** | Optional bearer-token auth, `/health` and `/ready` checks |

---

## Results: Basic RAG vs Advanced RAG

`notebooks/01_retrieval_experiments.ipynb` started from basic vector search and turned on one technique at a time,
measuring each on a 36-question golden dataset (standard, two-part, keyword, near-miss, paraphrase and
unanswerable questions). Self-query, multi-query and HyDE were also tested and left out: they added LLM calls and
time without better results.

| | Basic RAG | **Final pipeline** | Every technique on |
|---|---|---|---|
| Questions with all needed evidence found | 85% | **100%** | 97% |
| Answer accuracy (RAGAS factual correctness) | 0.58 | **0.68** | 0.67 |
| Unanswerable questions refused | 2 of 3 | **3 of 3** | 3 of 3 |
| Real questions wrongly refused | 9% | **0%** | 3% |
| Median time per question | 3.2 s | **3.2 s** | 7.9 s |
| LLM calls per question | 2.0 | **3.2** | 6.8 |
| LLM tokens per question | 3,953 | **2,430** | 2,928 |

**In short, the final pipeline:**

- finds all the needed evidence for **every** question (up from 85%) and gives **17% more accurate** answers;
- uses **39% fewer LLM tokens** than basic RAG, because it sends 42% less text to the LLM;
- runs at the **same speed** as basic RAG, and is **60% faster with 53% fewer LLM calls** than turning every
  technique on.

The production code was then tested on the same questions (`notebooks/04_evals.ipynb`): 97% of questions with all
evidence found, faithfulness 1.00 (every claim backed by a source), 3 of 3 unanswerable questions refused, and
100% of messages sent down the right path.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph |
| LLM | Google Gemini `gemini-3.5-flash-lite`, OpenAI `gpt-5-mini` as backup |
| Guardrails | NeMo Guardrails |
| Vector database | Qdrant Cloud (dense + BM25 sparse vectors) |
| Embeddings and reranking | Jina AI `jina-embeddings-v3`, `jina-reranker-v3` |
| Memory and rate limits | Neon serverless Postgres, Upstash Redis |
| Observability | Pydantic Logfire, LangSmith, Prometheus |
| Evaluation | RAGAS (Gemini judge), ranx retrieval metrics |
| API and UI | FastAPI, Streamlit |
| Deployment | Docker, AWS ECS Fargate, GitHub Actions |

---

## Getting Started

1. Install: `pip install -r requirements.txt`
2. Open `.env` and replace every *fill your ... here* text with your own key (Gemini, Jina, Qdrant, Neon, Upstash
   are required; OpenAI, Logfire and LangSmith are optional and can stay empty).
3. Index the documents: `python -m app.ingestion.processor DATA --wipe`
4. Start the API and UI: `uvicorn app.main:app --port 8000` and `streamlit run ui/app.py`

---

## Deployment

The API and UI run as two containers on **AWS ECS Fargate**, built from one `Dockerfile`.
GitHub Actions runs lint and tests on every push (CI), then builds the image, pushes it to ECR and deploys (CD).
All keys are stored in AWS Secrets Manager (`scripts/02_create_aws_secrets.py` creates them from `.env`).

---

## Testing

- **Unit tests:** 42 tests (`pytest tests/`) cover chunking, hybrid search, the agent nodes, the LLM backup,
  guardrails, auth, rate limiting and health checks, with no live services needed.
- **Evaluation:** `python -m evals.run_evals` (or `streamlit run evals/app.py`) scores the running API on the golden
  dataset.
- **Notebooks:** `02_guardrails` tests the safety rules, `03_llm_gateway` the retries and backup, `04_evals` the
  production pipeline, and `01_retrieval_experiments` the comparison behind the final design.
