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
























  
# Enterprise Agentic RAG System
### Intelligent Document Question Answering with LangGraph, Hybrid Retrieval & AWS

An enterprise-oriented AI assistant that answers technical questions using trusted organizational documents. Built with multi-agent orchestration, hybrid retrieval, reranking, conversational memory, safety guardrails, and automated cloud deployment.

## 1. Key Features

- **Document Ingestion:** Supports PDF, DOCX, PPTX, HTML and TXT with parent-child chunking.
- **Agentic Workflow:** Three LangGraph agents (Planner, Retriever and Responder) handle question understanding, retrieval and answer generation.
- **Hybrid Retrieval:** Combines semantic search and BM25 keyword search using Reciprocal Rank Fusion (RRF).
- **Advanced Retrieval:** Implements query decomposition, rewriting, parent-child retrieval and Jina reranking.
- **Grounded Responses:** Generates answers using retrieved document context with source citations and fallback responses when evidence is unavailable.
- **Conversation Memory:** Maintains persistent conversation state using LangGraph checkpoints and PostgreSQL.
- **Safety & Security:** NeMo Guardrails for jailbreak, prompt injection and off-topic requests; API key authentication and Redis-based rate limiting.
- **LLM Reliability:** Centralized LLM gateway with retry handling and optional OpenAI fallback.
- **Evaluation & Monitoring:** RAGAS evaluation, guardrails testing, Logfire, LangSmith and Prometheus metrics.

## 2. System Architecture

### Document Ingestion Pipeline

PDF / DOCX / PPTX / HTML / TXT  
→ Text Extraction  
→ Parent-Child Chunking  
→ Jina Embeddings + BM25  
→ Qdrant Vector Database

### Question Answering Pipeline

Streamlit UI → FastAPI  
→ API Authentication + Redis Rate Limiting  
→ NeMo Guardrails  
→ LangGraph Workflow

**Planner Agent** → Intent Detection, Question Decomposition & Rewriting  
**Retriever Agent** → Hybrid Search → RRF → Parent Retrieval → Jina Reranking  
**Responder Agent** → Grounded Answer Generation with Citations

**Supporting Components:** PostgreSQL (Memory) | LLM Gateway (Gemini / OpenAI) | Logfire + LangSmith (Tracing) | Prometheus (Metrics)

## 3. Retrieval Engineering & Configuration

| Component | Implementation |
|---|---|
| Trusted knowledge base | 6 documents |
| Noisy dataset | 57 unrelated documents |
| Parent chunk size | 1,600 characters |
| Child chunk size | 500 characters |
| Embedding model | Jina Embeddings v3 |
| Embedding dimensions | 1,024 |
| Vector database | Qdrant |
| Keyword retrieval | BM25 sparse vectors |
| Ranking fusion | Reciprocal Rank Fusion (RRF) |
| Reranking | Jina Reranker v3 |
| Reranking candidates | 15 per question |
| Final retrieved sections | 5 per question |
| Maximum context | 25,000 characters |

The retrieval pipeline filters out noisy documents, combines semantic and keyword rankings, retrieves parent sections and reranks the results before passing relevant context to the LLM.

## 4. Retrieval Experiments & Results

Compared Basic RAG, the selected retrieval pipeline and an approach enabling every tested retrieval technique using a 36-question dataset.

| Evaluation Metric | Basic RAG | Selected Pipeline | All Techniques |
|---|---:|---:|---:|
| Questions with all evidence found | 85% | **100%** | 97% |
| Answer factual correctness | 0.58 | **0.68** | 0.67 |
| Unanswerable questions refused | 2/3 | **3/3** | 3/3 |
| Real questions wrongly refused | 9% | **0%** | 3% |
| Median response time | 3.2s | **3.2s** | 7.9s |
| LLM calls per question | 2.0 | 3.2 | 6.8 |
| LLM tokens per question | 3,953 | **2,430** | 2,928 |

Additional techniques evaluated included Multi-Query Retrieval, HyDE and Self-Query Retrieval. They were excluded from the selected pipeline because their additional latency and LLM costs did not justify the measured improvements.

## 5. RAG Evaluation & Testing

**RAGAS Evaluation**

Uses a golden dataset of 36 questions to evaluate:

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall
- Answer Correctness
- Tool Correctness (custom metric)

**Reported Production Evaluation Results**

| Metric | Result |
|---|---:|
| Questions with all required evidence retrieved | 97% |
| Faithfulness | 1.00 |
| Unanswerable questions correctly refused | 3/3 |
| Correct agent/tool routing | 100% |

**Automated & Functional Testing**

- 42 automated Pytest tests covering chunking, retrieval, agents, guardrails, authentication, rate limiting and health checks.
- Separate guardrails evaluation using precision, recall and accuracy.
- Functional validation of conversational memory, citations, retrieval and refusal handling.
- Locust load-testing script for simulating concurrent API users.

## 6. Deployment & CI/CD

**Containerization:** Docker and Docker Compose for local deployment.

**AWS Infrastructure:**
- ECS Fargate – Runs separate FastAPI and Streamlit services.
- ECR – Stores Docker images.
- Application Load Balancer – Routes UI and API traffic.
- VPC, public/private subnets and security groups – Network isolation.
- AWS Secrets Manager – Secure credential management.
- CloudWatch – Container logs.

**GitHub Actions CI/CD Pipeline**

1. Code push or pull request triggers CI.
2. Ruff performs linting and formatting checks.
3. Pytest executes 42 automated tests.
4. Successful CI triggers the CD workflow on configured deployment branches.
5. Docker image is built, tagged with the Git commit SHA and pushed to ECR.
6. ECS task definitions are updated.
7. API and UI services are deployed separately.
8. ECS service stability is checked after deployment.

**Deployment Verification:**
- `/health` – Application liveness check.
- `/ready` – Dependency readiness checks for PostgreSQL, Redis, Qdrant, Gemini and Jina.
- Container status and CloudWatch logs – Deployment diagnostics.

## 7. Technology Stack

| Category | Technologies |
|---|---|
| Language & Backend | Python, FastAPI |
| Frontend | Streamlit |
| Agent Orchestration | LangGraph, LangChain |
| LLMs | Google Gemini, OpenAI GPT-5-mini (fallback) |
| Embeddings & Reranking | Jina AI |
| Vector Database | Qdrant |
| Retrieval | BM25, Hybrid Search, RRF |
| Guardrails | NeMo Guardrails |
| Database & Caching | Neon PostgreSQL, Upstash Redis |
| Evaluation | RAGAS, ranx |
| Observability | Logfire, LangSmith, Prometheus |
| Containerization | Docker, Docker Compose |
| Cloud | AWS ECS Fargate, ECR, S3, ALB |
| CI/CD & Testing | GitHub Actions, Pytest, Ruff, Locust |

---

