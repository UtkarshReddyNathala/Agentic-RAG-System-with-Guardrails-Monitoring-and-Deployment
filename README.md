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

An enterprise-focused Agentic RAG system that answers questions from trusted documents using multi-agent orchestration, hybrid retrieval, reranking, and safety guardrails.

Built using **FastAPI, LangGraph, Qdrant, Jina AI, Gemini, and NeMo Guardrails**, the system is designed to retrieve relevant information, handle complex queries, reduce unsupported answers, and provide reliable responses.

## Problem Statement

Traditional RAG systems can struggle with:
- Finding relevant information across large document collections.
- Answering complex questions that require information from multiple sections.
- Distinguishing trusted documents from irrelevant or noisy content.
- Handling questions whose answers are not present in the knowledge base.
- Preventing prompt injection and unsafe inputs.

This project addresses these challenges through hybrid retrieval, query processing, agent-based orchestration, reranking, and safety guardrails.

## Key Features

- **Multi-Agent Architecture:** Planner, Retriever, and Responder agents orchestrated using LangGraph.
- **Hybrid Search:** Combines dense semantic search with sparse BM25 retrieval.
- **Reciprocal Rank Fusion:** Combines results from different retrieval methods.
- **Parent-Child Chunking:** Searches smaller chunks while preserving their larger document context.
- **Query Processing:** Uses query rewriting and question decomposition to improve retrieval.
- **Reranking:** Uses Jina Reranker to prioritize relevant document sections.
- **Trusted Document Filtering:** Restricts retrieval to trusted source documents.
- **Safety Guardrails:** Uses NeMo Guardrails to handle prompt injection, jailbreak attempts, and unsafe responses.
- **Conversation Checkpointing:** Maintains conversation state using PostgreSQL.
- **Evaluation:** Uses RAGAS and custom metrics to measure retrieval and answer quality.
- **Observability:** Tracks requests, agent execution, LLM calls, and application metrics.
- **Cloud Deployment:** Containerized deployment on AWS ECS Fargate with CI/CD.

## System Architecture

<!-- Add your system architecture diagram here -->

![System Architecture](docs/architecture.png)

## Working of the Project

### 1. Document Ingestion Pipeline

The ingestion pipeline prepares documents for retrieval.

1. **Document Loading:** Accepts PDF, HTML, TXT, DOCX, and PPTX files.
2. **Text Extraction:** Extracts document text and relevant metadata.
3. **Parent-Child Chunking:** Splits documents into parent sections and smaller child chunks.
4. **Embedding Generation:** Generates dense embeddings using Jina Embeddings v3 (1,024 dimensions).
5. **Sparse Indexing:** Builds BM25 indexes for keyword-based retrieval.
6. **Storage:** Stores vector representations and document information in Qdrant.

#### Dataset Overview

The retrieval experiments used a collection containing trusted documents and noisy documents.

| Dataset | Documents | Characters |
|---|---:|---:|
| Trusted documents (Kubernetes, Databricks) | 6 | 110,170 |
| Noisy documents | 57 | 4,817,621 |
| **Total** | **63** | **4,927,791** |

#### Chunking Results

| Chunking Stage | Chunks | Average Size | Largest Chunk |
|---|---:|---:|---:|
| Production paragraph splitter | 507 | 9,717 chars | 500,625 chars |
| Parent chunks | 3,614 | 1,508 chars | 1,600 chars |
| Child chunks | 14,267 | 389 chars | 500 chars |

Parent-child configuration:
- Parent chunk size: 1,600 characters
- Parent overlap: 200 characters
- Child chunk size: 500 characters
- Child overlap: 50 characters

### 2. Query Processing Pipeline

When a user submits a question, it passes through the following stages:

1. **Input Guardrails:** Checks the query for unsafe content and prompt injection attempts.
2. **Planner Agent:** Understands the question and determines the required processing steps.
3. **Retriever Agent:** Applies the selected retrieval strategy to find relevant document sections.
4. **Responder Agent:** Generates an answer grounded in the retrieved context.
5. **Output Guardrails:** Checks the generated response before returning it.
6. **Response:** Returns the answer with supporting citations while maintaining conversation state.

### 3. Multi-Agent Architecture

The system uses three specialized agents coordinated through LangGraph.

| Agent | Responsibility |
|---|---|
| Planner | Understands the query and decides how it should be processed. |
| Retriever | Executes retrieval operations and gathers relevant document context. |
| Responder | Generates the final answer using retrieved information. |

The agents work together through a controlled workflow instead of handling every query through a single LLM call.

## Retrieval Experiments and Final Selection

Retrieval strategies were evaluated using `notebooks/01_retrieval_experiments.ipynb`.

The objective was to find a retrieval configuration that provides strong evidence retrieval and answer accuracy without unnecessarily increasing response time or LLM usage.

### 1. Evaluation Dataset

A 36-question golden dataset was created to evaluate different types of questions.

| Question Type | Count |
|---|---:|
| Original questions | 15 |
| Two-part questions | 6 |
| Keyword-based questions | 5 |
| Near-miss questions | 4 |
| Paraphrased questions | 3 |
| Unanswerable questions | 3 |
| **Total** | **36** |

The dataset contained 40 evidence phrases, all present in the trusted documents.

### 2. Retrieval Techniques Tested

The system started with basic vector search. Additional techniques were enabled one at a time to measure their individual contributions.

- Basic Vector Search
- Parent-Child Chunking
- Hybrid Search (Dense Search + BM25)
- Trusted Document Filtering
- Question Decomposition
- Query Rewriting
- Self-Query Retrieval
- Multi-Query Retrieval
- HyDE (Hypothetical Document Embeddings)
- Jina Reranking
- Reciprocal Rank Fusion (RRF)

### 3. Retrieval Quality Comparison

The following table shows how retrieval quality improved as techniques were added.

| Configuration | Hit Rate | Recall | MRR | nDCG | Complete Evidence |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.97 | 0.91 | 0.85 | 0.84 | 0.85 |
| + Parent-Child | 1.00 | 0.95 | 0.88 | 0.87 | 0.91 |
| + Hybrid Search | 1.00 | 0.97 | 0.87 | 0.88 | 0.94 |
| + Trusted Documents | 1.00 | 0.97 | 0.87 | 0.88 | 0.94 |
| **+ Decomposition (Final)** | **1.00** | **1.00** | **0.88** | **0.91** | **1.00** |
| + Self-Query | 0.97 | 0.97 | 0.88 | 0.90 | 0.97 |
| + Multi-Query and HyDE | 0.97 | 0.97 | 0.88 | 0.90 | 0.97 |

The final configuration achieved complete evidence retrieval for all 36 questions.

### 4. Retrieval Cost Comparison

Retrieval-only measurements, without generating the final answer:

| Configuration | Median Time | p95 Time | LLM Calls | LLM Tokens |
|---|---:|---:|---:|---:|
| Baseline | 2.29s | 3.91s | 1.00 | 63 |
| + Parent-Child | 1.48s | 7.01s | 1.00 | 63 |
| + Hybrid Search | 1.49s | 4.58s | 1.00 | 63 |
| + Trusted Documents | 1.49s | 2.39s | 1.00 | 63 |
| **+ Decomposition (Final)** | **2.35s** | **4.15s** | **2.19** | **148** |
| + Self-Query | 3.29s | 5.69s | 3.39 | 394 |
| + Multi-Query and HyDE | 6.46s | 11.97s | 5.78 | 695 |

### 5. Final Retrieval Strategy

<badge color="success">Selected configuration</badge>

The final retrieval pipeline uses:

**Parent-Child Chunking → Hybrid Search (Dense Vector Search + BM25) → RRF → Trusted Document Filtering → Question Decomposition and Query Rewriting → Jina Reranking → Grounded Answer Generation with Citations**

The selection was based on a predefined rule: choose the fastest configuration within 0.03 of the best result for both complete evidence retrieval and MRR.

Configurations 5, 6, and 7 met this condition. Configuration 5, using question decomposition, was the fastest.

**Why this configuration was selected:**

- Achieved 100% complete evidence retrieval.
- Achieved the best retrieval recall of 1.00.
- Maintained strong ranking quality with an MRR of 0.88.
- Required fewer LLM calls than enabling every retrieval technique.
- Avoided the additional latency and token usage introduced by self-query, multi-query, and HyDE.

Self-query, multi-query, and HyDE were tested but excluded from the final configuration because they increased processing cost without improving retrieval results.

## Answer Quality and End-to-End Results

The final retrieval configuration was also evaluated on complete question-to-answer performance using RAGAS.

### 1. Basic RAG vs Final Pipeline vs All Techniques

| Metric | Basic RAG | Final Pipeline | All Techniques |
|---|---:|---:|---:|
| Questions with all evidence found | 85% | **100%** | 97% |
| Factual correctness | 0.58 | **0.68** | 0.67 |
| Unanswerable questions correctly refused | 2/3 | **3/3** | 3/3 |
| Answerable questions wrongly refused | 9% | **0%** | 3% |
| Median response time | 3.20s | **3.20s** | 7.91s |
| p95 response time | 5.05s | **5.33s** | 12.81s |
| LLM calls per question | 2.00 | **3.19** | 6.78 |
| LLM tokens per question | 3,953 | **2,430** | 2,928 |
| Text sent to LLM | 14,531 chars | **8,398 chars** | 8,070 chars |

### 2. Final Pipeline Improvements

Compared with Basic RAG, the final pipeline:

- Increased complete evidence retrieval from 85% to 100%.
- Improved factual correctness from 0.58 to 0.68, approximately a 17% relative improvement.
- Improved correct refusal of unanswerable questions from 2/3 to 3/3.
- Reduced incorrect refusals of answerable questions from 9% to 0%.
- Used approximately 39% fewer LLM tokens.
- Reduced the text sent to the LLM by approximately 42%.
- Maintained the same median response time of 3.20 seconds.

Compared with enabling every retrieval technique:

- Reduced median response time from 7.91s to 3.20s, approximately 60% faster.
- Reduced LLM calls from 6.78 to 3.19 per question, approximately 53% fewer.
- Improved complete evidence retrieval from 97% to 100%.

**The final pipeline was selected because it balances retrieval quality, response time, and LLM usage instead of enabling every available technique.**

### 3. Answer Quality by Question Type

Factual correctness scores for each question category:

| Question Type | Basic RAG | All Techniques | Final Pipeline |
|---|---:|---:|---:|
| Two-part | 0.50 | 0.81 | **0.88** |
| Near-miss | 0.41 | 0.67 | **0.84** |
| Original | 0.60 | 0.63 | 0.63 |
| Paraphrase | 0.71 | 0.87 | 0.71 |
| Keyword | 0.68 | 0.50 | 0.43 |

The final pipeline improved factual correctness notably for two-part and near-miss questions.

One limitation observed was the lower factual correctness score for keyword questions. Although the required evidence was retrieved, the shorter cited answers were sometimes scored lower against longer reference answers.

## Production Evaluation

The production implementation was separately evaluated using `notebooks/04_evals.ipynb`.

| Metric | Baseline | All Techniques | Final Pipeline |
|---|---:|---:|---:|
| Complete evidence retrieval | 85% | 97% | **100%** |
| Hit Rate | 0.97 | 0.97 | **1.00** |
| MRR | 0.85 | 0.88 | **0.88** |
| Factual Correctness | 0.58 | 0.67 | **0.68** |
| Faithfulness | 0.99 | 0.99 | **1.00** |
| Correct refusal | 2/3 | 3/3 | **3/3** |
| Incorrect refusal of answerable questions | 9% | 3% | **0%** |

The production evaluation also recorded:
- **97% required evidence retrieval** in the production-code evaluation.
- **1.00 faithfulness**, with generated claims supported by sources.
- **3 out of 3 unanswerable questions correctly refused.**
- **100% correct agent/tool routing.**

The 97% production-code evidence retrieval result is separate from the 100% complete evidence result in the retrieval experiment. They come from different evaluation runs and should not be treated as the same measurement.

## Evaluation Metrics

The system uses RAGAS and custom metrics:

| Metric | Purpose |
|---|---|
| Faithfulness | Checks whether generated claims are supported by retrieved context. |
| Answer Relevancy | Measures how relevant the answer is to the question. |
| Context Precision | Measures the relevance of retrieved context. |
| Context Recall | Measures whether the required information was retrieved. |
| Answer Correctness | Evaluates factual correctness against reference answers. |
| Tool Correctness | Uses Jaccard similarity to compare expected and actual tool outputs. |

## Automated Testing

- 42 Pytest test cases covering core application functionality.
- Tests cover chunking, retrieval, agents, guardrails, authentication, rate limiting, and health checks.
- Locust scripts are available for load testing.

## Security and Reliability

- **NeMo Guardrails:** Handles unsafe queries, prompt injection, jailbreak attempts, and inappropriate responses.
- **API Authentication:** Bearer token-based API authentication.
- **Rate Limiting:** Redis-based rate limiting with a limit of 20 requests per IP per 60 seconds.
- **Conversation Persistence:** PostgreSQL-based checkpointing with an in-memory fallback.
- **LLM Fallback:** Supports Gemini with optional OpenAI GPT-5-mini fallback.
- **Retries:** Handles temporary failures during LLM requests.
- **Health Checks:** Provides separate liveness and readiness endpoints.

Health endpoints:
- `/health` – Application liveness check.
- `/ready` – Checks dependencies including PostgreSQL, Redis, Qdrant, Gemini, and Jina.

## Observability

The application uses:

- **LangSmith:** Tracks LLM calls, agent execution, and traces.
- **Logfire:** Application logging and tracing.
- **Prometheus:** Collects application performance metrics.

Key metrics:
- `rag_requests_total`
- `rag_request_duration_seconds`
- `guardrails_blocks_total`

## Deployment

The application is containerized using Docker and Docker Compose and deployed on AWS.

### AWS Architecture

- **Amazon ECS Fargate:** Runs the API and frontend as separate services.
- **Amazon ECR:** Stores Docker images.
- **Application Load Balancer:** Routes incoming application traffic.
- **VPC:** Uses public and private subnets with security groups.
- **AWS Secrets Manager:** Stores application secrets.
- **Amazon CloudWatch:** Collects application logs.

### CI/CD Pipeline

GitHub Actions automates deployment:

1. Runs Ruff checks and Pytest.
2. Builds Docker images tagged with the Git commit SHA.
3. Pushes images to Amazon ECR.
4. Updates ECS task definitions.
5. Deploys the API and frontend services separately.
6. Waits for ECS services to reach a stable state.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Backend | FastAPI |
| Frontend | Streamlit |
| Agent Orchestration | LangGraph, LangChain |
| LLMs | Google Gemini, OpenAI GPT-5-mini (fallback) |
| Embeddings | Jina Embeddings v3 |
| Reranking | Jina Reranker |
| Vector Database | Qdrant |
| Retrieval | BM25, Hybrid Search, RRF |
| Guardrails | NVIDIA NeMo Guardrails |
| Database | Neon PostgreSQL |
| Caching and Rate Limiting | Upstash Redis |
| Evaluation | RAGAS, Custom Metrics |
| Observability | LangSmith, Logfire, Prometheus |
| Testing | Pytest, Locust |
| Containerization | Docker, Docker Compose |
| Cloud | AWS ECS Fargate, ECR, ALB, Secrets Manager, CloudWatch |
| CI/CD | GitHub Actions |
| Code Quality | Ruff |

## Getting Started

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd <repository-folder>
```

### 2. Configure Environment Variables

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=
JINA_API_KEY=

QDRANT_URL=
QDRANT_API_KEY=

NEON_DB_URL=

UPSTASH_REDIS_REST_URL=
UPSTASH_REDIS_REST_TOKEN=

RAG_API_KEY=

# Optional
OPENAI_API_KEY=
LOGFIRE_TOKEN=
LANGSMITH_API_KEY=
```

Add the credentials required by the services configured in your environment.

### 3. Install Dependencies

Install the project dependencies using the package manager configured in `pyproject.toml`.

### 4. Ingest Documents

Place your documents inside the `DATA` directory and run:

```bash
python -m app.ingestion.processor DATA --wipe
```

### 5. Start the Backend

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Backend:

```text
http://localhost:8080
```

### 6. Start the Frontend

Open a separate terminal and run:

```bash
streamlit run ui/app.py
```

Frontend:

```text
http://localhost:8501
```

### 7. Run Evaluation

With the backend running:

```bash
python -m evals.run_evals
```

### 8. Run Using Docker

```bash
docker compose up --build
```

---


