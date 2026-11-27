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



# Enterprise Agentic RAG System

An enterprise-focused Agentic RAG system that answers questions from trusted documents using multi-agent orchestration, hybrid retrieval, reranking, and safety guardrails.

Built using **FastAPI, LangGraph, Qdrant, Jina AI, Gemini, and NeMo Guardrails**, the system handles complex queries, retrieves relevant information, and generates grounded responses with citations.

## Problem Statement

Traditional RAG systems can struggle with:
- Retrieving relevant information from large document collections.
- Answering complex questions requiring information from multiple sections.
- Distinguishing trusted documents from irrelevant or noisy content.
- Handling questions whose answers are not present in the knowledge base.
- Preventing prompt injection and unsafe inputs.

This project addresses these challenges through hybrid retrieval, query processing, agent-based orchestration, reranking, and safety guardrails.

## Key Features

- **Multi-Agent Architecture:** Planner, Retriever, and Responder agents orchestrated using LangGraph.
- **Hybrid Search:** Combines dense semantic search with sparse BM25 retrieval.
- **Reciprocal Rank Fusion:** Combines results from different retrieval methods.
- **Parent-Child Chunking:** Searches smaller chunks while preserving their larger document context.
- **Query Processing:** Uses query rewriting and question decomposition.
- **Reranking:** Uses Jina Reranker to prioritize relevant document sections.
- **Trusted Document Filtering:** Restricts retrieval to trusted source documents.
- **Safety Guardrails:** Uses NeMo Guardrails to handle prompt injection, jailbreak attempts, and unsafe responses.
- **Conversation Checkpointing:** Maintains conversation state using PostgreSQL.
- **Evaluation and Observability:** Uses RAGAS, custom metrics, LangSmith, Logfire, and Prometheus.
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

### Dataset Overview

The retrieval experiments used 6 trusted documents and 57 noisy or unrelated documents.

| Dataset | Documents | Characters |
|---|---:|---:|
| Trusted documents (Kubernetes, Databricks) | 6 | 110,170 |
| Noisy documents | 57 | 4,817,621 |
| **Total** | **63** | **4,927,791** |

### Chunking Results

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

When a user submits a question:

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

## Retrieval Experiments and Final Selection

Retrieval strategies were evaluated using `notebooks/01_retrieval_experiments.ipynb`.

The objective was to identify a configuration that provides strong evidence retrieval and answer accuracy without unnecessarily increasing response time or LLM usage.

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

| Configuration | Hit Rate | Recall | MRR | nDCG | Complete Evidence |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.97 | 0.91 | 0.85 | 0.84 | 0.85 |
| + Parent-Child | 1.00 | 0.95 | 0.88 | 0.87 | 0.91 |
| + Hybrid Search | 1.00 | 0.97 | 0.87 | 0.88 | 0.94 |
| + Trusted Documents | 1.00 | 0.97 | 0.87 | 0.88 | 0.94 |
| **+ Decomposition (Final)** | **1.00** | **1.00** | **0.88** | **0.91** | **1.00** |
| + Self-Query | 0.97 | 0.97 | 0.88 | 0.90 | 0.97 |
| + Multi-Query and HyDE | 0.97 | 0.97 | 0.88 | 0.90 | 0.97 |

### 4. Retrieval Cost Comparison

These measurements cover retrieval only, without generating the final answer.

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

The final retrieval pipeline is:

**Parent-Child Chunking → Hybrid Search (Dense Vector Search + BM25) → RRF → Trusted Document Filtering → Question Decomposition and Query Rewriting → Jina Reranking → Grounded Answer Generation with Citations**

The selection followed a predefined rule: choose the fastest configuration within 0.03 of the best result for both complete evidence retrieval and MRR.

Configurations 5, 6, and 7 met this condition. Configuration 5, using question decomposition, was the fastest.

**Why this configuration was selected:**
- Achieved 100% complete evidence retrieval and 1.00 recall.
- Maintained strong ranking quality with an MRR of 0.88.
- Required fewer LLM calls than enabling every retrieval technique.
- Avoided the additional latency and token usage introduced by self-query, multi-query, and HyDE.

Self-query, multi-query, and HyDE were tested but excluded because they increased processing cost without improving retrieval results.

## End-to-End Answer Evaluation

The complete question-to-answer pipeline was evaluated using RAGAS.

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

### 2. Key Improvements

Compared with Basic RAG, the final pipeline:

- Increased complete evidence retrieval from 85% to 100%.
- Improved factual correctness from 0.58 to 0.68, approximately a 17% relative improvement.
- Reduced incorrect refusals of answerable questions from 9% to 0%.
- Used approximately 39% fewer LLM tokens.
- Reduced the text sent to the LLM by approximately 42%.
- Maintained the same median response time of 3.20 seconds.

Compared with enabling every retrieval technique:

- Reduced median response time from 7.91s to 3.20s, approximately 60% faster.
- Reduced LLM calls from 6.78 to 3.19 per question, approximately 53% fewer.
- Improved complete evidence retrieval from 97% to 100%.

### 3. Factual Correctness by Question Type

| Question Type | Basic RAG | All Techniques | Final Pipeline |
|---|---:|---:|---:|
| Two-part | 0.50 | 0.81 | **0.88** |
| Near-miss | 0.41 | 0.67 | **0.84** |
| Original | 0.60 | 0.63 | 0.63 |
| Paraphrase | 0.71 | 0.87 | 0.71 |
| Keyword | 0.68 | 0.50 | 0.43 |

The final pipeline improved factual correctness notably for two-part and near-miss questions.

One limitation was the lower factual correctness score for keyword questions. Although the required evidence was retrieved, shorter cited answers were sometimes scored lower against longer reference answers.

## Production Evaluation

The production implementation was separately evaluated using `notebooks/04_evals.ipynb`.

| Metric | Result |
|---|---:|
| Required evidence retrieval | 97% |
| Hit Rate | 1.00 |
| MRR | 0.88 |
| Faithfulness | 1.00 |
| Correct refusal of unanswerable questions | 3/3 |
| Incorrect refusal of answerable questions | 0% |
| Correct agent/tool routing | 100% |

The 97% required evidence retrieval result comes from the production-code evaluation. It is separate from the 100% complete evidence result in the retrieval experiment; these are different evaluation runs.

## Automated Testing

- 42 Pytest test cases covering chunking, retrieval, agents, guardrails, authentication, rate limiting, and health checks.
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

Backend: `http://localhost:8080`

### 6. Start the Frontend

Open a separate terminal and run:

```bash
streamlit run ui/app.py
```

Frontend: `http://localhost:8501`

### 7. Run Evaluation

With the backend running:

```bash
python -m evals.run_evals
```

### 8. Run Using Docker

```bash
docker compose up --build
```



