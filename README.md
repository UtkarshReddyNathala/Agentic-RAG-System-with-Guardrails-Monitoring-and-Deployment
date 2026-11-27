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

An enterprise-focused Agentic RAG system that answers questions from trusted documents using hybrid retrieval, multi-agent orchestration, reranking, and safety guardrails.

Built with **FastAPI, LangGraph, Qdrant, Jina AI, Gemini, and NeMo Guardrails**, the system is designed to retrieve relevant information, handle complex queries, avoid unsupported answers, and provide reliable responses.

## Problem Statement

Traditional RAG systems can struggle with:
- Retrieving relevant information from large document collections.
- Handling complex questions that require multiple retrieval steps.
- Distinguishing useful documents from irrelevant or noisy content.
- Producing accurate answers when the required information is unavailable.
- Controlling unsafe inputs, prompt injection, and unsupported responses.

This project addresses these challenges through hybrid retrieval, agent-based query processing, reranking, and guardrails.

## Key Features

- **Multi-Agent Architecture:** Planner, Retriever, and Responder agents orchestrated using LangGraph.
- **Hybrid Search:** Combines dense semantic search and sparse BM25 retrieval.
- **Reciprocal Rank Fusion:** Combines results from multiple retrieval methods.
- **Parent-Child Chunking:** Retrieves smaller relevant chunks while preserving their larger document context.
- **Reranking:** Uses Jina Reranker to improve the relevance of retrieved sections.
- **Query Processing:** Supports query rewriting, decomposition, and other retrieval strategies.
- **Safety Guardrails:** Uses NeMo Guardrails to handle prompt injection, unsafe inputs, and inappropriate responses.
- **Conversation Checkpointing:** Maintains conversation state using PostgreSQL.
- **Evaluation:** Uses RAGAS and custom metrics to evaluate retrieval and answer quality.
- **Observability:** Tracks requests, agent execution, LLM calls, and application metrics.
- **Cloud Deployment:** Containerized deployment on AWS ECS Fargate with CI/CD.

## System Architecture

<!-- Add your system architecture diagram here -->

![System Architecture](docs/architecture.png)

## Working of the Project

### 1. Document Ingestion Pipeline

The ingestion pipeline prepares documents for retrieval.

1. **Document Loading:** Accepts PDF, HTML, TXT, DOCX, and PPTX files.
2. **Text Extraction:** Extracts text and relevant document metadata.
3. **Parent-Child Chunking:** Splits documents into parent sections and smaller child chunks.
   - Parent chunk size: 1,600 characters
   - Parent overlap: 200 characters
   - Child chunk size: 500 characters
   - Child overlap: 50 characters
4. **Embedding Generation:** Generates dense embeddings using Jina Embeddings v3 (1,024 dimensions).
5. **Sparse Indexing:** Creates BM25 indexes for keyword-based retrieval.
6. **Storage:** Stores vector representations and document information in Qdrant.

The evaluation dataset contains 6 trusted documents and 57 noisy or unrelated documents to test retrieval quality.

### 2. Query Processing Pipeline

When a user submits a question, it passes through the following stages:

1. **Input Guardrails:** Checks the query for unsafe content and prompt injection attempts.
2. **Planner Agent:** Analyzes the question and determines the required retrieval steps.
3. **Retriever Agent:** Executes the retrieval strategy and gathers relevant document sections.
4. **Responder Agent:** Uses the retrieved context to generate a grounded response.
5. **Output Guardrails:** Checks the generated response before returning it.
6. **Response:** Returns the answer to the user while maintaining conversation state.

### 3. Multi-Agent Architecture

The system uses three agents coordinated through LangGraph.

| Agent | Responsibility |
|---|---|
| Planner | Understands the query and decides how it should be processed. |
| Retriever | Executes retrieval operations and gathers relevant document context. |
| Responder | Generates the final answer using the retrieved information. |

The agents work together through a controlled workflow rather than processing every query as a single LLM call.

## Retrieval Experiments and Final Selection

Multiple retrieval strategies were implemented and evaluated to identify a balance between retrieval quality, response accuracy, latency, and token usage.

### Techniques Explored

- Basic Vector Search
- Query Rewriting
- Question Decomposition
- Hybrid Search
- Reciprocal Rank Fusion (RRF)
- Parent-Child Retrieval
- Jina Reranking
- Self-Query Retrieval
- Multi-Query Retrieval
- HyDE (Hypothetical Document Embeddings)

### Final Retrieval Pipeline

The selected retrieval pipeline is:

**Dense Search + BM25 → Reciprocal Rank Fusion → Parent Section Retrieval → Jina Reranking → Top 5 Context Sections**

Configuration:
- Dense embeddings: Jina Embeddings v3
- Sparse retrieval: BM25
- RRF constant: 60
- Candidate parent sections: Up to 15
- Reranking: Jina Reranker
- Final context: Top 5 sections
- Maximum context size: 25,000 characters

The final pipeline was selected because it provides strong retrieval quality with lower latency and fewer LLM calls than using every retrieval technique together.

### Retrieval Experiment Results

Evaluated using a dataset of 36 questions.

| Metric | Basic RAG | Final Pipeline | All Techniques |
|---|---:|---:|---:|
| All evidence found | 85% | 100% | 97% |
| Factual correctness | 0.58 | 0.68 | 0.67 |
| Unanswerable questions correctly refused | 2/3 | 3/3 | 3/3 |
| Answerable questions wrongly refused | 9% | 0% | 3% |
| Median response time | 3.2s | 3.2s | 7.9s |
| LLM calls per question | 2.0 | 3.2 | 6.8 |
| LLM tokens per question | 3,953 | 2,430 | 2,928 |

**Why the Final Pipeline was selected:**

- Achieved 100% evidence retrieval in the experiment.
- Improved factual correctness from 0.58 to 0.68.
- Correctly refused all tested unanswerable questions.
- Maintained the same median response time as Basic RAG.
- Used approximately 39% fewer LLM tokens than Basic RAG.
- Required fewer LLM calls and less time than the All Techniques configuration.

## Evaluation and Testing

The system was evaluated using RAGAS and custom evaluation metrics.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Faithfulness | Measures whether answers are supported by retrieved context. |
| Answer Relevancy | Measures how relevant the answer is to the question. |
| Context Precision | Measures the relevance of retrieved context. |
| Context Recall | Measures whether the required information was retrieved. |
| Answer Correctness | Measures the correctness of generated answers. |
| Tool Correctness | Uses Jaccard similarity to compare expected and actual tool outputs. |

### Evaluation Results

The production evaluation achieved:

| Metric | Result |
|---|---:|
| Required evidence retrieval | 97% |
| Faithfulness | 1.00 |
| Unanswerable questions correctly refused | 3/3 |
| Correct agent/tool routing | 100% |

### Automated Testing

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

Key metrics include:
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

Add the credentials required by the services you have configured. Optional integrations can be left unset when not being used.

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

The FastAPI backend will be available at:

```text
http://localhost:8080
```

### 6. Start the Frontend

Open a separate terminal and run:

```bash
streamlit run ui/app.py
```

The frontend will be available at:

```text
http://localhost:8501
```

### 7. Run Evaluation

With the backend running, execute:

```bash
python -m evals.run_evals
```

### 8. Run Using Docker

```bash
docker compose up --build
```

---

## Project Highlights

- Built an agent-based RAG workflow using LangGraph with three specialized agents.
- Combined dense and sparse retrieval using Reciprocal Rank Fusion.
- Improved retrieval quality using parent-child chunking and Jina reranking.
- Evaluated multiple retrieval strategies using a 36-question benchmark.
- Achieved 100% evidence retrieval in the selected retrieval experiment.
- Achieved 1.00 faithfulness in the production evaluation.
- Implemented guardrails, authentication, rate limiting, and conversation checkpointing.
- Deployed separate API and frontend services on AWS ECS Fargate.


