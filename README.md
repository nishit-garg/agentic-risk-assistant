# Agentic Financial Risk & Equity Research Assistant

A production-grade, multi-agent equity research engine built with **LangGraph**, **FastAPI**, **RedisVL Semantic Caching**, and **yfinance**.

## Features
* **Multi-Agent Orchestration:** Powered by LangGraph state machine supporting single-stock deep dives and side-by-side comparisons.
* **Deterministic ML Scoring Engine:** Calculates quantitative financial health ratings (BUY / HOLD / SELL).
* **RedisVL Semantic Caching:** Native Redis vector similarity matching via OpenAI embeddings to prevent redundant LLM invocations for rephrased queries.
* **Production REST API:** Built with FastAPI, auto-generated OpenAPI documentation, and Pydantic validation.

## Local Setup

### 1. Environment & Dependencies
```bash
python -m venv .venv
# Activate: source .venv/bin/activate (Mac/Linux) or .venv\Scripts\Activate.ps1 (Windows)
pip install -e .
```

### 2. Configuration
Copy .env.example to .env and configure:
```OPENAI_API_KEY=sk-proj-your_key_here
LLM_MODEL=gpt-4o-mini
REDIS_URL=redis://localhost:6379
```

### 3. Start Redis Stack (Required for Vector Search)
```commandline
docker run -d --name redis-stack -p 6379:6379 -p 8001:8001 redis/redis-stack:latest
```

### 4. Run the Server
```commandline
uvicorn src.risk_assistant.main:app --reload --port 8000
```
Open http://localhost:8000/docs to test the API via Swagger UI. View your semantic cache data inside Redis Insight at http://localhost:8001.

## 🐳 Quickstart with Docker Compose

Run the entire platform—FastAPI application server and Redis Stack (Vector DB)—in isolated containers with a single command:

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running.
- Environment variables configured in a `.env` file at the project root:
  ```env
  OPENAI_API_KEY=your_openai_api_key_here
  ```
  
### Build images and start all services in background mode
docker compose up --build -d

### Verify container statuses
docker compose ps

### Follow API logs
docker compose logs -f api

### Stop all running containers
docker compose down