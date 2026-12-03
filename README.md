# Titanic Dataset Chatbot

A chat app that lets you ask questions about the Titanic passenger dataset in plain English. You get text answers and optional visualizations (histograms, bar charts). The backend uses a LangChain agent with tools; the frontend is a Streamlit chat UI.

---

## What This App Does

- **Natural language Q&A** — e.g. “What percentage of passengers were male?”, “What was the average fare?”
- **Visualizations** — e.g. “Show me a histogram of ages”, “How many passengers per port?”
- **Backend API** — FastAPI with a ReAct agent (OpenAI) and tools for querying and plotting the Titanic data.
- **Frontend** — Streamlit chat interface that calls the API and displays text + base64 images.

---

## How to Use the App

1. **Start the app** — Run `./run_app.sh` (or start backend and frontend separately). Open **http://localhost:8501** in your browser.

2. **Ask questions** — Type in the chat box at the bottom in plain English. Examples:
   - *What percentage of passengers were male?*
   - *What was the average ticket fare?*
   - *How many people survived?*
   - *Show me a histogram of ages*
   - *How many passengers embarked from each port?*

3. **Use example questions** — Click the **>** on the top-left to open the sidebar and tap any example question to run it.

4. **Read answers** — The app shows a text reply and, when you ask for a chart, an image (e.g. histogram or bar chart) in the chat.

5. **Keep chatting** — Conversation history stays on the page until you refresh. Ask follow-up questions anytime.

---

## Folder Structure

```
titanic-chatbot/
├── backend/                    # FastAPI + LangChain agent
│   ├── main.py                 # FastAPI app, /chat, /health, CORS, agent setup
│   ├── tools.py                # LangChain tools: query_data, create_histogram, create_bar_chart, list_columns
│   ├── data_loader.py          # Load Titanic dataset (seaborn/URL), get_titanic_df(), get_schema_info()
│   ├── swagger.yaml            # OpenAPI 3 spec; served at GET /swagger.yaml
│   ├── requirements-backend.txt # Backend-only deps (FastAPI, uvicorn, langchain, pandas, etc.)
│   └── favicon.svg             # Favicon for API docs
│
├── frontend/                   # Streamlit chat UI
│   ├── app.py                  # Streamlit app: chat UI, calls API, renders text + images
│   ├── requirements-frontend.txt # Frontend-only deps (streamlit, requests)
│   └── favicon.svg             # App favicon
│
├── backend/.env.example        # Backend env template (OPENAI_API_KEY)
├── frontend/.env.example       # Frontend env template (TITANIC_API_URL)
├── .gitignore                  # .env, __pycache__, venv, IDE/OS files
├── requirements.txt            # Combined deps for running everything (backend + frontend)
├── render.yaml                 # Render.com blueprint: backend + frontend services
├── run_app.sh                  # Start backend + frontend (optional pip install)
├── run_backend.sh              # Start backend only (uvicorn on port 8000)
└── run_frontend.sh             # Start frontend only (streamlit)
```

---

## Backend (`backend/`)

| File | Purpose |
|------|--------|
| **main.py** | FastAPI app: `POST /chat` (question → text + optional `visualization_base64`), `GET /health`, `GET /swagger.yaml`, `GET /favicon.ico`. CORS enabled. Lazy-inits a LangChain ReAct agent (OpenAI); if no `OPENAI_API_KEY`, uses a simple fallback that calls tools directly. |
| **swagger.yaml** | OpenAPI 3 spec for the API; served at `/swagger.yaml`. |
| **tools.py** | Four LangChain tools: `query_data(question)` (counts, percentages, averages, survival, ports, etc.), `create_histogram(column_name, title)`, `create_bar_chart(categorical_column, title)`, `list_columns()`. Uses `data_loader` for the DataFrame; charts are returned as `IMAGE:<base64>`. |
| **data_loader.py** | Loads Titanic dataset via seaborn (or URL fallback), caches it. Exposes `get_titanic_df()` and `get_schema_info()` for tools and agent. |
| **requirements-backend.txt** | fastapi, uvicorn, langchain, langchain-openai, langchain-core, pandas, seaborn, matplotlib, python-multipart. |

---

## Frontend (`frontend/`)

| File | Purpose |
|------|--------|
| **app.py** | Streamlit app: chat UI with session state for messages, calls `TITANIC_API_URL/chat`, displays text and decodes `visualization_base64` to show images. Sidebar with example questions. Uses `.env` (via dotenv) for `TITANIC_API_URL`. |
| **requirements-frontend.txt** | streamlit, requests. |

---

## Configuration

- **Environment**  
  Each service loads `.env` from its own folder. Copy the example in that folder to `.env`:
  - **Backend:** `backend/.env.example` → `backend/.env`. Set `OPENAI_API_KEY` (optional; without it, backend uses tool-only fallback).
  - **Frontend:** `frontend/.env.example` → `frontend/.env`. Set `TITANIC_API_URL` (default `http://localhost:8000` for local dev).

- **Deployment (Render)**  
  `render.yaml` defines two web services: backend (uvicorn) and frontend (streamlit). Set `OPENAI_API_KEY` on the backend and `TITANIC_API_URL` on the frontend to the deployed backend URL.

---

## How to Run

1. **One command (backend + frontend)**  
   ```bash
   ./run_app.sh
   ```  
   Backend: http://127.0.0.1:8000  
   Frontend: http://localhost:8501  

2. **Backend only**  
   ```bash
   ./run_backend.sh
   ```  
   Or: `cd backend && python3 -m uvicorn main:app --reload --host 0.0.0.0 --port 8000`

3. **Frontend only** (expects backend at `TITANIC_API_URL`)  
   ```bash
   ./run_frontend.sh
   ```  
   Or: `python3 -m streamlit run frontend/app.py`

4. **Dependencies**  
   - Full stack: `pip install -r requirements.txt`  
   - Backend only: `pip install -r backend/requirements-backend.txt`  
   - Frontend only: `pip install -r frontend/requirements-frontend.txt`  

---

## API Summary

- **POST /chat** — Body: `{ "question": "..." }`. Response: `{ "text": "...", "visualization_base64": "<base64 or null>" }`.
- **GET /health** — Returns `{ "status": "ok" }`.
- **GET /swagger.yaml** — OpenAPI 3 YAML spec (see `backend/swagger.yaml`).
- **GET /docs** — FastAPI Swagger UI (when running the backend).

Full request/response shapes and examples are in `backend/swagger.yaml`.

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, LangChain (ReAct agent), LangChain OpenAI, pandas, seaborn, matplotlib.
- **Frontend:** Streamlit, requests.
- **Data:** Titanic dataset from seaborn (or fallback URL).

---

## Ignored / Not Committed

See `.gitignore`: `.env`, `.env.local`, `__pycache__/`, `*.pyc`, `.venv/`, `venv/`, `.idea/`, `.DS_Store`, `*.log`.
