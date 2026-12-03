#!/usr/bin/env bash
# Run both backend and frontend. Use two terminals, or run backend in background.
set -e
cd "$(dirname "$0")"

# Ensure dependencies (optional: comment out if you use venv)
if ! python3 -c "import streamlit" 2>/dev/null; then
  echo "Installing dependencies (run: pip install -r requirements.txt or use a venv)..."
  python3 -m pip install -q streamlit requests fastapi uvicorn pandas seaborn matplotlib langchain langchain-openai langchain-core
fi

echo "Starting backend on http://127.0.0.1:8000 ..."
(cd backend && python3 -m uvicorn main:app --host 0.0.0.0 --port 8000) &
BACKEND_PID=$!
sleep 3

echo "Starting Streamlit on http://localhost:8501 ..."
python3 -m streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true &
FRONTEND_PID=$!

echo ""
echo "  Backend:  http://127.0.0.1:8000"
echo "  API docs: http://127.0.0.1:8000/docs"
echo "  App:      http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop both. (PIDs: $BACKEND_PID $FRONTEND_PID)"
wait
