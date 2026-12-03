"""
FastAPI backend for the Titanic chatbot.
LangChain agent with tools for querying and visualizing the dataset.
"""
import base64
import os
import re
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel

from tools import query_data, create_histogram, create_bar_chart, list_columns, get_last_chart_png

app = FastAPI(title="Titanic Chatbot API", description="Titanic dataset chatbot API. See /swagger.yaml for OpenAPI spec.")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    """Root route so / doesn't 404."""
    return {
        "message": "Titanic Chatbot API",
        "docs": "/docs",
        "health": "/health",
        "chat": "POST /chat",
    }


# Lazy init of LangChain agent (needs OPENAI_API_KEY)
_agent_executor = None


def _get_agent():
    global _agent_executor
    if _agent_executor is not None:
        return _agent_executor
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import PromptTemplate

    REACT_PROMPT = """You are a helpful assistant that answers questions about the Titanic passenger dataset.
You have access to the following tools:

{tools}

Use the following format:
Question: the input question
Thought: think step by step
Action: the action to take, one of [{tool_names}]
Action Input: the input (e.g. "percentage of male passengers" or "age" for histogram)
Observation: the result
... (repeat as needed)
Thought: I now know the final answer
Final Answer: your reply. If a tool returned IMAGE:..., include that full line in Final Answer so the frontend can display the chart.

Question: {input}
Thought: {agent_scratchpad}"""

    tools = [query_data, create_histogram, create_bar_chart, list_columns]
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = PromptTemplate.from_template(REACT_PROMPT)
    agent = create_react_agent(llm, tools, prompt)
    _agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True, return_intermediate_steps=True)
    return _agent_executor


def _fallback_response(question: str) -> str:
    """When no API key: route simple questions to tools directly."""
    q = question.lower().strip()
    # Histogram
    if "histogram" in q:
        col = "fare" if "fare" in q else "age"
        out = create_histogram.invoke({"column_name": col, "title": f"Passenger {col}"})
        return f"Here's the histogram of {col}.\n{out}"
    # Bar chart by port
    if "embark" in q or "port" in q:
        text_out = query_data.invoke({"question": question})
        chart_out = create_bar_chart.invoke({"categorical_column": "embarked", "title": "Passengers by port"})
        return f"{text_out}\n{chart_out}"
    # Default: query_data only
    return query_data.invoke({"question": question})


class ChatRequest(BaseModel):
    question: str


# Last chart PNG bytes (served at GET /chart/latest to avoid base64 in JSON)
_last_chart_png: Optional[bytes] = None


class ChatResponse(BaseModel):
    text: str
    visualization_base64: Optional[str] = None
    chart_url: Optional[str] = None
    chart_base64: Optional[str] = None  # PNG as base64 from tool (no decode); frontend uses this first


# Match IMAGE: then capture base64 (allow whitespace in case of line wraps)
_IMAGE_PATTERN = re.compile(r"IMAGE:([A-Za-z0-9+/=\s]+)")


def extract_image_from_output(output: str) -> tuple[str, Optional[str]]:
    """If output contains IMAGE:<base64>, return (text without that part, base64). Else (output, None)."""
    match = _IMAGE_PATTERN.search(output)
    if match:
        b64 = match.group(1).replace("\n", "").replace(" ", "").strip()
        if b64:
            text = (output[: match.start()] + output[match.end() :]).strip()
            return text, b64
    return output.strip(), None


def extract_image_from_any_string(s: str) -> Optional[str]:
    """Return first IMAGE: base64 payload found in s, or None."""
    match = _IMAGE_PATTERN.search(s)
    if match:
        b64 = match.group(1).replace("\n", "").replace(" ", "").strip()
        return b64 if b64 else None
    return None


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    question = request.question.strip()
    try:
        agent_executor = _get_agent()
        viz_b64 = None
        if agent_executor is not None:
            result = agent_executor.invoke({"input": question})
            output = result.get("output", "")
            for step in result.get("intermediate_steps", []):
                if len(step) >= 2 and isinstance(step[1], str):
                    viz_b64 = extract_image_from_any_string(step[1])
                    if viz_b64:
                        break
            if viz_b64 is None:
                text, viz_b64 = extract_image_from_output(output)
            else:
                text, _ = extract_image_from_output(output)
                if not text.strip():
                    text = "Here's the visualization you asked for."
        else:
            output = _fallback_response(question)
            text, viz_b64 = extract_image_from_output(output)
        if viz_b64 and not text.strip():
            text = "Here’s the visualization you asked for."
        chart_url = None
        chart_base64 = None
        if viz_b64:
            png_bytes = get_last_chart_png()
            if png_bytes and len(png_bytes) >= 100:
                global _last_chart_png
                _last_chart_png = png_bytes
                chart_url = "/chart/latest"
                chart_base64 = base64.b64encode(png_bytes).decode("ascii")
            else:
                try:
                    clean = viz_b64.replace("\n", "").replace(" ", "").strip()
                    if clean.upper().startswith("IMAGE:"):
                        clean = clean[6:].strip()
                    png_bytes = base64.b64decode(clean, validate=False)
                    if len(png_bytes) >= 100:
                        _last_chart_png = png_bytes
                        chart_url = "/chart/latest"
                        chart_base64 = base64.b64encode(png_bytes).decode("ascii")
                except Exception:
                    pass
        return ChatResponse(text=text, visualization_base64=viz_b64, chart_url=chart_url, chart_base64=chart_base64)
    except Exception as e:
        return ChatResponse(
            text=f"Sorry, I couldn't process that. Error: {str(e)}. Try asking about passenger stats, percentages, averages, or request a histogram of age/fare.",
            visualization_base64=None,
            chart_url=None,
            chart_base64=None,
        )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/chart/latest", include_in_schema=False)
def chart_latest():
    """Serve the last generated chart as PNG (avoids base64 in JSON)."""
    global _last_chart_png
    if _last_chart_png is None:
        raise HTTPException(status_code=404, detail="No chart available")
    return Response(content=_last_chart_png, media_type="image/png")


# Swagger/OpenAPI YAML and favicon
_swagger_path = Path(__file__).resolve().parent / "swagger.yaml"
_favicon_path = Path(__file__).resolve().parent / "favicon.svg"


@app.get("/swagger.yaml", include_in_schema=False)
def get_swagger_yaml():
    """Serve the OpenAPI/Swagger spec as YAML."""
    if not _swagger_path.exists():
        raise HTTPException(status_code=404, detail="swagger.yaml not found")
    return PlainTextResponse(
        _swagger_path.read_text(),
        media_type="application/x-yaml",
    )


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Serve MS favicon for API docs/browser tab."""
    if _favicon_path.exists():
        return FileResponse(_favicon_path, media_type="image/svg+xml")
    return Response(status_code=204)
