"""LangChain tools for querying and visualizing the Titanic dataset."""
import io
import base64
from typing import Optional

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from langchain_core.tools import tool

from data_loader import get_titanic_df, get_schema_info

# Last chart PNG bytes (set by create_histogram/create_bar_chart; read by main for /chart/latest)
_last_chart_png: Optional[bytes] = None


def get_last_chart_png() -> Optional[bytes]:
    """Return the PNG bytes of the last generated chart, or None."""
    return _last_chart_png


def _fig_to_base64_and_store(fig, store: bool = True) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    png_bytes = buf.read()
    global _last_chart_png
    if store:
        _last_chart_png = png_bytes
    return base64.b64encode(png_bytes).decode("utf-8")


@tool
def query_data(question: str) -> str:
    """Answer a factual question about the Titanic dataset. Use for: counts, percentages, averages, sums. Input: natural language (e.g. 'percentage of male passengers', 'average fare', 'passengers per port')."""
    df = get_titanic_df()
    question_lower = question.lower()

    # Percentage of males
    if "male" in question_lower and ("percent" in question_lower or "percentage" in question_lower):
        total = len(df)
        males = (df["sex"] == "male").sum()
        pct = round(100 * males / total, 2)
        return f"{pct}% of passengers were male ({males} out of {total})."

    # Average fare
    if "average" in question_lower and "fare" in question_lower:
        avg = df["fare"].mean()
        return f"The average ticket fare was ${avg:.2f}."

    # Passengers per port
    if "embark" in question_lower or "port" in question_lower:
        counts = df["embarked"].value_counts()
        port_names = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
        parts = [f"{port_names.get(k, k)}: {v}" for k, v in counts.items()]
        return "Passengers embarked from: " + "; ".join(parts) + "."

    # Survival rate
    if "survive" in question_lower:
        total = len(df)
        survived = df["survived"].sum()
        pct = round(100 * survived / total, 2)
        return f"{pct}% of passengers survived ({survived} out of {total})."

    # Count by class
    if "class" in question_lower and ("how many" in question_lower or "count" in question_lower):
        counts = df["pclass"].value_counts().sort_index()
        return "Passengers by class: " + ", ".join([f"Class {k}: {v}" for k, v in counts.items()]) + "."

    # Generic: try to run a safe pandas expression (simplified)
    try:
        if "total" in question_lower or "number" in question_lower or "how many" in question_lower:
            return f"There are {len(df)} passengers in the dataset."
        if ("mean" in question_lower or "average" in question_lower) and "age" in question_lower:
            return f"The average age is {df['age'].mean():.1f} years."
    except Exception:
        pass

    return get_schema_info() + "\n\nRephrase your question using the columns above, or ask for a histogram/bar chart."


@tool
def create_histogram(column_name: str, title: Optional[str] = None) -> str:
    """Create a histogram of a numeric column. Input: column name (age, fare, sibsp, or parch). Use when user asks for histogram of ages, fares, etc."""
    df = get_titanic_df()
    col = column_name.strip().lower()
    if col not in ["age", "fare", "sibsp", "parch"]:
        return f"Unknown column '{column_name}'. Use one of: age, fare, sibsp, parch."

    fig, ax = plt.subplots(figsize=(8, 4))
    series = df[col].dropna()
    ax.hist(series, bins=min(30, max(10, len(series) // 5)), edgecolor="black", alpha=0.7)
    ax.set_xlabel(col.capitalize())
    ax.set_ylabel("Count")
    ax.set_title(title or f"Distribution of {col.capitalize()}")
    plt.tight_layout()
    b64 = _fig_to_base64_and_store(fig)
    plt.close(fig)
    return f"IMAGE:{b64}"


@tool
def create_bar_chart(categorical_column: str, title: Optional[str] = None) -> str:
    """Create a bar chart of counts for a categorical column. Input: column name (sex, embarked, pclass, class, who). Use for 'how many per port/class/sex' or to show counts."""
    df = get_titanic_df()
    col = categorical_column.strip().lower()
    allowed = ["sex", "embarked", "pclass", "class", "who", "alive", "alone"]
    if col not in allowed and col not in df.columns:
        return f"Use one of: {', '.join(allowed)}."

    counts = df[col].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax, edgecolor="black", alpha=0.8)
    ax.set_xlabel(col.capitalize())
    ax.set_ylabel("Count")
    ax.set_title(title or f"Count by {col.capitalize()}")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    b64 = _fig_to_base64_and_store(fig)
    plt.close(fig)
    return f"IMAGE:{b64}"


@tool
def list_columns() -> str:
    """List Titanic dataset columns and types. Use when you need to know what to query or plot."""
    return get_schema_info()
