from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import pandas as pd
import streamlit as st
from openai import OpenAI

from analyze_sales_trend import (
    CHART_PATH,
    SALES_CSV,
    find_largest_monthly_drop,
    load_monthly_revenue,
    plot_category_trend,
)
from review_vector_db import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DB_DIR,
    DEFAULT_LOCAL_MODEL,
    get_embedding_model,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_OLLAMA_MODEL = "phi3"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"


st.set_page_config(
    page_title="E-commerce Analytics RAG",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    :root {
        --surface: #ffffff;
        --surface-muted: #f1f4f8;
        --ink: #172033;
        --muted: #687386;
        --line: #d9e0ea;
        --accent: #2563eb;
        --accent-soft: #e8f0ff;
        --success: #0f766e;
        --danger: #b42318;
    }

    .block-container {
        max-width: 1480px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
    }

    h1, h2, h3 {
        letter-spacing: 0;
        color: var(--ink);
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] label {
        color: var(--ink);
    }

    .app-header {
        display: flex;
        align-items: stretch;
        justify-content: space-between;
        gap: 1rem;
        padding: 1rem 1.1rem;
        margin-bottom: 1rem;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--surface);
        box-shadow: 0 10px 30px rgba(23, 32, 51, 0.05);
    }

    .app-title {
        margin: 0;
        font-size: 1.55rem;
        line-height: 1.2;
        font-weight: 750;
        color: var(--ink);
    }

    .app-subtitle {
        margin: .35rem 0 0;
        color: var(--muted);
        font-size: .94rem;
    }

    .status-strip {
        display: flex;
        flex-wrap: wrap;
        gap: .45rem;
        justify-content: flex-end;
        align-content: center;
        min-width: 280px;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: .4rem;
        padding: .42rem .62rem;
        border-radius: 999px;
        border: 1px solid var(--line);
        background: var(--surface-muted);
        color: var(--ink);
        font-size: .82rem;
        font-weight: 650;
        white-space: nowrap;
    }

    .status-dot {
        width: .52rem;
        height: .52rem;
        border-radius: 999px;
        background: var(--success);
    }

    .kpi-card {
        min-height: 96px;
        padding: .78rem .85rem;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--surface);
        box-shadow: 0 8px 22px rgba(23, 32, 51, 0.045);
    }

    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(125px, 1fr));
        gap: .75rem;
        margin-bottom: .85rem;
    }

    .kpi-label {
        margin: 0 0 .25rem;
        color: var(--muted);
        font-size: .75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .04em;
    }

    .kpi-value {
        margin: 0;
        color: var(--ink);
        font-size: 1.25rem;
        line-height: 1.15;
        font-weight: 760;
    }

    .kpi-detail {
        margin: .4rem 0 0;
        color: var(--muted);
        font-size: .84rem;
    }

    .section-label {
        margin: .4rem 0 .6rem;
        color: var(--ink);
        font-size: 1.02rem;
        font-weight: 750;
    }

    .insight-band {
        padding: .8rem .9rem;
        border-left: 4px solid var(--danger);
        border-radius: 8px;
        background: #fff7f6;
        border-top: 1px solid #f7d5d1;
        border-right: 1px solid #f7d5d1;
        border-bottom: 1px solid #f7d5d1;
        color: var(--ink);
        font-size: .92rem;
    }

    .answer-panel {
        padding: .85rem .95rem;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--surface);
    }

    .review-card {
        padding: .8rem .9rem;
        margin-bottom: .7rem;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: #ffffff;
    }

    .review-meta {
        color: var(--muted);
        font-size: .82rem;
        margin-bottom: .35rem;
    }

    .review-title {
        color: var(--ink);
        font-size: .95rem;
        font-weight: 740;
        margin-bottom: .25rem;
    }

    .review-text {
        color: #273449;
        font-size: .9rem;
        line-height: 1.45;
    }

    .stButton > button {
        width: 100%;
        min-height: 2.65rem;
        border-radius: 8px;
        border: 1px solid #1d4ed8;
        background: #2563eb;
        color: #ffffff;
        font-weight: 700;
    }

    .stButton > button:hover {
        border-color: #1e40af;
        background: #1d4ed8;
        color: #ffffff;
    }

    .native-question-form {
        padding: .9rem .95rem;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--surface);
    }

    .native-question-label {
        display: block;
        margin-bottom: .42rem;
        color: var(--ink);
        font-size: .9rem;
        font-weight: 700;
    }

    .native-question-row {
        display: flex;
        gap: .65rem;
    }

    .native-question-input {
        flex: 1;
        min-width: 0;
        min-height: 2.7rem;
        padding: .55rem .75rem;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: #ffffff;
        color: var(--ink);
        font-size: .95rem;
    }

    .native-question-button {
        min-height: 2.7rem;
        padding: .55rem .95rem;
        border: 1px solid #1d4ed8;
        border-radius: 8px;
        background: #2563eb;
        color: #ffffff;
        font-weight: 750;
        cursor: pointer;
    }

    .native-question-button:hover {
        background: #1d4ed8;
    }

    .question-links {
        display: flex;
        flex-wrap: wrap;
        gap: .45rem;
        margin-top: .65rem;
        margin-bottom: .35rem;
    }

    .question-links a {
        display: inline-flex;
        align-items: center;
        min-height: 2rem;
        padding: .35rem .58rem;
        border: 1px solid var(--line);
        border-radius: 999px;
        background: var(--surface);
        color: var(--ink);
        font-size: .82rem;
        font-weight: 650;
        text-decoration: none;
    }

    .question-links a:hover {
        border-color: #bfdbfe;
        background: var(--accent-soft);
        color: #1d4ed8;
        text-decoration: none;
    }

    [data-testid="stImage"] img {
        border-radius: 8px;
        border: 1px solid var(--line);
        box-shadow: 0 10px 28px rgba(23, 32, 51, 0.06);
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        background: #ffffff;
    }

    @media (max-width: 900px) {
        .app-header {
            flex-direction: column;
        }

        .status-strip {
            justify-content: flex-start;
            min-width: 0;
        }

        .native-question-row {
            flex-direction: column;
        }
    }
</style>
"""


def format_money(value: float) -> str:
    return f"${value:,.0f}"


def apply_custom_styles() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def get_secret(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value

    try:
        secret_value = st.secrets[name]
    except Exception:
        return None

    return str(secret_value) if secret_value else None


@st.cache_data(show_spinner=False)
def load_sales_data(path: Path = SALES_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} was not found.")

    sales = pd.read_csv(path, parse_dates=["order_date"])
    sales["month"] = sales["order_date"].dt.to_period("M").dt.to_timestamp()
    return sales


@st.cache_data(show_spinner=False)
def get_sales_context(path: Path = SALES_CSV) -> tuple[str, dict[str, object]]:
    sales = load_sales_data(path)
    monthly_revenue = load_monthly_revenue(path)
    largest_drop = find_largest_monthly_drop(monthly_revenue)

    total_revenue = float(sales["revenue"].sum())
    order_count = int(sales["order_id"].nunique())
    units_sold = int(sales["quantity"].sum())
    avg_order_value = total_revenue / order_count if order_count else 0.0
    start_date = sales["order_date"].min().date().isoformat()
    end_date = sales["order_date"].max().date().isoformat()

    category_summary = (
        sales.groupby("category")
        .agg(
            revenue=("revenue", "sum"),
            orders=("order_id", "nunique"),
            units=("quantity", "sum"),
            avg_order_value=("revenue", "mean"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index()
    )

    latest_month = monthly_revenue["month"].max()
    latest_month_summary = (
        monthly_revenue[monthly_revenue["month"] == latest_month]
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )

    top_products = (
        sales.groupby(["product_name", "category"])
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"))
        .sort_values("revenue", ascending=False)
        .head(5)
        .reset_index()
    )

    category_for_drop = str(largest_drop["category"])
    largest_drop_month = largest_drop["month"].strftime("%B %Y")
    largest_drop_amount = abs(float(largest_drop["revenue_change"]))

    summary_lines = [
        f"Sales period: {start_date} to {end_date}",
        f"Total revenue: {format_money(total_revenue)}",
        f"Orders: {order_count:,}",
        f"Units sold: {units_sold:,}",
        f"Average order value: {format_money(avg_order_value)}",
        (
            "Largest month-over-month revenue drop: "
            f"{category_for_drop} in {largest_drop_month}, down {format_money(largest_drop_amount)}"
        ),
        "",
        "Revenue by category:",
        category_summary.to_string(index=False, formatters={"revenue": format_money, "avg_order_value": format_money}),
        "",
        f"Latest month revenue by category ({latest_month.strftime('%B %Y')}):",
        latest_month_summary.to_string(index=False, formatters={"revenue": format_money}),
        "",
        "Top products by revenue:",
        top_products.to_string(index=False, formatters={"revenue": format_money}),
    ]

    metrics = {
        "total_revenue": total_revenue,
        "order_count": order_count,
        "units_sold": units_sold,
        "avg_order_value": avg_order_value,
        "start_date": start_date,
        "end_date": end_date,
        "largest_drop_category": category_for_drop,
        "largest_drop_month": largest_drop_month,
        "largest_drop_amount": largest_drop_amount,
        "category_summary": category_summary,
        "latest_month_summary": latest_month_summary,
        "top_products": top_products,
    }

    return "\n".join(summary_lines), metrics


def ensure_dashboard_exists() -> None:
    if CHART_PATH.exists():
        return

    monthly_revenue = load_monthly_revenue(SALES_CSV)
    largest_drop = find_largest_monthly_drop(monthly_revenue)
    plot_category_trend(
        monthly_revenue,
        str(largest_drop["category"]),
        largest_drop,
        CHART_PATH,
    )


@st.cache_resource(show_spinner=False)
def get_review_vector_db(offline: bool = True):
    from langchain_chroma import Chroma

    if not DEFAULT_DB_DIR.exists():
        raise FileNotFoundError(
            f"{DEFAULT_DB_DIR.name} was not found. Run `python review_vector_db.py ingest` first."
        )

    embeddings = get_embedding_model(
        provider="local",
        local_model_name=DEFAULT_LOCAL_MODEL,
        offline=offline,
    )
    return Chroma(
        collection_name=DEFAULT_COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DEFAULT_DB_DIR),
    )


def search_review_chunks(question: str, top_k: int = 3, offline: bool = True) -> list[dict[str, object]]:
    vector_db = get_review_vector_db(offline=offline)
    results = vector_db.similarity_search_with_score(question, k=max(top_k * 50, 50))

    unique_results: list[dict[str, object]] = []
    seen_chunks = set()
    for document, score in results:
        if document.page_content in seen_chunks:
            continue

        seen_chunks.add(document.page_content)
        unique_results.append(
            {
                "rank": len(unique_results) + 1,
                "score": float(score),
                "review_chunk": document.page_content,
                "metadata": document.metadata,
            }
        )

        if len(unique_results) == top_k:
            break

    return unique_results


def build_context_prompt(question: str, sales_context: str, review_results: list[dict[str, object]]) -> str:
    review_lines = []
    for result in review_results:
        metadata = result["metadata"]
        product = metadata.get("product_name", "Unknown product")
        category = metadata.get("category", "Unknown category")
        rating = metadata.get("rating", "unknown")
        review_lines.append(
            "\n".join(
                [
                    f"Review result {result['rank']}:",
                    f"Product: {product}",
                    f"Category: {category}",
                    f"Rating: {rating}",
                    f"Similarity score: {result['score']:.4f}",
                    f"Chunk: {result['review_chunk']}",
                ]
            )
        )

    review_context = "\n\n".join(review_lines) if review_lines else "No relevant review chunks found."

    return f"""
Analytical question:
{question}

Sales metrics from sales_data.csv:
{sales_context}

Relevant customer review chunks from the local Chroma DB:
{review_context}

Answering instructions:
- Use the sales metrics and review evidence together.
- Call out the most important numbers directly.
- Mention when review evidence is directional rather than conclusive.
- Keep the answer clear for an e-commerce operator.
- End with 2 or 3 practical next actions.
""".strip()


@st.cache_resource(show_spinner=False)
def get_openai_client(api_key: str, base_url: str | None) -> OpenAI:
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def stream_llm_response(
    prompt: str,
    model: str,
    api_key: str,
    base_url: str | None,
) -> Iterable[str]:
    client = get_openai_client(api_key, base_url)
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior e-commerce analytics analyst. "
                    "Ground your answer in the provided metrics and review snippets."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        stream=True,
    )

    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


def metric_card(label: str, value: str, detail: str) -> str:
    return (
        '<div class="kpi-card">'
        f'<p class="kpi-label">{label}</p>'
        f'<p class="kpi-value">{value}</p>'
        f'<p class="kpi-detail">{detail}</p>'
        "</div>"
    )


def render_metric_strip(metrics: dict[str, object]) -> None:
    st.markdown(
        (
            '<div class="kpi-grid">'
            f'{metric_card("Revenue", format_money(float(metrics["total_revenue"])), "All categories")}'
            f'{metric_card("Orders", f"{int(metrics["order_count"]):,}", "Transactions")}'
            f'{metric_card("Units", f"{int(metrics["units_sold"]):,}", "Items sold")}'
            f'{metric_card("Avg Order", format_money(float(metrics["avg_order_value"])), "Per order")}'
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_header(metrics: dict[str, object], llm_provider: str, model: str) -> None:
    provider_label = "Local" if llm_provider == "Ollama local" else "API"
    st.markdown(
        f"""
        <div class="app-header">
            <div>
        <div class="app-title">E-commerce Analytics RAG</div>
                <p class="app-subtitle">{metrics["start_date"]} to {metrics["end_date"]}</p>
            </div>
            <div class="status-strip">
                <span class="status-pill"><span class="status-dot"></span>{provider_label}: {model}</span>
                <span class="status-pill">Chroma: ready</span>
                <span class="status-pill">Dashboard: ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_largest_drop(metrics: dict[str, object]) -> None:
    st.markdown(
        f"""
        <div class="insight-band">
            <strong>Largest MoM drop:</strong>
            {metrics["largest_drop_category"]} fell by
            {format_money(float(metrics["largest_drop_amount"]))}
            in {metrics["largest_drop_month"]}.
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_query_question() -> str:
    value = st.query_params.get("question", "")
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value)


def render_question_links() -> None:
    examples = [
        "Why did Electronics revenue drop?",
        "Which category is strongest overall?",
        "What do reviews say about late delivery?",
    ]
    links = " ".join(
        f'<a href="?question={quote(example)}">{example}</a>' for example in examples
    )
    st.markdown(
        f"""
        <div class="question-links">
            {links}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_custom_styles()

    with st.sidebar:
        st.header("Runtime")
        llm_provider = st.radio(
            "LLM provider",
            options=["Ollama local", "OpenAI API"],
            index=0,
        )

        if llm_provider == "Ollama local":
            model = st.text_input(
                "Ollama model",
                value=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
                key="ollama_model",
            )
            base_url = st.text_input(
                "Ollama OpenAI-compatible URL",
                value=os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
                key="ollama_base_url",
            )
            api_key = os.getenv("OLLAMA_API_KEY", "ollama")
        else:
            model = st.text_input(
                "OpenAI model",
                value=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
                key="openai_model",
            )
            base_url = os.getenv("OPENAI_BASE_URL")
            api_key = get_secret("OPENAI_API_KEY")

        local_embeddings_offline = st.toggle("Use cached local embeddings", value=True)
        st.caption(f"Chroma DB: `{DEFAULT_DB_DIR.name}`")
        st.caption(f"Dashboard: `{CHART_PATH.name}`")

    try:
        ensure_dashboard_exists()
        sales_context, metrics = get_sales_context(SALES_CSV)
    except Exception as exc:
        st.error(f"Could not load local analytics files: {exc}")
        st.stop()

    render_header(metrics, llm_provider, model)
    render_metric_strip(metrics)
    st.write("")

    dashboard_col, analysis_col = st.columns([1.12, 1], gap="large")

    with dashboard_col:
        st.markdown('<div class="section-label">Trend dashboard</div>', unsafe_allow_html=True)
        st.image(str(CHART_PATH), width="stretch")
        render_largest_drop(metrics)

        with st.expander("Sales data snapshot", expanded=False):
            st.dataframe(metrics["category_summary"], width="stretch", hide_index=True)
            st.dataframe(metrics["top_products"], width="stretch", hide_index=True)

    with analysis_col:
        st.markdown('<div class="section-label">Analyst question</div>', unsafe_allow_html=True)
        query_question = get_query_question()
        typed_question = st.text_input(
            "Analytical question",
            value=query_question,
            placeholder="Why did Electronics revenue drop?",
            key="analytical_question",
            help="Type your question and press Enter. You can also use one of the quick questions below.",
        )
        render_question_links()
        question = typed_question.strip() or query_question.strip()
        submitted = bool(question.strip())

        if llm_provider == "OpenAI API" and not api_key:
            st.info("Set `OPENAI_API_KEY` in your environment or Streamlit secrets to enable streamed LLM answers.")

        if submitted:
            if not question.strip():
                st.warning("Type an analytical question first.")
                st.stop()
            if llm_provider == "OpenAI API" and not api_key:
                st.stop()

            with st.spinner("Searching review evidence in Chroma..."):
                try:
                    review_results = search_review_chunks(
                        question.strip(),
                        top_k=3,
                        offline=local_embeddings_offline,
                    )
                except Exception as exc:
                    st.error(f"Review similarity search failed: {exc}")
                    st.stop()

            prompt = build_context_prompt(question.strip(), sales_context, review_results)

            st.markdown('<div class="section-label">Answer</div>', unsafe_allow_html=True)
            try:
                with st.spinner(f"Generating answer with {model}. Local models can take a moment..."):
                    st.write_stream(stream_llm_response(prompt, model, api_key, base_url))
            except Exception as exc:
                if llm_provider == "Ollama local":
                    st.error(
                        "Local Ollama request failed. Make sure Ollama is running and "
                        f"the `{model}` model is installed with `ollama pull {model}`. "
                        f"Details: {exc}"
                    )
                else:
                    st.error(f"LLM request failed: {exc}")
                st.stop()

            with st.expander("Retrieved review chunks", expanded=True):
                for result in review_results:
                    metadata = result["metadata"]
                    product_name = metadata.get("product_name", "Review")
                    category = metadata.get("category", "Unknown category")
                    rating = metadata.get("rating", "unknown")
                    st.markdown(
                        f"""
                        <div class="review-card">
                            <div class="review-title">{result["rank"]}. {product_name}</div>
                            <div class="review-meta">{category} | rating {rating} | score {result["score"]:.4f}</div>
                            <div class="review-text">{result["review_chunk"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with st.expander("Context prompt", expanded=False):
                st.code(prompt)


if __name__ == "__main__":
    main()
