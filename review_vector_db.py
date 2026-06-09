from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Literal

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = PROJECT_DIR / "customer_reviews.csv"
DEFAULT_DB_DIR = PROJECT_DIR / "chroma_review_db"
DEFAULT_COLLECTION_NAME = "customer_reviews"
DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = PROJECT_DIR / ".cache"
HF_CACHE_DIR = CACHE_DIR / "huggingface"

HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(HF_CACHE_DIR / "sentence_transformers"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

EmbeddingProvider = Literal["local", "openai"]


def clean_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_review_text_column(columns: list[str]) -> str:
    normalized_columns = {column.strip().lower(): column for column in columns}
    candidates = ["review_text", "review text", "reviewtext"]

    for candidate in candidates:
        if candidate in normalized_columns:
            return normalized_columns[candidate]

    raise ValueError(
        "Could not find a review text column. Expected one like 'Review_Text' or 'review_text'."
    )


def get_embedding_model(
    provider: EmbeddingProvider = "local",
    local_model_name: str = DEFAULT_LOCAL_MODEL,
    offline: bool = False,
):
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY must be set when using provider='openai'.")

        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")

    from langchain_huggingface import HuggingFaceEmbeddings

    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    return HuggingFaceEmbeddings(
        model_name=local_model_name,
        cache_folder=str(HF_CACHE_DIR / "sentence_transformers"),
        model_kwargs={"device": "cpu", "local_files_only": offline},
        encode_kwargs={"normalize_embeddings": True},
        show_progress=False,
    )


def load_review_documents(csv_path: Path = DEFAULT_CSV_PATH):
    from langchain_core.documents import Document
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    reviews = pd.read_csv(csv_path)
    review_text_column = find_review_text_column(list(reviews.columns))

    metadata_columns = [
        column
        for column in [
            "review_id",
            "order_id",
            "customer_id",
            "product_id",
            "product_name",
            "category",
            "review_date",
            "rating",
            "verified_purchase",
        ]
        if column in reviews.columns
    ]

    documents = []
    for row_index, row in reviews.iterrows():
        review_text = clean_text(row[review_text_column])
        if not review_text:
            continue

        metadata = {"source_row": int(row_index), "source_file": csv_path.name}
        for column in metadata_columns:
            value = row[column]
            if not pd.isna(value):
                metadata[column] = value.item() if hasattr(value, "item") else value

        context_bits = [
            f"{metadata.get('category', 'Unknown category')} review",
            f"for {metadata['product_name']}" if "product_name" in metadata else "",
            f"rated {metadata['rating']}/5" if "rating" in metadata else "",
        ]
        context = " ".join(bit for bit in context_bits if bit)

        documents.append(
            Document(
                page_content=clean_text(f"{context}. {review_text}"),
                metadata=metadata,
            )
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=350,
        chunk_overlap=60,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.page_content = clean_text(chunk.page_content)
        chunk.metadata["chunk_id"] = index

    return [chunk for chunk in chunks if chunk.page_content]


def build_vector_db(
    csv_path: Path = DEFAULT_CSV_PATH,
    db_dir: Path = DEFAULT_DB_DIR,
    provider: EmbeddingProvider = "local",
    collection_name: str = DEFAULT_COLLECTION_NAME,
    local_model_name: str = DEFAULT_LOCAL_MODEL,
    recreate_collection: bool = True,
    offline: bool = False,
):
    from langchain_chroma import Chroma

    chunks = load_review_documents(csv_path)
    embeddings = get_embedding_model(
        provider=provider,
        local_model_name=local_model_name,
        offline=offline,
    )

    vector_db = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(db_dir),
    )
    if recreate_collection:
        try:
            vector_db.delete_collection()
        except Exception:
            pass
        vector_db = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=str(db_dir),
        )

    if chunks:
        ids = [
            f"{chunk.metadata.get('review_id', 'review')}-{chunk.metadata['chunk_id']}"
            for chunk in chunks
        ]
        vector_db.add_documents(chunks, ids=ids)

    return vector_db


def query_reviews(
    query: str,
    db_dir: Path = DEFAULT_DB_DIR,
    provider: EmbeddingProvider = "local",
    collection_name: str = DEFAULT_COLLECTION_NAME,
    local_model_name: str = DEFAULT_LOCAL_MODEL,
    top_k: int = 3,
    offline: bool = False,
) -> list[dict[str, object]]:
    from langchain_chroma import Chroma

    embeddings = get_embedding_model(
        provider=provider,
        local_model_name=local_model_name,
        offline=offline,
    )
    vector_db = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(db_dir),
    )

    results = vector_db.similarity_search_with_score(query, k=max(top_k * 50, 50))

    unique_results = []
    seen_chunks = set()
    for document, score in results:
        if document.page_content in seen_chunks:
            continue

        seen_chunks.add(document.page_content)
        unique_results.append(
            {
                "rank": len(unique_results) + 1,
                "score": score,
                "review_chunk": document.page_content,
                "metadata": document.metadata,
            }
        )

        if len(unique_results) == top_k:
            break

    return unique_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and query a local ChromaDB index for customer review chunks."
    )
    parser.add_argument(
        "--provider",
        choices=["local", "openai"],
        default="local",
        help="Embedding provider. Local uses a Hugging Face sentence-transformer model.",
    )
    parser.add_argument(
        "--local-model",
        default=DEFAULT_LOCAL_MODEL,
        help="Local Hugging Face embedding model name.",
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing collection instead of recreating it.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Load the local embedding model from cache only.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("ingest", help="Read customer_reviews.csv and build the Chroma DB.")

    query_parser = subparsers.add_parser("query", help="Query the local Chroma DB.")
    query_parser.add_argument("text", help="Search text.")
    query_parser.add_argument("--top-k", type=int, default=3)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.command == "ingest":
        vector_db = build_vector_db(
            csv_path=args.csv,
            db_dir=args.db_dir,
            provider=args.provider,
            collection_name=args.collection,
            local_model_name=args.local_model,
            recreate_collection=not args.append,
            offline=args.offline,
        )
        count = vector_db._collection.count()
        print(f"Saved {count:,} review chunks to {args.db_dir}")
        return

    results = query_reviews(
        args.text,
        db_dir=args.db_dir,
        provider=args.provider,
        collection_name=args.collection,
        local_model_name=args.local_model,
        top_k=args.top_k,
        offline=args.offline,
    )

    for result in results:
        metadata = result["metadata"]
        label = metadata.get("product_name") or metadata.get("category") or "Review"
        print(f"\n#{result['rank']} score={result['score']:.4f} {label}")
        print(result["review_chunk"])


if __name__ == "__main__":
    main()
