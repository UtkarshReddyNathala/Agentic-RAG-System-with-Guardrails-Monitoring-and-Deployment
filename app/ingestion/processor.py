import json
import os
import sys
import uuid

# Logfire must be set up before the other imports, so it records logs from every file.
import logfire
from app.config import settings

_logfire_base_url = settings.LOGFIRE_BASE_URL
if not _logfire_base_url and settings.LOGFIRE_TOKEN:
    if settings.LOGFIRE_TOKEN.startswith("pylf_v2_eu_"):
        _logfire_base_url = "https://logfire-eu.pydantic.dev"

if settings.LOGFIRE_TOKEN:
    logfire.configure(
        token=settings.LOGFIRE_TOKEN,
        service_name="enterprise-ingestion-service",
        advanced=logfire.AdvancedOptions(base_url=_logfire_base_url) if _logfire_base_url else None,
    )

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.ingestion.chunking.splitter import split_parent_child
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.services.retrieval import keywords
from app.services.retrieval.embedding import embed_texts, get_embedding_dim

UPLOAD_BATCH_SIZE = 128

# Folder where the parsed and chunked documents are saved as JSON, so you can look at them.
PROCESSED_DATA_DIR = "processed_data"

# Connection to the Qdrant vector database.
qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Saves a document's parents and children as JSON in processed_data/<true or noisy>/."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str):
    """
    Ingests one file:
    read the text → cut into parents and children → save as JSON → turn children into vectors → store in Qdrant.
    """
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. Extract text based on file extension
            ext = filename.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office

                full_text = parse_office(file_path)
            else:
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} — skipping.")
                return

            # 2. Parent-child chunking
            groups = split_parent_child(full_text)
            if not groups:
                return

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "parents": groups,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data → {local_path}")

            # 4. Embed the children and index them with their parent text.
            #    Each point has a dense vector (meaning) and a BM25 vector (keywords).
            with logfire.span("Vectorizing & Indexing"):
                children = []
                for group in groups:
                    parent_id = str(uuid.uuid4())
                    for child in group["children"]:
                        children.append({"text": child, "parent_id": parent_id, "parent_text": group["parent"]})

                embeddings = embed_texts([child["text"] for child in children])
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector={"dense": vector, "bm25": keywords.document_vector(child["text"])},
                        payload={**child, "source": filename, "source_type": source_type},
                    )
                    for child, vector in zip(children, embeddings)
                ]

                for start in range(0, len(points), UPLOAD_BATCH_SIZE):
                    qdrant_client.upsert(
                        collection_name=settings.QDRANT_COLLECTION,
                        points=points[start : start + UPLOAD_BATCH_SIZE],
                    )
                logfire.info(f"Indexed {len(points)} child chunks ({len(groups)} parents) from {filename}.")

        except Exception as e:
            logfire.error(f"Failed to process {filename}: {e}")


def process_directory(dir_path: str, source_type: str):
    """Ingests every file in a folder."""
    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        for filename in files:
            process_file(os.path.join(dir_path, filename), filename, source_type)


def run_universal_ingestion(base_dir: str, explicit_source_type: str = None, wipe: bool = False):
    """
    Ingests all documents in base_dir. Files in true_data are marked "true" (trusted), files in noisy_data "noisy".
    Pass --wipe to delete the Qdrant collection and start again from empty.
    """
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):
        # Wipe collection if requested
        if wipe:
            with logfire.span("Wiping Collection"):
                if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                    qdrant_client.delete_collection(settings.QDRANT_COLLECTION)
                    logfire.info(f"Collection '{settings.QDRANT_COLLECTION}' deleted.")

        # Create the collection. The vector length comes from the embedding model in use.
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
            dim = get_embedding_dim()
            qdrant_client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
            # Index the fields used in filters so filtered searches stay fast.
            for field in ("source_type", "source"):
                qdrant_client.create_payload_index(settings.QDRANT_COLLECTION, field, models.PayloadSchemaType.KEYWORD)
            logfire.info(f"Created collection '{settings.QDRANT_COLLECTION}' (dense {dim}-dim + BM25).")

        # true_data and noisy_data folders get their own label; any other folder is treated as one source.
        subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = "true" if "true" in base_name else "noisy" if "noisy" in base_name else "general"
            logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
            process_directory(base_dir, source_type)
        else:
            for subdir in subdirs:
                source_type = "true" if "true" in subdir.lower() else "noisy" if "noisy" in subdir.lower() else subdir
                process_directory(os.path.join(base_dir, subdir), source_type)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    wipe_requested = "--wipe" in sys.argv
    clean_args = [a for a in sys.argv if a != "--wipe"]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    logfire.info("Ingestion job completed.")
