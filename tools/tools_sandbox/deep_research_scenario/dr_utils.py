import os
import sqlite3
from pathlib import Path

# must be set before transformers is imported; only the tokenizer/config are used, so torch is not needed
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import faiss
import onnxruntime as ort
import numpy as np

from transformers import AutoConfig, AutoTokenizer

_DB_DIR = Path(__file__).resolve().parent.parent / "temp" / "faiss_demo"
_MODEL_DIR = Path(__file__).resolve().parent / "model"


class BgeOnnxEmbeddingFunction:
    """ONNX embedding function for BAAI/bge-* models.

    Model files (tokenizer, config, `onnx/model.onnx`) are loaded from `model/` next to this script.
    BGE uses CLS pooling with L2 normalization.
    """

    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        providers: list[str] | None = None,
        max_length: int = 512,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(_MODEL_DIR, local_files_only=True)
        self.max_length = max_length

        so = ort.SessionOptions()
        self.ort_session = ort.InferenceSession(
            str(_MODEL_DIR / "onnx" / "model.onnx"), so, providers=providers or ["CPUExecutionProvider"]
        )
        self._dim = AutoConfig.from_pretrained(_MODEL_DIR, local_files_only=True).hidden_size

    @property
    def dim(self):
        return self._dim

    def encode_documents(self, documents: list[str]) -> list[np.ndarray]:
        return self._encode(documents)

    def encode_queries(self, queries: list[str]) -> list[np.ndarray]:
        return self._encode([self.QUERY_INSTRUCTION + q for q in queries])

    def _encode(self, texts: list[str]) -> list[np.ndarray]:
        return [self._to_embedding(t) for t in texts]

    def _to_embedding(self, data: str, **_):
        encoded = self.tokenizer(
            data,
            truncation=True,
            max_length=self.max_length,
            return_token_type_ids=True,
            return_tensors="np",
        )
        ort_inputs = {k: encoded[k].astype("int64") for k in ("input_ids", "attention_mask", "token_type_ids")}
        last_hidden_state = self.ort_session.run(None, ort_inputs)[0]
        emb = last_hidden_state[0, 0]
        return emb / np.linalg.norm(emb)


class FaissSqliteClient:
    """In-process vector store: FAISS index for vectors, SQLite for payloads.

    Each collection is stored as `{name}.faiss` + `{name}.sqlite` in `db_dir`.
    FAISS ids match SQLite row ids. Vectors are expected to be L2-normalized,
    so inner product equals cosine similarity (higher is closer).
    """

    def __init__(self, db_dir: Path):
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self._collections: dict[str, tuple[faiss.Index, sqlite3.Connection]] = {}

    def _index_path(self, collection_name: str) -> Path:
        return self.db_dir / f"{collection_name}.faiss"

    def _sqlite_path(self, collection_name: str) -> Path:
        return self.db_dir / f"{collection_name}.sqlite"

    def has_collection(self, collection_name: str) -> bool:
        return self._index_path(collection_name).is_file() and self._sqlite_path(collection_name).is_file()

    def drop_collection(self, collection_name: str):
        loaded = self._collections.pop(collection_name, None)
        if loaded is not None:
            loaded[1].close()
        self._index_path(collection_name).unlink(missing_ok=True)
        self._sqlite_path(collection_name).unlink(missing_ok=True)

    def create_collection(self, collection_name: str, dimension: int, auto_id: bool = True):
        if not auto_id:
            raise ValueError("Only auto_id=True is supported")
        if self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' already exists")

        index = faiss.IndexIDMap(faiss.IndexFlatIP(dimension))
        conn = sqlite3.connect(self._sqlite_path(collection_name))
        conn.execute(
            "CREATE TABLE IF NOT EXISTS chunks ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT, doc_name TEXT)"
        )
        conn.commit()
        faiss.write_index(index, str(self._index_path(collection_name)))
        self._collections[collection_name] = (index, conn)

    def load_collection(self, collection_name: str):
        if collection_name in self._collections:
            return
        if not self.has_collection(collection_name):
            raise ValueError(f"Collection '{collection_name}' does not exist")
        index = faiss.read_index(str(self._index_path(collection_name)))
        conn = sqlite3.connect(self._sqlite_path(collection_name))
        self._collections[collection_name] = (index, conn)

    def insert(self, collection_name: str, data: list[dict]):
        self.load_collection(collection_name)
        index, conn = self._collections[collection_name]
        if not data:
            return

        ids = []
        with conn:
            for row in data:
                cursor = conn.execute(
                    "INSERT INTO chunks (text, doc_name) VALUES (?, ?)",
                    (row.get("text"), row.get("doc_name")),
                )
                ids.append(cursor.lastrowid)

        vectors = np.asarray([row["vector"] for row in data], dtype=np.float32)
        index.add_with_ids(vectors, np.asarray(ids, dtype=np.int64))
        faiss.write_index(index, str(self._index_path(collection_name)))

    def search(
        self,
        collection_name: str,
        data: list[np.ndarray],
        limit: int = 10,
        output_fields: list[str] | None = None,
    ) -> list[list[dict]]:
        self.load_collection(collection_name)
        index, conn = self._collections[collection_name]
        fields = output_fields or []
        for field in fields:
            if field not in ("text", "doc_name"):
                raise ValueError(f"Unknown output field: {field}")

        queries = np.asarray(data, dtype=np.float32)
        distances, ids = index.search(queries, limit)

        results = []
        for query_distances, query_ids in zip(distances, ids):
            hits = []
            for distance, hit_id in zip(query_distances, query_ids):
                if hit_id < 0:
                    continue
                entity = {}
                if fields:
                    row = conn.execute(
                        f"SELECT {', '.join(fields)} FROM chunks WHERE id = ?",
                        (int(hit_id),),
                    ).fetchone()
                    if row is not None:
                        entity = dict(zip(fields, row))
                hits.append({"id": int(hit_id), "distance": float(distance), "entity": entity})
            results.append(hits)
        return results


def create_embedding_fn() -> BgeOnnxEmbeddingFunction:
    return BgeOnnxEmbeddingFunction()


def create_client() -> FaissSqliteClient:
    return FaissSqliteClient(_DB_DIR)
