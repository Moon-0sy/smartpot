"""Generate text-embedding-3-small embeddings for persona_text, for the
second (embedding-based) input comparison (사용자 확정, 2026-08-25: "둘 다
해볼게" — 구조화 변수 버전 다음 단계).

Cost: ~5,989 rows x ~431 chars avg = ~2.6M chars = roughly 1-1.7M tokens =
about $0.02-0.03 total at $0.02/1M tokens (checked with the user beforehand).

Batches requests (the embeddings endpoint accepts a list of inputs per call)
and checkpoints/resumes like generate_plant_preferences.py's rerank(), since
a prior run got interrupted by network errors at that stage of the project.
"""
import csv
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

IN_PATH = Path("data/outputs/plant_preferences/persona_plant_preferences_final.csv")
OUT_PATH = Path("data/outputs/plant_preferences/persona_embeddings.csv")
MODEL_NAME = "text-embedding-3-small"
BATCH_SIZE = 100

_client = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY가 설정되지 않았습니다 (.env 확인).")
        _client = OpenAI(api_key=api_key)
    return _client


def load_persona_rows() -> list[dict]:
    """Load env_id/persona_text pairs, skipping rows with no persona_text."""
    with open(IN_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [{"env_id": r["env_id"], "persona_text": r["persona_text"]}
            for r in rows if r["persona_text"].strip()]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Call the embeddings API once for a batch of texts, timeout via SDK default."""
    response = _get_client().embeddings.create(model=MODEL_NAME, input=texts, timeout=60)
    return [d.embedding for d in response.data]


def main():
    """Embed all persona_text rows in batches, checkpointing after each batch
    and resuming from OUT_PATH if it already has partial results."""
    rows = load_persona_rows()

    done_ids = set()
    file_exists = OUT_PATH.exists()
    if file_exists:
        with open(OUT_PATH, encoding="utf-8-sig") as f:
            done_ids = {r["env_id"] for r in csv.DictReader(f)}
        print(f"resuming: {len(done_ids)} already embedded", flush=True)

    todo = [r for r in rows if r["env_id"] not in done_ids]
    print(f"{len(todo)} rows to embed ({len(done_ids)} already done)", flush=True)
    if not todo:
        return

    dim = None
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "a" if file_exists else "w", newline="", encoding="utf-8-sig") as f:
        writer = None
        for i in range(0, len(todo), BATCH_SIZE):
            batch = todo[i:i + BATCH_SIZE]
            try:
                vectors = embed_batch([r["persona_text"] for r in batch])
            except Exception as e:
                print(f"[ERROR] batch starting at {i}: {e}", flush=True)
                continue

            if writer is None:
                dim = len(vectors[0])
                fieldnames = ["env_id"] + [f"emb_{j}" for j in range(dim)]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()

            for row, vec in zip(batch, vectors):
                writer.writerow({"env_id": row["env_id"], **{f"emb_{j}": v for j, v in enumerate(vec)}})
            f.flush()
            print(f"[{min(i + BATCH_SIZE, len(todo))}/{len(todo)}] embedded (checkpoint saved)", flush=True)

    print(f"done -> {OUT_PATH}")


if __name__ == "__main__":
    main()
