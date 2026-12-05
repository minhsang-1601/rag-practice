import os
import glob
from dotenv import load_dotenv
import pymupdf as fitz  # PyMuPDF
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)
CHUNK_SIZE = 400   # số ký tự mỗi đoạn
OVERLAP = 80       # phần chồng lên đoạn trước, để không cắt mất ý


def split_text(text):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + CHUNK_SIZE])
        start += CHUNK_SIZE - OVERLAP
    return chunks


model = SentenceTransformer("intfloat/multilingual-e5-small")
conn = psycopg.connect(
    host="localhost", port=5432, dbname="rag", user="rag",
    password=os.environ["POSTGRES_PASSWORD"], autocommit=True,
)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)
conn.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id serial PRIMARY KEY,
        source text, page int, content text,
        embedding vector(384)
    )
""")

for path in sorted(glob.glob("data/*.pdf")):
    name = os.path.basename(path)
    conn.execute("DELETE FROM chunks WHERE source = %s", (name,))  # nạp lại thì xoá bản cũ
    doc = fitz.open(path)
    records = []
    for page_no, page in enumerate(doc, start=1):
        for chunk in split_text(page.get_text()):
            if len(chunk) > 30:  # bỏ đoạn quá ngắn (số trang, tiêu đề lẻ)
                records.append((name, page_no, chunk))
    print(f"{name}: {doc.page_count}ページ → {len(records)}チャンク")

    embs = model.encode(
        ["passage: " + r[2] for r in records],
        normalize_embeddings=True, batch_size=32, show_progress_bar=True,
    )
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO chunks (source, page, content, embedding) VALUES (%s, %s, %s, %s)",
            [(s, p, c, e) for (s, p, c), e in zip(records, embs)],
        )

total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
print("合計:", total, "チャンク")