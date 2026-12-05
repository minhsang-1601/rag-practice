import os
import sys
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)
model = SentenceTransformer("intfloat/multilingual-e5-small")
conn = psycopg.connect(
    host="localhost", port=5432, dbname="rag", user="rag",
    password=os.environ["POSTGRES_PASSWORD"],
)
register_vector(conn)

question = sys.argv[1]
q = model.encode("query: " + question, normalize_embeddings=True)
rows = conn.execute(
    "SELECT source, page, content, embedding <=> %s AS d FROM chunks ORDER BY d LIMIT 3",
    (q,),
).fetchall()

print("質問:", question, "\n")
for source, page, content, d in rows:
    print(f"[{d:.3f}] {source}  p.{page}")
    print("   ", content[:150], "...\n")