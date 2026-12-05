import os
import sys
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)

# 1. Tải mô hình embedding (lần đầu tự tải về máy)
model = SentenceTransformer("intfloat/multilingual-e5-small")

docs = [
    "ETLはデータを抽出・変換・格納する処理です。",
    "Talendはデータ連携のためのETLツールです。",
    "AWS Lambdaはサーバーを管理せずにコードを実行できるサービスです。",
    "PostgreSQLはオープンソースのリレーショナルデータベースです。",
    "富士山は日本で一番高い山です。",
    "ラーメンは日本で人気のある麺料理です。",
]

# 2. Kết nối database
conn = psycopg.connect(
    host="localhost", port=5432, dbname="rag", user="rag",
    password=os.environ["POSTGRES_PASSWORD"], autocommit=True,
)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)
conn.execute("DROP TABLE IF EXISTS docs")
conn.execute("CREATE TABLE docs (id serial PRIMARY KEY, content text, embedding vector(384))")

# 3. Biến tài liệu thành vector và lưu
embs = model.encode(["passage: " + d for d in docs], normalize_embeddings=True)
for d, e in zip(docs, embs):
    conn.execute("INSERT INTO docs (content, embedding) VALUES (%s, %s)", (d, e))
print(f"{len(docs)}件を保存しました（ベクトル次元: {len(embs[0])}）")

# 4. Biến câu hỏi thành vector và tìm 3 câu gần nhất
question = sys.argv[1] if len(sys.argv) > 1 else "データを変換するツールは？"
q = model.encode("query: " + question, normalize_embeddings=True)
rows = conn.execute(
    "SELECT content, embedding <=> %s AS distance FROM docs ORDER BY distance LIMIT 3",
    (q,),
).fetchall()

print("質問:", question)
for content, dist in rows:
    print(f"  {dist:.3f}  {content}")