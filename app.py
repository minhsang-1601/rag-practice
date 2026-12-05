import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
import anthropic
import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv(override=True)
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
embedder = SentenceTransformer("intfloat/multilingual-e5-small")
conn = psycopg.connect(
    host="localhost", port=5432, dbname="rag", user="rag",
    password=os.environ["POSTGRES_PASSWORD"], autocommit=True,
)
register_vector(conn)

app = FastAPI(title="RAG Practice")

SYSTEM_PROMPT = """あなたはJP1マニュアルに詳しいアシスタントです。
必ず「参考資料」の内容だけを根拠に、日本語で簡潔に答えてください。
各ポイントの後に、根拠となる資料番号を [1] のように付けてください。
参考資料に答えがない場合は「資料には記載がありません」と答えてください。"""


class AskRequest(BaseModel):
    question: str
    top_k: int = 5


class Source(BaseModel):
    no: int
    source: str
    page: int
    distance: float
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    input_tokens: int
    output_tokens: int


def search(question: str, top_k: int):
    q = embedder.encode("query: " + question, normalize_embeddings=True)
    return conn.execute(
        "SELECT source, page, content, embedding <=> %s AS d "
        "FROM chunks ORDER BY d LIMIT %s",
        (q, top_k),
    ).fetchall()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    # 1. Retrieval: tìm các đoạn manual gần nhất
    rows = search(req.question, req.top_k)
    context = "\n\n".join(
        f"[{i}] ({s} p.{p})\n{c}" for i, (s, p, c, d) in enumerate(rows, start=1)
    )

    # 2. Generation: Claude trả lời dựa trên các đoạn đó
    msg = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=2000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"参考資料:\n{context}\n\n質問: {req.question}"}],
    )

    sources = [
        Source(no=i, source=s, page=p, distance=round(d, 3), excerpt=c[:120])
        for i, (s, p, c, d) in enumerate(rows, start=1)
    ]
    return AskResponse(
        answer="".join(b.text for b in msg.content if b.type == "text"),
        sources=sources,
        input_tokens=msg.usage.input_tokens,
        output_tokens=msg.usage.output_tokens,
    )