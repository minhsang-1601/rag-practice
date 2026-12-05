import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
import anthropic

load_dotenv(override=True)
client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
app = FastAPI(title="RAG Practice")


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    input_tokens: int
    output_tokens: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    msg = client.messages.create(
        model="claude-haiku-5-5",
        max_tokens=500,
        messages=[{"role": "user", "content": req.question}],
    )
    return AskResponse(
        answer=msg.content[0].text,
        input_tokens=msg.usage.input_tokens,
        output_tokens=msg.usage.output_tokens,
    )