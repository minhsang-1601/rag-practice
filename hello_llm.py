from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()

question = "ETLとは何ですか？初心者向けに日本語で3行で説明してください。"
msg = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=300,
    messages=[{"role": "user", "content": question}],
)

print("質問:", question)
print("回答:", msg.content[0].text)
print("使用トークン:", msg.usage.input_tokens, "+", msg.usage.output_tokens)