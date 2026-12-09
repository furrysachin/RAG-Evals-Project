
import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()

client = Anthropic(
    base_url="https://coarena.ai/api",
    api_key=os.getenv("COARENA_API_KEY")
)

MODEL = os.getenv("COARENA_MODEL", "gemini-3-8-flash")


def judge_llm(prompt: str) -> str:

    message = client.messages.create(
        model=MODEL,
        max_tokens=2048,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return "".join(
        block.text
        for block in message.content
        if block.type == "text"
    )
