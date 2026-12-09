
import os
from dotenv import load_dotenv
from anthropic import Anthropic

from deepeval.models import DeepEvalBaseLLM

load_dotenv()

COARENA_API_KEY = os.getenv("COARENA_API_KEY")
COARENA_MODEL = os.getenv("COARENA_MODEL")

if not COARENA_API_KEY:
    raise ValueError("COARENA_API_KEY missing in .env")

if not COARENA_MODEL:
    raise ValueError("COARENA_MODEL missing in .env")


class CoarenaJudge(DeepEvalBaseLLM):

    def __init__(self, model: str):
        self.model = model
        self.client = Anthropic(
            base_url="https://coarena.ai/api",
            api_key=COARENA_API_KEY,
        )

    def load_model(self):
        return self.client

    def generate(self, prompt: str) -> str:

        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        return "".join(
            block.text
            for block in response.content
            if block.type == "text"
        )

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return f"Coarena-{self.model}"


# DeepEval-compatible Judge instance
judge_llm = CoarenaJudge(model=COARENA_MODEL)
