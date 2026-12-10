"""Shared FreeModel configuration for generation and DeepEval judges."""
import os
from dotenv import load_dotenv
from deepeval.models import LiteLLMModel

load_dotenv()

FREEMODEL_BASE_URL = os.getenv("FREEMODEL_BASE_URL", "https://freemodel.in/v1")
FREEMODEL_API_KEY = os.getenv("FREEMODEL_API_KEY")
JUDGE_MODEL_ID = os.getenv("FREEMODEL_JUDGE_MODEL", "claude-haiku-5.5")
GENERATOR_MODEL_ID = os.getenv("FREEMODEL_GENERATOR_MODEL", "gpt-6.2-astra")

if not FREEMODEL_API_KEY:
    raise RuntimeError("FREEMODEL_API_KEY is missing. Add it to your project-root .env file.")

judge_llm = LiteLLMModel(
    model=f"openai/{JUDGE_MODEL_ID}",
    api_key=FREEMODEL_API_KEY,
    base_url=FREEMODEL_BASE_URL,
    temperature=0.0,
)
