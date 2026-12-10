"""Generate draft DeepEval goldens using the configured FreeModel endpoint.

Run from the repository root:
    uv run python -m goldens.generate_goldens --count 3

Generation makes paid/limited API calls. Start with a small count and review
all generated examples before using them as evaluation ground truth.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from dotenv import load_dotenv
from deepeval.models import DeepEvalBaseLLM
from deepeval.synthesizer import Synthesizer
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from evals.Judge import (
    FREEMODEL_API_KEY,
    FREEMODEL_BASE_URL,
    GENERATOR_MODEL_ID,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_PATH = ROOT / "goldens" / "retriever_deepeval_goldens.json"


class FreeModelDeepEvalModel(DeepEvalBaseLLM):
    """Adapt the OpenAI-compatible FreeModel endpoint to DeepEval."""

    def __init__(self) -> None:
        if not FREEMODEL_API_KEY:
            raise RuntimeError("FREEMODEL_API_KEY is missing from the project-root .env.")
        self.model = ChatOpenAI(
            model=GENERATOR_MODEL_ID,
            api_key=FREEMODEL_API_KEY,
            base_url=FREEMODEL_BASE_URL,
            temperature=0,
            max_retries=2,
            timeout=90,
        )
        self._semaphore = asyncio.Semaphore(1)

    def load_model(self):
        return self.model

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.model.invoke(prompt)
        return str(response.content)

    async def a_generate(self, prompt: str, **kwargs) -> str:
        async with self._semaphore:
            response = await self.model.ainvoke(prompt)
            return str(response.content)

    def get_model_name(self) -> str:
        return f"FreeModel - {GENERATOR_MODEL_ID}"


def load_chunks() -> list[str]:
    files = sorted(DATA_DIR.glob("*.vtt"))
    if not files:
        raise FileNotFoundError(f"No .vtt transcript files found in {DATA_DIR}")

    texts: list[str] = []
    for path in files:
        lines = []
        with path.open("r", encoding="utf-8-sig") as file:
            for raw_line in file:
                line = raw_line.strip()
                if not line or line == "WEBVTT" or "-->" in line:
                    continue
                # Skip WebVTT cue identifiers, which are not transcript text.
                if line.isdigit():
                    continue
                lines.append(line)
        if lines:
            texts.append(" ".join(lines))

    if not texts:
        raise ValueError("Transcript files were found, but no transcript text was extracted.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_text("\n\n".join(texts))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate draft golden test cases.")
    parser.add_argument("--count", type=int, default=3, help="Maximum number of chunks to sample (default: 3).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling.")
    return parser.parse_args()


def main() -> None:
    load_dotenv(ROOT / ".env")
    args = parse_args()
    if args.count < 1:
        raise ValueError("--count must be at least 1.")

    chunks = load_chunks()
    rng = random.Random(args.seed)
    sample = rng.sample(chunks, k=min(args.count, len(chunks)))
    contexts = [[chunk] for chunk in sample]

    print(f"Generating at most {len(contexts)} draft goldens with {GENERATOR_MODEL_ID}.")
    print("This makes external model calls; use --count 1 for a minimal smoke test.")

    synthesizer = Synthesizer(model=FreeModelDeepEvalModel())
    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=True,
        max_goldens_per_context=1,
    )

    rows = []
    for index, golden in enumerate(goldens, start=1):
        rows.append({
            "id": f"g{index:03d}",
            "query": golden.input,
            "ideal_answer": golden.expected_output,
            "source": "TODO-verify",
        })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Generated {len(rows)} draft goldens: {OUTPUT_PATH}")
    print("Review and correct every query/answer before using this file in evaluation.")


if __name__ == "__main__":
    main()
