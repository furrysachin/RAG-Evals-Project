
import os
import glob
import json
import random
import asyncio

from dotenv import load_dotenv
from deepeval.synthesizer import Synthesizer
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


# 1. CUSTOM GROQ MODEL FOR DEEPEVAL
class GroqDeepEvalModel(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            api_key=os.getenv("GROQ_API_KEY")
        )

        # Only one request at a time
        self.semaphore = asyncio.Semaphore(1)

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return response.content

    async def a_generate(self, prompt: str) -> str:

        async with self.semaphore:

            for attempt in range(5):

                try:
                    response = await self.model.ainvoke(prompt)

                    # Gap between requests
                    await asyncio.sleep(6)

                    return response.content

                except Exception as error:

                    status_code = getattr(error, "status_code", None)

                    if status_code == 429 and attempt < 4:
                        wait_time = 10 * (attempt + 1)

                        print(
                            f"\nRate limit reached. "
                            f"Retrying in {wait_time} seconds..."
                        )

                        await asyncio.sleep(wait_time)

                    else:
                        raise

        raise RuntimeError("Groq request failed after retries.")

    def get_model_name(self):
        return "Groq GPT OSS 120B"


# 2. LOAD AND CHUNK TRANSCRIPTS
def load_chunks():

    texts = []

    for path in glob.glob("data/*.vtt"):

        with open(path, "r", encoding="utf-8") as file:

            lines = [
                line.strip()
                for line in file
                if line.strip()
                and line.strip() != "WEBVTT"
                and "-->" not in line
            ]

        text = " ".join(lines)

        if text:
            texts.append(text)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    return splitter.split_text("\n\n".join(texts))


# 3. GENERATE GOLDENS
if __name__ == "__main__":

    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY missing in .env file")

    chunks = load_chunks()

    if not chunks:
        raise ValueError("No transcript chunks found in data folder.")

    # Start with 3 for testing.
    # After success, change 3 to 15.
    sample = random.sample(
        chunks,
        min(20, len(chunks))
    )

    contexts = [[chunk] for chunk in sample]

    groq_model = GroqDeepEvalModel()

    synthesizer = Synthesizer(
        model=groq_model
    )

    goldens = synthesizer.generate_goldens_from_contexts(
        contexts=contexts,
        include_expected_output=True,
        max_goldens_per_context=1
    )

    # 4. CONVERT TO JSON
    rows = []

    for i, golden in enumerate(goldens, 1):

        rows.append({
            "id": f"g{i:03d}",
            "query": golden.input,
            "ideal_answer": golden.expected_output,
            "source": "TODO-verify"
        })

    os.makedirs("goldens", exist_ok=True)

    output_path = "goldens/retriever_deepeval_goldens.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            rows,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nGenerated {len(rows)} draft goldens.")
    print(f"Saved to: {output_path}")
    print("Review every golden before using it for evaluation.")

