
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

completion = client.chat.completions.create(
    model="nvidia/nemotron-3-ultra-550b-a55b",
    messages=[
        {
            "role": "user",
            "content": """
            What is the full form of LLM?

            Explain:
            1. What is a Large Language Model?
            2. How does it work?
            3. What is tokenization?
            4. What are transformers?
            5. Give one real-world example.
            """
        }
    ],
    temperature=0.7,
    top_p=0.95,
    max_tokens=2048,
    extra_body={
        "chat_template_kwargs": {
            "enable_thinking": True
        }
    },
    stream=True
)

print("NVIDIA Nemotron Response:\n")

for chunk in completion:
    if not chunk.choices:
        continue

    delta = chunk.choices[0].delta

    reasoning = getattr(delta, "reasoning_content", None)

    if reasoning:
        print(reasoning, end="", flush=True)

    if delta.content is not None:
        print(delta.content, end="", flush=True)

print("\n\nGeneration completed.")
