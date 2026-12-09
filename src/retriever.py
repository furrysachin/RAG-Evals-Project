
import os
import re
import glob

from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

DATA_DIR = "data"
DB_DIR = "chroma_store"


# 1. FASTEMBED WRAPPER
class FastEmbedWrapper:

    def __init__(self):
        self.model = TextEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def embed_documents(self, texts):
        embeddings = self.model.embed(texts)
        return [e.tolist() for e in embeddings]

    def embed_query(self, text):
        embedding = next(self.model.query_embed(text))
        return embedding.tolist()


# 2. LOAD TRANSCRIPTS
def load_transcripts():

    docs = []

    for path in glob.glob(f"{DATA_DIR}/*.vtt"):

        lines = []

        with open(path, "r", encoding="utf-8") as file:
            for line in file:

                line = line.strip()

                if not line or line == "WEBVTT" or "-->" in line:
                    continue

                lines.append(line)

        text = " ".join(lines)

        match = re.search(r"Session[ _]*(\d+)", path)
        session = match.group(1) if match else "unknown"

        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"session": session}
                )
            )

    return docs


# 3. BUILD VECTOR STORE
def load_store():

    embeddings = FastEmbedWrapper()

    if os.path.exists(DB_DIR):
        return Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings
        )

    docs = load_transcripts()

    if not docs:
        raise ValueError("No VTT files found inside data folder.")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    ).split_documents(docs)

    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )


# 4. BUILD RETRIEVER
def build_retriever():

    return load_store().as_retriever(
        search_kwargs={"k": 5}
    )


# 5. TEST
if __name__ == "__main__":

    retriever = build_retriever()

    results = retriever.invoke(
        "what is regression testing?"
    )

    for r in results:
        print(
            f"[Session {r.metadata['session']}] "
            f"{r.page_content[:150]}...\n"
        )
     