import os
from functools import lru_cache

from dotenv import load_dotenv
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 5
CHROMA_DIR = os.path.join(ROOT_DIR, "chroma_db")
CHROMA_COLLECTION = "rag_docs_semantic"


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to the project .env file or environment."
        )
    return Groq(model=LLM_MODEL, api_key=api_key)


@lru_cache(maxsize=1)
def get_embed_model() -> HuggingFaceEmbedding:
    return HuggingFaceEmbedding(model_name=EMBED_MODEL)
