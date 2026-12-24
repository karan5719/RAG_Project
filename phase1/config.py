import os
import re
from functools import lru_cache

from dotenv import load_dotenv
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.core.node_parser import SentenceSplitter
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(ROOT_DIR, ".env"))

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "openai/gpt-oss-120b"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100
TOP_K = 5
CHROMA_DIR = os.path.join(ROOT_DIR, "chroma_db")
CHROMA_COLLECTION = "rag_docs_semantic"
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [
        sentence.strip()
        for sentence in _SENTENCE_BOUNDARY.split(text.strip())
        if sentence.strip()
    ]


def get_sentence_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> SentenceSplitter:
    return SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        chunking_tokenizer_fn=split_sentences,
    )


def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY")
        except StreamlitSecretNotFoundError:
            api_key = None
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Add it to the project .env file, "
            "environment, or Streamlit secrets."
        )
    return Groq(model=LLM_MODEL, api_key=api_key)


@lru_cache(maxsize=1)
def get_embed_model() -> HuggingFaceEmbedding:
    return HuggingFaceEmbedding(model_name=EMBED_MODEL)
