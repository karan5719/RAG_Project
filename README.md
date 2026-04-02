# 🎯 RAG Project: Retrieval-Augmented Generation System

A production-ready **Retrieval-Augmented Generation (RAG)** system with hybrid retrieval, cross-encoder reranking, and citation enforcement. Built with **Llama 3.2**, **ChromaDB**, and **HuggingFace embeddings**.

---

## 📊 System Overview

```
Documents (PDFs) 
    ↓
Phase 1: Ingestion & Indexing (ChromaDB)
    ↓
Phase 2: Hybrid Retrieval + Reranking
    └─→ BM25 (keyword search)
    └─→ Vector similarity (dense embeddings)
    └─→ Cross-encoder reranking
    └─→ Citation verification
    ↓
Phase 3: Evaluation & QA Testing
```

---

## ✨ Features

✅ **Hybrid Retrieval**
- Combines BM25 (sparse) + Vector similarity (dense) search
- Reciprocal Rank Fusion (RRF) for optimal ranking

✅ **Advanced Reranking**
- Cross-encoder model (`ms-marco-MiniLM-L-6-v2`) for relevance scoring
- Improves precision over simple similarity metrics

✅ **Hallucination Prevention**
- Citation support verification before answering
- Configurable overlap thresholds
- Declines low-confidence queries

✅ **Production-Ready Interface**
- Streamlit web app with real-time chat
- Latency breakdown and chunk visualization
- Session state and chat history management

✅ **Comprehensive Evaluation**
- 28 curated Q&A pairs for testing
- Word-overlap and semantic similarity metrics
- Faithfulness and context recall scoring

✅ **Enterprise Monitoring**
- Langfuse integration for LLM observability
- Full tracing of retrieval pipeline
- Docker-based observability stack

---

## 📦 Repository Structure

```
RAG_Project/
├── phase1/                 # Document Ingestion & Indexing
│   ├── config.py          # Configuration (embeddings, LLM, paths)
│   ├── ingest.py          # PDF ingestion and ChromaDB indexing
│   ├── retrieval.py       # Vector store utilities
│   └── semantic_ingest.py # Semantic document processing
│
├── phase2/                # Hybrid Retrieval & Reranking
│   ├── hybrid_retriever.py # BM25 + Vector RRF implementation
│   ├── reranker.py        # Cross-encoder reranking
│   ├── citation_check.py  # Citation verification
│   └── pipeline.py        # Full RAG pipeline
│
├── phase3/                # Evaluation & Testing
│   ├── qa_dataset.py      # 28 Q&A pairs for evaluation
│   ├── evaluate.py        # Word-overlap evaluation
│   └── semantic_evaluate.py # Semantic similarity evaluation
│
├── monitoring/            # Observability Stack
│   ├── tracer.py          # Langfuse integration
│   └── docker-compose.yml # Full monitoring stack
│
├── docs/                  # Document storage
│   ├── GenAI.pdf
│   ├── deep_learning.pdf
│   ├── genai-principles.pdf
│   └── lee_2025_ai_critical_thinking_survey.pdf
│
├── app.py                 # Streamlit production app
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- Ollama (for running Llama 3.2 locally)
- Docker (optional, for monitoring stack)

### 1. Clone Repository
```bash
git clone https://github.com/karan5719/RAG_Project.git
cd RAG_Project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download & Run Ollama
```bash
# Install Ollama from https://ollama.ai
# Pull Llama 3.2
ollama pull llama3.2

# Start Ollama server (runs on http://localhost:11434)
ollama serve
```

### 4. Build Index (One-time)
```bash
cd phase1
python ingest.py
```

This will:
- Load all PDFs from `docs/` folder
- Create embeddings using HuggingFace (`BAAI/bge-base-en-v1.5`)
- Store in ChromaDB at `chroma_db/`

### 5. Run Interactive App
```bash
streamlit run app.py
```

Open browser → `http://localhost:8501`

---

## ⚙️ Configuration

Edit `phase1/config.py` to customize:

```python
EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # HuggingFace embedding model
LLM_MODEL = "llama3.2"                  # Ollama model
OLLAMA_URL = "http://localhost:11434"  # Ollama server URL
CHUNK_SIZE = 600                        # Document chunk size
CHUNK_OVERLAP = 100                     # Overlap between chunks
CHROMA_DIR = "./chroma_db"              # Vector store location
TOP_K = 5                               # Default retrieval k
```

---

## 📊 Evaluation Results

**Test Configuration:** 28 Q&A pairs covering GenAI, LLMs, and deep learning

### Semantic Evaluation (Recommended)
```
Total Questions       : 28
Pass Rate            : 100% ✅
Avg Faithfulness     : 0.7486 (74.9%)
Avg Context Recall   : 0.7486 (74.9%)
```

### Top Performing Questions
- Q11: Contrastive learning (0.8596)
- Q1: Generative AI definition (0.8341)
- Q16: Neural network components (0.8313)

### Documents Indexed
- GenAI.pdf (45 pages)
- deep_learning.pdf (20 pages)
- lee_2025_ai_critical_thinking_survey.pdf (23 pages)
- genai-principles.pdf (12 pages)
- **Total chunks indexed: 194**

---

## 🧪 Testing & Evaluation

### Run Full Evaluation
```bash
cd phase3
python semantic_evaluate.py  # Recommended - semantic similarity
# or
python evaluate.py           # Alternative - word overlap
```

### Test Specific Queries
```bash
cd phase2
python pipeline.py
# Enter query when prompted
```

### Interactive Testing
Use the Streamlit app (`streamlit run app.py`) for hands-on queries.

---

## 📡 Production Monitoring

### Setup Langfuse Stack
```bash
cd monitoring
docker-compose up -d
```

Services available:
- **Langfuse Dashboard:** http://localhost:3000
- **PostgreSQL:** localhost:5432
- **MinIO:** http://localhost:9090

### Run Traced Pipeline
```bash
cd monitoring
python tracer.py
```

This logs all retrieval, reranking, and citation check operations to Langfuse.

---

## 🔧 How It Works

### Phase 1: Ingestion
1. Load PDFs using PyMuPDF
2. Split into chunks (600 tokens, 100 token overlap)
3. Generate embeddings with HuggingFace model
4. Store in ChromaDB with metadata

### Phase 2: Retrieval & Ranking
1. **Hybrid Retrieval:**
   - BM25 search on raw documents
   - Vector similarity search on embeddings
   - Combine with Reciprocal Rank Fusion (RRF)

2. **Reranking:**
   - Score top candidates with cross-encoder
   - Select top-k by relevance

3. **Citation Check:**
   - Verify retrieved chunks contain query keywords
   - Skip answer if overlap < 30%

### Phase 3: Evaluation
- Compare retrieved content with ground truth
- Measure semantic similarity using embeddings
- Report faithfulness and recall metrics

---

## 📈 Key Metrics Explained

| Metric | Definition | Target |
|--------|-----------|--------|
| **Faithfulness** | Cosine similarity between answer and retrieved context | > 0.70 |
| **Context Recall** | How well context covers ground truth | > 0.70 |
| **Pass Rate** | Percentage of queries meeting citation threshold | 100% |
| **Avg Latency** | Time for retrieval + reranking + citation check | < 5s |

---

## 🛠️ Customization

### Add New Documents
```bash
# Place PDFs in docs/ folder
cp /path/to/document.pdf docs/

# Rebuild index
cd phase1
python ingest.py
```

### Adjust Citation Threshold
In `phase2/citation_check.py`:
```python
SUPPORT_THRESHOLD = 0.3  # Change this (0.0-1.0)
```

### Change Embedding Model
In `phase1/config.py`:
```python
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
```

### Switch to OpenAI
Replace Ollama in `phase1/config.py`:
```python
from llama_index.llms.openai import OpenAI
LLM = OpenAI(api_key="sk-...", model="gpt-4")
```

---

## 📝 API Reference

### Hybrid Retrieval
```python
from phase2.hybrid_retriever import hybrid_retrieve

candidates = hybrid_retrieve(
    query="What is generative AI?",
    top_k=10
)
```

### Reranking
```python
from phase2.reranker import rerank

reranked = rerank(
    query="What is generative AI?",
    nodes=candidates,
    top_k=5
)
```

### Citation Check
```python
from phase2.citation_check import check_citation_support

supported, message = check_citation_support(query, reranked)
```

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: llama_index"
```bash
pip install -r requirements.txt
```

### "Connection refused" (Ollama)
```bash
# Make sure Ollama is running
ollama serve
# In another terminal, verify
curl http://localhost:11434
```

### "ChromaDB corrupted"
```bash
# Remove corrupted database
rm -rf chroma_db/

# Rebuild
cd phase1
python ingest.py
```

### Slow queries
- Increase CHUNK_SIZE in config for fewer chunks
- Use GPU-enabled ChromaDB
- Reduce top_k parameter

---

## 📚 Dependencies

| Category | Package | Version |
|----------|---------|---------|
| **LLM & Embeddings** | llama-index, Ollama, HuggingFace | Latest |
| **Vector DB** | ChromaDB | 0.3+ |
| **Retrieval** | rank-bm25, sentence-transformers | Latest |
| **Frontend** | Streamlit | 1.28+ |
| **Monitoring** | Langfuse | Latest |

Full list: See `requirements.txt`

---

## 🎓 Learning Resources

- [LlamaIndex Documentation](https://docs.llamaindex.ai/)
- [ChromaDB Docs](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [Langfuse Observability](https://langfuse.com/)

---

## 📄 License

This project is provided as-is for educational and research purposes.

---

## 👨‍💻 Author

**Himanshu Kumar**  
GitHub: [@karan5719](https://github.com/karan5719)

---

## 🤝 Contributing

Pull requests welcome! Please ensure:
1. Code follows PEP 8 style guide
2. Add docstrings to new functions
3. Update README for major changes

---

## 📞 Support

For issues, questions, or suggestions:
- Open a GitHub issue
- Run diagnostics with `git log` to see commit history
- Check evaluation reports for system health

---

**Last Updated:** April 2, 2026  
**Status:** Production Ready ✅
