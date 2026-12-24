# RAGX

RAGX is a local document question-answering app built with Streamlit. Add your
own files, ask questions across them, and inspect the excerpts cited in each
answer.

## Features

- Upload PDF, Markdown (`.md` or `.markdown`), TXT, and DOCX files.
- Search uploaded files together with the optional starter collection.
- Combine BM25 keyword search and Chroma vector search with reciprocal-rank
  fusion, then rerank results with a MiniLM cross-encoder.
- Generate answers with Groq and BGE embeddings; check citation references
  before displaying an answer.
- Review source excerpts and page or section labels, manage uploaded files,
  and revisit local chat history.
- View retrieval, reranking, and total response time.

## Important: local, shared workspace

RAGX has no sign-in or user separation. Everyone who can access the app shares
the same uploaded documents and chat history. Run it on your own machine using
`127.0.0.1`; do not expose it to a network or the public internet without
adding authentication and access controls.

Uploaded document excerpts used to answer a question are sent to Groq for
generation. Configure your own API key and do not upload material you are not
authorized to send to that service.

## Requirements

- Python and the packages listed in `requirements.txt`
- A Groq API key
- Internet access on first run to download the embedding and reranking models

Use the same Python installation for installing dependencies and running
Streamlit. For example:

```bash
python -m pip install -r requirements.txt
```

Create a `.env` file in the repository root containing your key:

```dotenv
GROQ_API_KEY=your-groq-api-key
```

Alternatively, set `GROQ_API_KEY` in the environment before starting the app.
Do not commit `.env`; it is ignored by Git.

For Streamlit Community Cloud, add `GROQ_API_KEY` in the app's **Settings >
Secrets**. Keep the key out of the repository.

## Run the app

From the repository root:

```bash
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [http://localhost:8501](http://localhost:8501). No sign-in is required.

## Use your documents

1. Use the sidebar uploader to select one or more PDF, Markdown, TXT, or DOCX
   files.
2. Select **Add to library** and wait for each file to show **Ready**.
3. Ask a specific question in the chat. Answers include citations to retrieved
   excerpts; open the source panel to inspect them.
4. Remove a file from the sidebar when it is no longer needed.

Uploaded PDF citations include page numbers. Markdown and DOCX citations
include section headings when available. The optional starter-PDF ingestion
currently does not preserve page numbers. Scanned PDFs without an embedded
text layer may not produce searchable text; OCR is not currently included.

If a generated answer does not contain valid source references, RAGX retries
generation once with citation-specific instructions. If the retrieved
excerpts still do not support an answer, the app declines rather than
presenting an uncited response.

## Optional starter documents

The PDFs in `docs/` can be indexed as a shared starter collection. This is
optional; uploaded files can be used without building it.

From the repository root, run:

```bash
cd phase1
python ingest.py
cd ..
```

This rebuilds the starter collection in `chroma_db/` using
`BAAI/bge-base-en-v1.5`. Rebuilding replaces the existing starter collection;
it does not replace the uploaded-file collection.

If a deployment starts without a prebuilt starter index, RAGX builds it from
the PDFs in `docs/` on the first question. The first query can take longer
while the collection is created. Sentence-aware chunking uses a local
tokenizer and does not require downloading NLTK corpus data.

## Pipeline phases

The repository separates document preparation, question answering, and
evaluation. The Streamlit app uses Phases 1 and 2; Phase 3 is run separately.

### Phase 1: prepare and index documents

**Purpose:** turn source files into searchable chunks and persist their
embeddings.

There are two ingestion paths:

1. **Starter PDFs:** `phase1/ingest.py` reads PDFs from `docs/` with PyMuPDF,
   combines each PDF's extracted text, splits it into overlapping chunks,
   embeds the chunks with `BAAI/bge-base-en-v1.5`, and stores them in the
   `rag_docs_semantic` Chroma collection. Run the standard ingestion from the
   repository root:

   ```bash
   cd phase1
   python ingest.py
   cd ..
   ```

   This path does not preserve page numbers.
2. **Uploaded files:** the Streamlit app calls `phase1/user_library.py`.
   PDFs are parsed page-by-page; Markdown and DOCX sections retain headings;
   TXT files are read as UTF-8. The content is chunked, embedded, and stored
   in the local workspace's own Chroma collection. The original file and
   document manifest are stored under `user_data/`. A document becomes
   searchable after indexing finishes and its status is **Ready**.

Both paths use the chunk-size and overlap settings in `phase1/config.py`.
`phase1/semantic_ingest.py` is an alternative, experimental semantic-splitting
path for the starter PDFs. It writes to the same starter collection, replacing
that collection when run; use it only when you intend to rebuild the starter
index with semantic chunk boundaries. Run it from `phase1/` with
`python semantic_ingest.py`.

**Output:** persistent Chroma collections in `chroma_db/`, plus uploaded
originals and a manifest in `user_data/`.

### Phase 2: retrieve, rank, and answer

**Purpose:** find relevant passages for a question, select the best evidence,
and produce a cited answer.

For each chat question, `app.py` runs the following pipeline:

1. **Search collections:** query the starter collection and, when present,
   the local workspace collection. Each search combines dense vector search
   with BM25 keyword search.
2. **Fuse rankings:** combine the independent rankings with reciprocal-rank
   fusion in `phase2/hybrid_retriever.py`.
3. **Rerank candidates:** score candidate passages with the
   `cross-encoder/ms-marco-MiniLM-L-6-v2` model in `phase2/reranker.py`.
   Uploaded section headings are included to help match short questions to
   the right section.
4. **Check evidence:** `phase2/citation_check.py` compares the question with
   the retrieved text and available section heading. If evidence is too weak,
   RAGX declines before generating an answer.
5. **Generate and validate:** `phase2/generation.py` sends the question and
   selected excerpts to the configured Groq model. The prompt requests
   numbered citations. The app checks that the response contains valid
   references to retrieved excerpts and retries once if citation validation
   fails.
6. **Show the result:** display the answer, source excerpts, page or section
   labels, and retrieval/reranking/total latency. Conversation messages and
   answer metadata are saved locally.

The command-line `phase2/pipeline.py` runs the same retrieval, reranking, and
citation-aware answer flow against the starter collection. The Streamlit app
additionally searches uploaded documents.

To run the interactive pipeline from the repository root:

```bash
python phase2/pipeline.py
```

For the document-upload interface, run the Streamlit command in [Run the app](#run-the-app).

### Phase 3: evaluate retrieval

**Purpose:** compare retrieved context with a fixed set of question/reference
answer pairs. The scripts in `phase3/` need a built starter index and run
separately from the app.

- `phase3/qa_dataset.py` contains the evaluation questions and reference
  answers.
- `phase3/evaluate.py` reports a word-overlap faithfulness proxy.
- `phase3/semantic_evaluate.py` compares reference answers and retrieved
  contexts with BGE embedding cosine similarity.

These scripts evaluate retrieval against references; they do not call Groq to
generate answers or verify the truth of generated responses. Treat the scores
as experimental diagnostics, not production quality guarantees.

Run either evaluation from the repository root after building the starter
index:

```bash
python phase3/evaluate.py
python phase3/semantic_evaluate.py
```

Run the scripts separately; the semantic evaluation loads the BGE model.

### Optional monitoring

`monitoring/tracer.py` is a separate Langfuse tracing prototype for retrieval,
reranking, and evidence checks. It is not called by the Streamlit app and
requires its own Langfuse setup. It records query and retrieved-chunk previews
to the configured Langfuse service, so use it only with data you are permitted
to send there.

## Storage

RAGX stores local data in:

- `user_data/` — uploaded originals, the document manifest, and SQLite chat
  history.
- `chroma_db/` — vector collections for the starter documents and uploads.

These directories are ignored by Git. Back them up securely if you need to
keep the data. Removing an uploaded file deletes its original and indexed
chunks; its prior conversation messages remain in chat history.

## Configuration

Default model and indexing settings are in `phase1/config.py`:

| Setting | Default |
| --- | --- |
| Groq model | `openai/gpt-oss-120b` |
| Embedding model | `BAAI/bge-base-en-v1.5` |
| Chunk size | 600 |
| Chunk overlap | 100 |
| Default sources per answer | 5 |

The Groq API key is read from `GROQ_API_KEY`. Do not put API keys in Python
source files or commit them to the repository.

## Project layout

```text
app.py                         Streamlit UI and chat workflow
phase1/
  config.py                    Models, paths, and chunk settings
  ingest.py                    Build the starter PDF collection
  retrieval.py                 Vector retrieval helpers
  semantic_ingest.py           Semantic ingestion utilities
  user_library.py              Upload parsing, local storage, and chat history
phase2/
  hybrid_retriever.py          BM25 + vector retrieval and rank fusion
  reranker.py                  MiniLM cross-encoder reranking
  citation_check.py            Retrieval support and answer citation checks
  generation.py                Groq answer generation and citation retry
  pipeline.py                  Command-line starter-index pipeline
phase3/                         Prototype evaluation scripts and QA data
monitoring/                     Optional Langfuse/Docker prototype
docs/                           Starter PDFs
tests/                          Focused application tests
requirements.txt                Python dependencies
```

## Tests

Install `pytest` if it is not already available, then run the tests from the
repository root:

```bash
python -m pip install pytest
python -m pytest -q
```

The scripts in `phase3/` are experimental evaluation utilities and require a
built starter index. Their reported scores should not be treated as production
quality guarantees.

## Troubleshooting

**`ModuleNotFoundError: streamlit`**

Install and run Streamlit with the same interpreter:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

**`GROQ_API_KEY is not set`**

Check that the key is in the repository-root `.env` file or exported in the
environment used to start Streamlit. Restart the app after changing it.

**A document is not searchable**

Check that its status is **Ready**, that the file contains extractable text,
and that you are asking about a topic in the document. Scanned PDFs need OCR,
which is not currently supported.

**ChromaDB reports a compatibility or migration error**

The project requires `chromadb>=1.5.9`. Back up `chroma_db/` before attempting
database repair or rebuilding an index; deleting that directory removes the
local vector data.

## Optional monitoring

The `monitoring/` directory contains a separate Langfuse/Docker prototype. It
is not required to run the Streamlit app. See its files for the additional
services and environment configuration it needs.
