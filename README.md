# Regulatory Document Research Agent 2

Question answering over regulatory and compliance documents, built in two stages so the
improvement is measurable:

| | Stage 1: LangChain baseline | Stage 2: LangGraph agent |
|---|---|---|
| Retrieval | top-3 chunks from Chroma | top-3 chunks from Chroma |
| Checks | none | grades each chunk for relevance, then grades the answer for grounding and for answering the question |
| When local docs miss | answers anyway | falls back to Tavily web search |
| When the answer is bad | returned as is | regenerates, or rewrites the query and retrieves again (max 2 retries) |
| Models | local, via Ollama | local, via Ollama |

## How the agent works

```
retrieve (k=3) -> grade_documents --relevant--> generate -> grade_generation --ok--> END
                         |                         ^              |
                         +--none relevant--> web_search           +--hallucinated--> generate again
                                              (Tavily)            +--off-target----> rewrite_query -> retrieve
                                                                  +--retries used--> END, answer flagged
```

Graders use the same local model in JSON mode and return `{"score": "yes" | "no"}`.

## Setup

```bash
# 1. Local models
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 2. Python deps
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Optional: web fallback
cp .env.example .env    # then add TAVILY_API_KEY
```

## Use

```bash
# put PDFs / .txt / .md in data/ (a small fictional sample is included), then index them
python -m regrag.ingest --reset

python -m regrag.cli "Within how many hours must a breach be reported?" --mode baseline
python -m regrag.cli "Within how many hours must a breach be reported?" --mode agent
```

The agent prints the path it took, e.g.
`retrieve -> grade_documents(3 kept) -> generate -> grade_generation:ok`.

Compare both stages on a question set (writes `eval/results.md`):

```bash
python -m eval.compare
```

## Tests

The graph's routing is tested offline with faked model calls (no Ollama needed):

```bash
pytest -q
```

## Layout

```
regrag/
  config.py        settings (models, TOP_K=3, retries), overridable via .env
  store.py         loading, chunking, Chroma vector store
  ingest.py        builds the index
  prompts.py       answer, grader and rewrite prompts
  baseline/chain.py   Stage 1 LCEL pipeline
  agent/components.py the agent's building blocks (Ollama, Chroma, Tavily)
  agent/graph.py      Stage 2 LangGraph state machine
  cli.py           command line
eval/              baseline-vs-agent comparison
tests/             offline routing tests
data/              your documents
```
