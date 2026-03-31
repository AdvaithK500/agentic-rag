"""
server.py — REST API for the Agentic RAG pipeline.

Endpoints:
  POST /ingest          Upload documents to the knowledge base
  POST /query           Query the RAG pipeline
  GET  /stats           Knowledge base statistics
  POST /security/check  Check a text for prompt injection
  DELETE /reset         Clear the knowledge base

Usage:
  pip install flask
  python api/server.py
  curl -X POST http://localhost:5000/query -H "Content-Type: application/json" \
       -d '{"query": "What is BM25?"}'
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, request, jsonify
import time

from rag.document_store import Document
from rag.retriever       import RAGRetriever
from rag.security        import InjectionDetector
from rag.agent           import RAGAgent

app       = Flask(__name__)
retriever = RAGRetriever(chunk_strategy="paragraph", top_k=5)
detector  = InjectionDetector()
agent     = RAGAgent(retriever=retriever, llm_fn=None)   # attach LLM in production


@app.route("/ingest", methods=["POST"])
def ingest():
    """
    POST /ingest
    Body: { "documents": [{"content": "...", "metadata": {...}}, ...] }
    """
    data = request.get_json(silent=True) or {}
    docs_raw = data.get("documents", [])
    if not docs_raw:
        return jsonify({"error": "No documents provided"}), 400

    docs = [Document(content=d["content"],
                     metadata=d.get("metadata", {}))
            for d in docs_raw if d.get("content")]

    before = retriever.stats["chunks"]
    retriever.ingest(docs)
    after  = retriever.stats["chunks"]

    return jsonify({
        "ingested":      len(docs),
        "chunks_added":  after - before,
        "total_chunks":  after,
    })


@app.route("/query", methods=["POST"])
def query():
    """
    POST /query
    Body: { "query": "...", "top_k": 5 }
    """
    data  = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    top_k = int(data.get("top_k", 5))

    if not query:
        return jsonify({"error": "Query is required"}), 400

    t0     = time.time()
    result = agent.chat(query)
    latency_ms = (time.time() - t0) * 1000

    return jsonify({
        "answer":      result["answer"],
        "latency_ms":  round(latency_ms, 1),
        "steps":       result["steps"],
        "retrieved":   result["retrieved"],
        "security": {
            "risk_score":   round(result["security"].risk_score, 3),
            "is_injection": result["security"].is_injection,
            "blocked":      result["security"].risk_score >= 0.75,
        },
    })


@app.route("/stats", methods=["GET"])
def stats():
    return jsonify({
        **retriever.stats,
        "agent_tool_calls":  agent.state.tool_calls,
        "agent_blocked":     agent.state.blocked,
    })


@app.route("/security/check", methods=["POST"])
def security_check():
    """
    POST /security/check
    Body: { "text": "...", "source": "query" }
    Check a piece of text for prompt injection without querying the RAG.
    """
    data   = request.get_json(silent=True) or {}
    text   = data.get("text", "")
    source = data.get("source", "query")
    result = detector.check(text, source=source)
    return jsonify({
        "is_injection":     result.is_injection,
        "risk_score":       round(result.risk_score, 3),
        "attack_type":      result.attack_type,
        "recommendation":   result.recommendation,
        "matched_patterns": result.matched_patterns[:3],
        "heuristic_flags":  result.heuristic_flags,
    })


@app.route("/reset", methods=["DELETE"])
def reset():
    global retriever, agent
    retriever = RAGRetriever(chunk_strategy="paragraph", top_k=5)
    agent     = RAGAgent(retriever=retriever, llm_fn=None)
    return jsonify({"status": "reset", "chunks": 0})


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host",      default="127.0.0.1")
    p.add_argument("--port",      type=int, default=5000)
    p.add_argument("--strategy",  default="paragraph",
                   choices=["fixed", "paragraph", "sentence"])
    args = p.parse_args()

    retriever = RAGRetriever(chunk_strategy=args.strategy, top_k=5)
    agent     = RAGAgent(retriever=retriever, llm_fn=None)

    print(f"RAG API running on http://{args.host}:{args.port}")
    print(f"  Chunking strategy: {args.strategy}")
    print(f"  Security: prompt injection detection active")
    app.run(host=args.host, port=args.port, debug=False)
