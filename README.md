# 🤖 AI, RAG & LLM Evaluation Automation

> Automated **LLM & RAG Quality Assurance** suite enforcing faithfulness, hallucination guards, and prompt-injection resilience in CI/CD.

## ✨ Capabilities
- **Golden Dataset Regression**: JSONL-backed evaluation cases (`datasets/rag_golden.jsonl`).
- **Faithfulness & Hallucination Checks**: Automated context grounding ratios and forbidden-claim assertions.
- **Prompt Injection Guardrails**: Verifies system-prompt and secret leakage resistance.

## 🚀 Quick Start
```bash
pip install -r requirements.txt
pytest -v
```
