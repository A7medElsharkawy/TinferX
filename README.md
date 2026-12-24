# TinferX

A small LLM inference engine built from scratch to learn how engines like vLLM work:
paged KV cache, continuous batching, prefix caching, CUDA graphs and tensor parallelism.

Inspired by [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm).

See [PLAN.md](PLAN.md) for the roadmap and learning notes.

## Setup

```bash
pip install -e .          # Mac / CPU (weeks 1–3)
pip install -e ".[gpu]"   # GPU machine (week 4 onwards)
```
