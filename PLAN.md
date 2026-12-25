# Two-Month Roadmap: Building TinferX from Scratch

**Start date:**  23-12-2026  **Target end date:** 30-03-2027

**Assumes:** basic PyTorch, about 12–15 hours a week
**Hardware:** Mac for weeks 1–3, then a rented cloud GPU from week 4 (RTX 4090 or A10 on RunPod, Vast.ai or Lambda, about $0.30–0.80/hour)
**Model:** Qwen3-0.6B throughout

**Rules**
- Try writing each file yourself before reading the original.
- Pass each week's ✅ check before moving on.
- Commit at every ✅ check, so you can always go back to a version that worked.
- Fill in the notes section every week.

---

## Progress

| Week | Topic | Status | Hours |
|---|---|---|---|
| 1 | Transformer basics and project setup | ⬜ | |
| 2 | Layers and the model | ⬜ | |
| 3 | Weight loading and the slow generation loop | ⬜ | |
| 4 | Paged KV cache | ⬜ | |
| 5 | Model runner | ⬜ | |
| 6 | Scheduler and engine loop | ⬜ | |
| 7 | Prefix caching and CUDA graphs | ⬜ | |
| 8 | Tensor parallelism, chunked prefill, wrap-up | ⬜ | |

Status: ⬜ not started · 🟡 in progress · ✅ done

---

# Phase 1: The Model (Weeks 1–3)

## Week 1: Transformer Basics and Project Setup

**Learn**
- [ ] The decoder-only transformer
- [ ] Qwen3's architecture
- [ ] RoPE (rotary position embedding)
- [*] RMSNorm
- [*] `SwiGLU`
- [ ] GQA (grouped-query attention)

**Resources**
- [ ] Karpathy's "Let's build GPT" video
- [ ] Qwen3's `config.json`
- [ ] HuggingFace `modeling_qwen3.py`

**Build**
- [ ] Project skeleton and `pyproject.toml`
- [ ] `tinferx/config.py`
- [ ] `tinferx/sampling_params.py`
- [ ] `tinferx/engine/sequence.py`

**✅ Check:** I can explain every line of HuggingFace's Qwen3 forward pass.

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

## Week 2: Layers and the Model

**Build** (one GPU, no tensor parallelism)
- [ ] `layers/activation.py` (SiluAndMul)
- [ ] `layers/layernorm.py` (RMSNorm, then the version with a fused residual add)
- [ ] `layers/rotary_embedding.py`
- [ ] `layers/embed_head.py`
- [ ] `layers/linear.py`
- [ ] `models/qwen3.py`, using `F.scaled_dot_product_attention` for now

**✅ Check:** with random weights, every layer's output shape is correct.

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

## Week 3: Weight Loading and the Slow Generation Loop

**Build**
- [ ] `utils/loader.py`: safetensors and packed weights (q/k/v → `qkv_proj`, gate/up → `gate_up_proj`)
- [ ] `layers/sampler.py`
- [ ] A slow generation loop that reruns the full sequence every step, with no cache

**✅ Check:** my logits match HuggingFace's to within about 1e-3, and the model produces sensible text.

🏁 **Milestone 1:** my own Qwen3 implementation works. **Keep the slow loop** to compare later outputs against.

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

# Phase 2: The Engine (Weeks 4–6), the Core of the Project

## Week 4: Paged KV Cache

**Learn**
- [ ] Read the PagedAttention paper (vLLM, Kwon et al. 2023), mainly sections 3 and 4
- [ ] The difference between `flash_attn_varlen_func` and `flash_attn_with_kvcache`

**Build**
- [ ] `engine/block_manager.py`: allocate, free, `can_allocate`, `may_append` (no prefix caching yet)
- [ ] `utils/context.py`
- [ ] `layers/attention.py`: flash-attn for prefill and decode
- [ ] Triton kernel that stores K/V into the cache (plain PyTorch indexing first is fine)

**Setup**
- [ ] Rent a cloud GPU and install flash-attn and Triton

**✅ Check:** generating a single sequence with the KV cache gives the same tokens as the slow loop.

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

## Week 5: Model Runner

**Build** `engine/model_runner.py` in eager mode (no CUDA graphs, no tensor parallelism)
- [ ] Load the model
- [ ] `allocate_kv_cache`: work out how many blocks fit in GPU memory
- [ ] `prepare_prefill`
- [ ] `prepare_decode`
- [ ] `run`

**✅ Check:** a fixed batch of 4 prompts produces correct outputs.

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

## Week 6: Scheduler and Engine Loop

**Build**
- [ ] `engine/scheduler.py`: waiting and running queues, prefill first, preemption when blocks run out
- [ ] `engine/llm_engine.py`
- [ ] `tinferx/llm.py`
- [ ] `example.py`

**Test**
- [ ] 100 or more prompts of mixed lengths
- [ ] Set `gpu_memory_utilization` low on purpose so that preemption happens

**✅ Check:** every output matches the slow loop at temperature close to 0, and nothing crashes or leaks blocks.

🏁 **Milestone 2:** a working engine with continuous batching. **This is the most important point in the plan.**

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

# Phase 3: Speed-ups (Weeks 7–8)

## Week 7: Prefix Caching and CUDA Graphs

**Build**
- [ ] `bench.py`: measure throughput before making any changes
- [ ] Prefix caching: hash each full block (including the previous block's hash) with xxhash, keep reference counts, look up cached blocks
- [ ] CUDA graphs for decode: one graph per batch size (1, 2, 4, 8, 16, …), static input buffers, replay

**✅ Check:** prompts that share a prefix run faster, and decode throughput rises clearly (often 2× or more for small batches).

**Benchmark results**

| Version | Throughput (tokens/s) |
|---|---|
| Eager, no prefix caching | |
| With prefix caching | |
| With CUDA graphs | |

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

## Week 8: Tensor Parallelism, Chunked Prefill, and Wrap-up

**Days 1–4: tensor parallelism**
- [ ] Column and row parallel linear layers
- [ ] Vocab-parallel embedding and LM head
- [ ] `all_reduce` after the row-parallel layers
- [ ] Model runner: one process per GPU, with rank 0 sending commands to the others through shared memory
- [ ] Rent a machine with 2 GPUs for about one day to test

**Days 5–6: chunked prefill**
- [ ] Split long prompts across several steps, limited by `max_num_batched_tokens`

**Day 7: wrap-up**
- [ ] Compare my engine with the original nano-vllm and with HuggingFace `generate`
- [ ] Write a README describing what I built and the speed-ups I measured

🏁 **Milestone 3:** the full project is done. 🎉

**Final benchmark**

| Engine | Throughput (tokens/s) |
|---|---|
| HuggingFace `generate` | |
| Original nano-vllm | |
| My engine | |

### 📝 Notes
**What I learned:**
-

**Bugs and problems I hit:**
-

**Questions I still have:**
-

---

# If I Fall Behind

Cut from the bottom of this list first:
1. **Must do:** weeks 1–6, a working engine with a paged KV cache and continuous batching.
2. **Should do:** prefix caching and CUDA graphs.
3. **Can drop if needed:** tensor parallelism and chunked prefill. Add them after the two months.

---

# Key Concepts Summary

Fill this in as you go, explaining each idea in your own words. It makes a good review sheet for interviews.

| Concept | My explanation |
|---|---|
| Prefill vs decode | |
| KV cache | |
| PagedAttention / block table | |
| Continuous batching | |
| Preemption | |
| Prefix caching | |
| Chunked prefill | |
| FlashAttention | |
| CUDA graphs | |
| Tensor parallelism | |

---

# Final Reflection

**The hardest part was:**

**What I'd do differently:**

**What I'll build next:**
