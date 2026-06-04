# FastLM

**A from-scratch Llama 3.2 inference engine in pure PyTorch.**

No `transformers.AutoModel`, no `llama.cpp`, no black boxes — every component of the forward pass (grouped-query attention, rotary embeddings, RMSNorm, SwiGLU, KV cache, BPE tokenizer) is implemented by hand and verified numerically correct to within `1e-7` of a reference pass. On top of the model sits a lightweight runtime that loads official Meta weights, streams tokens, and caches the model in memory for near-instant warm restarts.

---

## Highlights

- **From scratch** — the entire Llama 3.2 architecture written in plain PyTorch modules ([simplestLLM.py](simplestLLM.py)).
- **Correct, provably** — KV-cache decode matches a full forward pass to a max error of `1.79e-7` ([verify_fastlm.py](verify_fastlm.py)).
- **Fast on consumer hardware** — **~39 tokens/sec** with a **740 ms** time-to-first-token on a 4 GB laptop GPU.
- **Instant warm start** — in-memory model caching cuts repeat startup from **28 s → <1 ms** (Ollama-style).
- **Real Meta weights** — loads official `Llama-3.2-1B/3B-Instruct` safetensors, including sharded 3B checkpoints.
- **Hardware-aware** — auto-selects CUDA → Apple MPS → CPU, with fp16 mixed precision for ~50% memory savings.

---

## Benchmarks

Measured on an **NVIDIA RTX 3050 Laptop GPU (4 GB)**, `Llama-3.2-1B-Instruct`, fp16, greedy decode, 200 tokens.

| Metric | Value |
| --- | --- |
| Parameters | 1.24 B (1,235,814,400) |
| Transformer layers | 16 |
| Decode throughput | **38.8 tok/s** |
| Time to first token | **740 ms** |
| Cold load (download cached on disk) | 28.2 s |
| Warm load (in-memory cache) | **< 1 ms** |
| Peak GPU memory (fp16) | 3.73 GB |
| KV-cache vs. full-forward max error | `1.79e-7` |

Reproduce with:

```bash
python benchmark_cv.py
```

---

## Install

```bash
pip install torch safetensors tiktoken huggingface_hub blobfile transformers
```

Llama 3.2 is a gated model. Request access on the [model page](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), then authenticate once:

```bash
huggingface-cli login
```

Weights download automatically on first run and are cached to `./meta-llama_Llama-3.2-1B-Instruct/`.

---

## Quick start

### Chat REPL

```bash
python chat_fastlm.py
```

```
FastLM ready. Type a prompt, or type /exit to quit.

Prompt: Hello Llama, how are you?
FastLM: I'm doing well, thanks for asking! ...
```

### Python API

```python
from fast_llm import FastLLM

# First call loads + caches the model; every later call in the same
# process is instant.
model = FastLLM("meta-llama/Llama-3.2-1B-Instruct", use_float16=True)

prompt = "Explain how a transformer works."
print(prompt, end="")

for token in model.generate(
    prompt,
    max_new_tokens=200,
    temperature=0.7,
    top_k=40,
    repetition_penalty=1.1,
    use_kv_cache=True,
    chat=True,          # wrap prompt in the Llama 3 chat template
):
    print(token, end="", flush=True)
```

`generate()` is a streaming generator — it yields decoded token strings one at a time and stops on any end-of-turn special token.

### Interactive notebook

```bash
jupyter notebook comprehensive_llama_demo.ipynb
```

A guided walkthrough of the architecture, weight loading, and benchmarks.

---

## Architecture

A faithful reimplementation of the Llama 3.2 decoder stack:

| Component | Implementation |
| --- | --- |
| Attention | Grouped-Query Attention (GQA) with a built-in KV cache |
| Positional encoding | Rotary Position Embeddings (RoPE) with Llama 3.2 frequency scaling/smoothing |
| Feed-forward | SwiGLU (`silu(gate) * up → down`) |
| Normalization | RMSNorm (pre-norm), with weight tying on the output head |
| Tokenizer | tiktoken BPE loaded from Meta's `tokenizer.model` + Llama 3 special tokens |
| Precision | fp16 / bf16 on GPU, fp32 on CPU |

Inference uses the standard two-phase loop: a **prefill** pass over the full prompt, then single-token **decode** steps that read and append to the KV cache. Shared RoPE/mask buffers are computed once and reused across all layers.

### Project layout

```
fastLM/
├── simplestLLM.py        # The model: GQA, RoPE, SwiGLU, RMSNorm, tokenizer, KV cache
├── fast_llm.py           # FastLLM runtime: weight loading, in-memory cache, streaming, chat
├── chat_fastlm.py        # Interactive chat REPL
├── verify_fastlm.py      # Correctness suite (shapes, KV-cache equivalence, CUDA)
├── benchmark_cv.py       # Performance benchmark
└── comprehensive_llama_demo.ipynb
```

---

## Verifying correctness

```bash
python verify_fastlm.py            # fast local checks, no model download
python verify_fastlm.py --real     # + a real Llama 3.2 generation (downloads weights)
```

The suite checks:

- **Shape & finiteness** of logits on a tiny config.
- **KV-cache equivalence** — cached single-token decode reproduces a full forward pass (`max_diff < 1e-4`; observed `1.79e-7`).
- **CUDA forward** in fp16 (skipped automatically if no GPU is present).

---

## Design notes

- **Why two model classes?** `simplestLLM.py` holds the pure, readable architecture; `fast_llm.py` (`FastLLM`) wraps it with the caching, sharded-weight, streaming, and chat-template machinery that makes it pleasant to actually use.
- **In-memory caching** is keyed on `(model_name, context_length, dtype)`, so switching configs loads a fresh model while identical configs return instantly.
- **RoPE rescaling** adjusts `rope_theta` whenever `context_length` differs from the model's native window, preserving positional behavior at longer contexts.

---

## Acknowledgements

The architecture follows the educational approach of Sebastian Raschka's *Build a Large Language Model From Scratch*, adapted to the Llama 3.2 specification.

- [Build a Large Language Model From Scratch](http://mng.bz/orYv) — Sebastian Raschka
- [Llama 3.2 Model Card](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
- [RoFormer: Rotary Position Embedding](https://arxiv.org/abs/2104.09864)

## License

Apache 2.0. Llama 3.2 weights are subject to Meta's [Llama 3.2 Community License](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/LICENSE).
