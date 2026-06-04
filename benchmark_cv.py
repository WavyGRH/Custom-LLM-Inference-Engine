"""Measure real performance numbers for CV bullets."""
import time
import torch
from fast_llm import FastLLM

MODEL = "meta-llama/Llama-3.2-1B-Instruct"
CTX = 4096


def param_count(model):
    return sum(p.numel() for p in model.parameters())


def main():
    # ---- Cold load ----
    t0 = time.time()
    m = FastLLM(MODEL, context_length=CTX, use_float16=True)
    cold = time.time() - t0

    # ---- Warm (cached) load ----
    t0 = time.time()
    _ = FastLLM(MODEL, context_length=CTX, use_float16=True)
    warm = time.time() - t0

    # ---- Param count ----
    params = param_count(m.model)

    # ---- Peak GPU memory ----
    if m.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- Throughput: prefill + decode ----
    prompt = "Explain how a transformer language model works."
    n_tokens = 200

    # time-to-first-token + full decode
    t0 = time.time()
    first_token_time = None
    count = 0
    for _ in m.generate(prompt, max_new_tokens=n_tokens, temperature=0.0,
                        repetition_penalty=1.0, use_kv_cache=True, chat=True):
        if first_token_time is None:
            first_token_time = time.time() - t0
        count += 1
    total = time.time() - t0

    decode_tps = (count - 1) / (total - first_token_time) if count > 1 else 0
    overall_tps = count / total

    peak_mem = (torch.cuda.max_memory_allocated() / 1e9
                if m.device.type == "cuda" else float("nan"))

    print("\n" + "=" * 50)
    print("BENCHMARK RESULTS")
    print("=" * 50)
    print(f"Device              : {m.device}")
    print(f"Parameters          : {params:,} ({params/1e9:.2f}B)")
    print(f"Layers              : {m.config['n_layers']}")
    print(f"Cold load (s)       : {cold:.2f}")
    print(f"Warm load (s)       : {warm:.4f}")
    print(f"Speedup (cold/warm) : {cold/max(warm,1e-6):,.0f}x")
    print(f"Tokens generated    : {count}")
    print(f"Time to first token : {first_token_time*1000:.0f} ms")
    print(f"Decode throughput   : {decode_tps:.1f} tok/s")
    print(f"Overall throughput  : {overall_tps:.1f} tok/s")
    print(f"Peak GPU memory     : {peak_mem:.2f} GB")
    print("=" * 50)


if __name__ == "__main__":
    main()
