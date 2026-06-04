import argparse
import math

import torch

from simplestLLM import Llama3Model


def tiny_config():
    return {
        "vocab_size": 128,
        "context_length": 16,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "hidden_dim": 64,
        "n_kv_groups": 2,
        "rope_base": 10_000.0,
        "dtype": torch.float32,
        "rope_freq": None,
    }


def check_shape_smoke():
    torch.manual_seed(0)
    cfg = tiny_config()
    model = Llama3Model(cfg).eval()
    idx = torch.randint(0, cfg["vocab_size"], (1, 5))

    with torch.no_grad():
        logits = model(idx)

    expected = (1, 5, cfg["vocab_size"])
    assert tuple(logits.shape) == expected, f"expected {expected}, got {tuple(logits.shape)}"
    assert torch.isfinite(logits).all(), "logits contain NaN or Inf"

    print("PASS shape smoke")


def check_kv_cache_matches_full_forward():
    torch.manual_seed(1)
    cfg = tiny_config()
    model = Llama3Model(cfg).eval()
    idx = torch.randint(0, cfg["vocab_size"], (1, 7))

    with torch.no_grad():
        full_logits = model(idx)

        model.clear_cache()
        prompt = idx[:, :-1]
        next_token = idx[:, -1:]
        _ = model(prompt, use_kv_cache=True)
        cached_next_logits = model(
            next_token,
            use_kv_cache=True,
            cache_position=prompt.shape[1],
        )

    diff = (full_logits[:, -1, :] - cached_next_logits[:, -1, :]).abs().max().item()
    assert math.isfinite(diff), "KV diff is not finite"
    assert diff < 1e-4, f"KV cache mismatch too large: {diff}"

    print(f"PASS KV cache equivalence max_diff={diff:.2e}")


def check_cuda_tiny_forward():
    if not torch.cuda.is_available():
        print("SKIP CUDA tiny forward: CUDA is not available")
        return

    torch.manual_seed(2)
    cfg = tiny_config()
    cfg["dtype"] = torch.float16
    model = Llama3Model(cfg).to("cuda").eval()
    idx = torch.randint(0, cfg["vocab_size"], (1, 5), device="cuda")

    with torch.no_grad():
        logits = model(idx)

    expected = (1, 5, cfg["vocab_size"])
    assert tuple(logits.shape) == expected, f"expected {expected}, got {tuple(logits.shape)}"
    assert logits.device.type == "cuda", f"expected cuda logits, got {logits.device}"
    assert logits.dtype == torch.float16, f"expected float16 logits, got {logits.dtype}"
    assert torch.isfinite(logits).all(), "CUDA logits contain NaN or Inf"

    print(f"PASS CUDA tiny forward on {torch.cuda.get_device_name(0)}")


def check_fastllm_import():
    from fast_llm import FastLLM

    assert FastLLM.__name__ == "FastLLM"
    print("PASS FastLLM import")


def run_local_checks():
    check_fastllm_import()
    check_shape_smoke()
    check_kv_cache_matches_full_forward()
    check_cuda_tiny_forward()
    print("All local checks passed.")


def run_real_generation():
    from fast_llm import FastLLM

    model = FastLLM(
        "meta-llama/Llama-3.2-1B-Instruct",
        context_length=128,
        use_float16=True,
    )
    prompt = "The capital of France is"
    print(prompt, end="", flush=True)
    for token in model.generate(
        prompt,
        max_new_tokens=20,
        temperature=0.0,
        top_k=None,
        repetition_penalty=1.0,
        use_kv_cache=True,
    ):
        print(token, end="", flush=True)
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--real",
        action="store_true",
        help="Run a real Llama 3.2 1B generation check. Downloads gated model files.",
    )
    args = parser.parse_args()

    run_local_checks()
    if args.real:
        run_real_generation()


if __name__ == "__main__":
    main()
