import traceback

from fast_llm import FastLLM


def main():
    try:
        model = FastLLM(
            "meta-llama/Llama-3.2-1B-Instruct",
            context_length=128,
            use_float16=True,
        )
    except Exception:
        print("\nFastLM failed while loading:\n")
        traceback.print_exc()
        return

    print("\nFastLM ready. Type a prompt, or type /exit to quit.\n")

    while True:
        prompt = input("Prompt: ").strip()
        if not prompt:
            continue
        if prompt.lower() in {"/exit", "exit", "quit"}:
            break

        print("FastLM: ", end="", flush=True)
        for token in model.generate(
            prompt,
            max_new_tokens=100,
            temperature=0.5,
            top_k=10,
            repetition_penalty=1.5,
            use_kv_cache=True,
            chat=True,
        ):
            print(token, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
