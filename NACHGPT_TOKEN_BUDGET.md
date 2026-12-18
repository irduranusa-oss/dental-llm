# Verified context budget

Permanent provider-independent TokenBudgetManager for authenticated NACHGPT evidence.
- A model-specific counter measures the actual full chat template, not characters.
- Output tokens are reserved before generation.
- The four memory references, read scope, principal, operational facts and author protocols are immutable.
- Only the known ranked lists from the current NACHGPT producer are eligible for whole-item removal. Selection metadata records original and included counts. The original packet is never changed.
- An irreducible or invalid packet must fail closed; the existing deterministic evidence fallback remains available.
- The generic HF adapter accepts an already loaded revision-pinned text tokenizer. The actual generator must use matching template options. Multimodal counting requires its native processor.
- No new external data transmission or inference provider is enabled by this module.
- Production currently uses GPT-6 Luna. Local tiktoken 0.14.0 does not resolve that model; the existing verified no-truncation guard remains active until an exact counter is authorized and certified.
- `/nachgpt/chat` packs only when the caller injects the generator's native counter and a certified `context_limit`. Qwen3.8-27B (Apache-2.0, multimodal) may be used to measure Qwen prompts, never as a GPT-6 Luna counter.
- Verified packets skip `clip_input`. Oversized irreducible evidence fails closed and the original packet remains available for the deterministic fallback.
