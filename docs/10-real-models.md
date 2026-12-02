# 10. Running real models, and where to go next

## Loading real Llama-family weights

Forge's model uses the same layout and parameter names as Hugging Face's
`LlamaForCausalLM`, so `forge/weights.py::load_hf_llama` loads real
checkpoints with a simple rename. `tests/test_quant_hf.py::test_matches_transformers_llama`
builds a random Llama with the `transformers` library and checks Forge's
output matches it to within 0.0001.

Supported: `model_type` `llama` and `mistral` (with no sliding window), and
tied or untied embeddings. Not yet: RoPE scaling (Llama 3.1+ long context) and
the q/k/v biases used by Qwen2.

On Google Colab (free tier is fine for small models):

```python
!pip install torch safetensors transformers huggingface_hub
!git clone <your forge repo> && cd forge
from huggingface_hub import snapshot_download
path = snapshot_download("HuggingFaceTB/SmolLM2-135M")   # Llama architecture, 135M params

from forge.weights import load_hf_llama
from forge.engine import LLMEngine, EngineConfig, SamplingParams
from transformers import AutoTokenizer

model, _ = load_hf_llama(path)
hf_tok = AutoTokenizer.from_pretrained(path)

class TokAdapter:                       # gives the engine the 4 things it needs
    def __init__(self, t): self.t = t; self.eos_id = t.eos_token_id
    def encode(self, s): return self.t.encode(s)
    def decode(self, ids): return self.t.decode(ids)
    def token_str(self, i): return self.t.decode([i])

eng = LLMEngine(model, TokAdapter(hf_tok), EngineConfig(num_blocks=512))
seqs = eng.generate(["The capital of France is", "def fibonacci(n):"],
                    SamplingParams(max_tokens=40, temperature=0))
for s in seqs: print(eng.output_text(s))
```

For speculative decoding with real models, the draft must share the
tokenizer, for example SmolLM2-135M as the draft for SmolLM2-360M or 1.7B.

## What production engines add on top

Forge implements the core ideas. Real engines also have:

- **Custom GPU kernels** for paged attention (FlashAttention, FlashInfer)
  instead of gather + PyTorch attention
- **CUDA graphs** to remove per-step Python and launch overhead
- **Tensor and pipeline parallelism** to split huge models across GPUs
- **More quantization formats** (FP8, AWQ, GPTQ, 4-bit) with fast kernels
- **Disaggregated prefill/decode** on separate machines
- **Smarter speculation** (EAGLE, Medusa, n-gram lookup) without a separate
  draft model
- **Structured output** (forcing valid JSON) and **LoRA adapters** served
  side by side

## Ideas for the next version (good learning projects)

1. Write the paged-attention gather as a Triton kernel (on Colab's GPU)
2. Add n-gram ("prompt lookup") speculation: no draft model needed
3. Add a priority/fairness policy to the scheduler and visualise it
4. Train on TinyStories on Colab for a model that writes coherent stories
5. Swap preemption-by-recompute for preemption-by-swap (copy blocks to CPU
   memory)
6. Serve a real SmolLM2 through the console

## Glossary

| term | meaning |
|---|---|
| token | a chunk of text with an id |
| logits | the model's raw score for every token |
| prefill | reading the prompt (many tokens per step) |
| decode | generating the answer (one token per request per step) |
| KV cache | saved keys and values of past tokens |
| block / page | fixed-size piece of KV-cache memory (16 tokens here) |
| block table | the list of blocks a request owns, in order |
| prefix caching | reusing blocks whose tokens match an earlier request |
| continuous batching | rebuilding the batch every step |
| preemption | pausing a request and freeing its memory when space runs out |
| speculative decoding | draft guesses, main model verifies in one pass |
| quantization | storing weights with fewer bits |
| TTFT | time to first token, i.e. how long until the answer starts appearing |
| throughput | tokens generated per second across all requests |
