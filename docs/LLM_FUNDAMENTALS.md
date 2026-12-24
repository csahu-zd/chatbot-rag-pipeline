# LLM fundamentals

An LLM is a neural network trained to predict text tokens from preceding context. A tokenizer maps text into vocabulary IDs; a token may be a word, word piece, punctuation, or whitespace. A context window is the maximum input plus output token budget for a model. It is not the same as a document's character count.

Transformers repeatedly use self-attention. For token representations, learned projections produce query, key, and value vectors. Similarity between queries and keys weights the values, allowing a token to use information from other positions. Positional information tells the model about sequence order. Pretraining learns general patterns from large corpora; inference runs the trained model to continue from a prompt.

Generation selects next-token probabilities repeatedly. Temperature reshapes the distribution (lower is more deterministic); top-p samples from a probability mass nucleus. Neither guarantees truth. System prompts express high-level behavior, while templates make variable inputs explicit. Hallucinations are plausible unsupported claims; grounding provides evidence but does not guarantee faithfulness.

Structured output constrains or validates a response against a schema. Tool/function calling represents a proposed action in a structured format; the host application still validates and executes it. Streaming yields partial output; time to first token (TTFT) measures initial wait, while total latency includes the rest of generation. Async I/O can improve concurrency while waiting on a remote model, but it does not make that model compute faster.

Model size affects memory and throughput. Quantization stores lower-precision weights to reduce memory, often with quality trade-offs. A small model can work for classification, extraction, or constrained tasks. Prompt engineering changes instructions; RAG adds current external evidence; fine-tuning updates model behavior/weights. LoRA is a parameter-efficient fine-tuning method. These solve different problems.

## Small runnable concept example

```python
from app.embeddings.local import HashEmbeddingProvider, cosine_similarity

embed = HashEmbeddingProvider()
a = embed.embed("retrieval finds useful passages")
b = embed.embed("search finds relevant text")
print("dimensions:", len(a))
print("cosine:", cosine_similarity(a, b))  # Toy hash vectors; not universal semantic scores.
```

The same input produces the same toy vector, but collisions and token overlap make values pedagogical only. This code does not train a model or call a provider. Model API keys belong in environment configuration and should never be printed or committed.
