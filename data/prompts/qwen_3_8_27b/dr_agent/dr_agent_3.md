# Research Report: History of ML & AI — LLM Components and Architectures

## Key Takeaways

- Backpropagation was a lineage, not a single invention: Linnainmaa (1970 thesis), Werbos (1974, applied to neural nets), popularised by Rumelhart, Hinton & Williams (*Nature*, 1986). (deep_learning.txt)
- The Transformer (Vaswani et al., 2017) replaced recurrence with self-attention, cutting the max path between tokens to O(1) at O(n²·d) per-layer cost. (attention_is_all_you_need.pdf)
- LLMs stack multi-head self-attention, position-wise FFNs, residual connections, layer norm and positional encodings. (large_language_model.html)
- Alignment moved from RLHF (InstructGPT, ChatGPT, 2022: reward model + PPO) to DPO (2023), which trains directly on preference pairs. (reinforcement_learning.txt)
- Hallucination is the main documented failure mode; mitigations include RAG, automated reasoning and fine-tuning.
- State-space models (e.g., Mamba) are emerging linear-complexity alternatives to quadratic attention.

**Scope:** ML/AI history 1950s–2024 and LLM internals (excludes robotics, non-English LLMs, proprietary training). KB `demo_collection`; 10+ sources (deep_learning, machine_learning, word_embedding, Transformer, ResNet, BERT, LoRA, ViT, RL and LLM articles); 10 queries; 1 gap-fill cycle.

## Pillar 1 — Foundations (1950s–1990s)

- Rosenblatt's perceptron (1958) used random, non-learning hidden weights. Ivakhnenko & Lapa's GMDH (1965) was the first working deep-learning method (8-layer net by 1971).
- Amari (1967) trained the first deep MLP with SGD. Fukushima introduced ReLU (1969) and the Neocognitron (1979), the first CNN architecture.
- Backprop lineage: Kelley (1960, control theory), Rosenblatt (1962, term only), Linnainmaa (1970), Werbos (1974/1982), Rumelhart et al. (1986).
- In the 1990s ML became its own field, shifting from symbolic to statistical methods. SRI's DNN in the 1998 NIST speaker-recognition benchmark (Nuance Verifier) was the first major industrial deep-learning application.
- Gap: no pre-2000 benchmark numbers (SVM, HMM).

## Pillar 2 — Deep Learning Revival (2006–2016)

- Embeddings: Bengio et al. (2000) neural probabilistic LMs; word2vec (Mikolov, Google, 2013, skip-gram); then fastText, GloVe, ELMo, BERT.
- Static embedding limits: polysemy conflates word senses (MSSG addresses this); social bias found in word2vec (Bolukbasi et al., 2016).
- ResNet: deeper plain nets show higher training error; parameter-free identity shortcuts that learn residuals fix this.
- Gap: no AlexNet 2012 benchmark numbers.

## Pillar 3 — The Transformer (2014–2017)

| Layer Type     | Complexity    | Sequential Ops | Max Path   |
|----------------|---------------|----------------|------------|
| Self-Attention | O(n²·d)       | O(1)           | O(1)       |
| Recurrent      | O(n·d²)       | O(n)           | O(n)       |
| Convolutional  | O(k·n·d²)     | O(1)           | O(log_k n) |

- Encoder-decoder with N = 6 layers each; embeddings d_model = 512, shared with the pre-softmax layer.
- Multi-head attention: h = 8 heads, d_k = d_v = 64, attending to different representation subspaces at once.
- FFN: two linear layers with ReLU, d_ff = 2048. Residual + LayerNorm around each sub-layer; causal masking in the decoder.
- Sinusoidal positional encoding, chosen to extrapolate to longer sequences.
- New SOTA translation after 12 hours on 8 P100 GPUs.
- Pre-LN (2020) stabilises training without LR warmup and is now standard.
- ViT (2021) feeds embedded image patches plus a [class] token to a Transformer encoder.
- Gap: no BLEU scores retrieved.

## Pillar 4 — LLM Components, Scaling & Alignment (2018–2024)

- LLM block: Multi-Head Attention → Add & Norm → FFN (ReLU/GELU) → Add & Norm, repeated N times.
- LoRA trains a low-rank update with as little as 0.01% of GPT-3 175B's parameters; evaluated on GLUE with RoBERTa and GPT-2 (r = 8–128).

| Technique        | Year      | Mechanism                                       | Use                   |
|------------------|-----------|-------------------------------------------------|-----------------------|
| RLHF             | 2022      | Human rankings → reward model → PPO fine-tuning | InstructGPT, ChatGPT  |
| DPO              | 2023      | Direct fine-tuning on preference pairs          | —                     |
| Outcome-based RL | 2024–2025 | Automatic task rewards (math checks, unit tests) | o1, DeepSeek-R1      |

- Gaps: no scaling-law numbers (Chinchilla/Kaplan) or GPT-3 architecture details.

## Pillar 5 — Limitations & Emerging Architectures

- Hallucination: LLMs confidently produce fluent, natural-sounding output that is factually incorrect or nonsensical and not justified by training data.
