# CS336 Journey: Curated Watchlist & Reading List

Every link below has been verified to exist as of the date this was compiled. Watch order matters within phases — items are ordered by when you should consume them, not by importance.

**Conventions:**
- ⭐ = essential, watch/read this
- 📺 = video, ⏱ = duration, 📖 = reading, 📝 = blog/article
- ⏱ figures are video runtime, not study time (plan ~2× video runtime for note-taking)

---

## 🛫 Phase 0 — Pre-flight (Weeks 1–2)

**Total video time:** ~13 hours. Spread across 2 weeks.

### Karpathy's *Neural Networks: Zero to Hero* — first four videos

The single best foundation for everything that follows. Code along, don't just watch.

- ⭐📺 **The spelled-out intro to neural networks and backpropagation: building micrograd** ⏱ 2h 25m
  https://www.youtube.com/watch?v=VMj-3S1tku0
  *Reimplementing this is your Phase 0 deliverable.*

- ⭐📺 **The spelled-out intro to language modeling: building makemore** ⏱ 1h 57m
  https://www.youtube.com/watch?v=PaCmpygFfXo

- ⭐📺 **Building makemore Part 2: MLP** ⏱ 1h 16m
  https://www.youtube.com/watch?v=TCH_1BHY58I

- 📺 **Building makemore Part 3: Activations & Gradients, BatchNorm** ⏱ 1h 56m
  https://www.youtube.com/watch?v=P6sfmUTpUmc
  *Optional but high value. The activation/gradient diagnosis skills here will save you in Phase 1.*

- 📺 **Building makemore Part 4: Becoming a Backprop Ninja** ⏱ 1h 55m
  https://www.youtube.com/watch?v=q8SA3rM6ckI
  *Skip on first pass. Come back if you want bulletproof backprop intuition.*

**Companion repo (clone this):** https://github.com/karpathy/nn-zero-to-hero

### CS336 Lectures 1–2 (skim ahead)

- 📺 **CS336 Lecture 1: Overview and Tokenization** ⏱ ~80m
  https://www.youtube.com/watch?v=SQ3fZ1sAqXI

- 📺 **CS336 Lecture 2: PyTorch, Resource Accounting (FLOPs, memory)** ⏱ ~80m
  Find via the playlist below.

**The CS336 Spring 2025 playlist (bookmark this):**
https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_

### O'Reilly reading

- ⭐📖 **Sebastian Raschka — *Build a Large Language Model (From Scratch)*** — Chapters 1–2

---

## 🧱 Phase 1 — A1: Basics (Weeks 3–6)

**Total video time:** ~6h 30m of CS336 + 2h 15m supplementary.

### CS336 lectures (the spine)

All from the [Spring 2025 playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_):

- ⭐📺 **L1: Overview and Tokenization** (rewatch if needed) ⏱ ~80m
- ⭐📺 **L2: PyTorch, Resource Accounting** ⏱ ~80m
- ⭐📺 **L3: Architectures, Hyperparameters** ⏱ ~80m
  https://www.youtube.com/watch?v=ptFiH_bHnJw
- ⭐📺 **L4: Mixture of Experts / Attention alternatives** ⏱ ~80m

### Supplementary (in this order, weeks 3–4)

- ⭐📺 **Karpathy: Let's build the GPT Tokenizer** ⏱ 2h 13m
  https://www.youtube.com/watch?v=zduSFxRajkE
  *Watch alongside CS336 L1 in Week 3. Karpathy's BPE walkthrough is hands-down the clearest explanation that exists. Direct prep for your tokenizer build.*

- ⭐📺 **Karpathy: Let's build GPT — from scratch, in code, spelled out** ⏱ 1h 57m
  https://www.youtube.com/watch?v=kCc8FmEb1nY
  *Watch in Week 4 alongside CS336 L3. Pair this with Raschka Ch. 3–4 and you'll have three angles on the same architecture — internalization will be deep.*

### O'Reilly reading

- ⭐📖 **Raschka — *Build a Large Language Model (From Scratch)*** — Chapters 2–5
- 📖 **Alammar & Grootendorst — *Hands-On Large Language Models*** — Chapter 3 (Transformer internals, visual)
- 📖 **Tunstall, von Werra, Wolf — *Natural Language Processing with Transformers*** — Chapters 1–3 (reference for HF idioms)

### Optional but pays off

- 📝 **The Illustrated Transformer** by Jay Alammar — https://jalammar.github.io/illustrated-transformer/
  *15-minute read. Read it once before L3, again after.*

---

## ⚙️ Phase 2 — A2: Systems (Weeks 7–10) — THE WALL

**This is the most important phase for differentiating yourself.** Front-load the reading; the videos clarify what the papers leave murky.

### CS336 lectures

- ⭐📺 **L5: GPUs, TPUs** ⏱ ~80m
- ⭐📺 **L6: Kernels, Triton, XLA** ⏱ ~80m
- ⭐📺 **L7: Parallelism 1** ⏱ ~80m
- ⭐📺 **L8: Parallelism 2** ⏱ ~80m
- 📺 **L10: Inference** ⏱ ~80m *(watch in Week 10 — feeds capstone)*

### GPU mental model — read FIRST, before writing kernels

- ⭐📝 **Horace He — *Making Deep Learning Go Brrrr From First Principles***
  https://horace.io/brrr_intro.html
  *The single most valuable 30-minute read in this entire plan. It teaches you to diagnose compute-bound vs memory-bound vs overhead-bound bottlenecks. You will refer back to this constantly.*

- 📺 **Horace He — Building Machine Learning Systems for a Trillion Trillion FLOPs (Jane Street)** ⏱ ~1h
  https://www.janestreet.com/tech-talks/building-machine-learning-systems-for-a-trillion-trillion-floating-point-operations/
  *Same author, longer-form, video. Watch if you want the conversational version of the brrrr post.*

### FlashAttention — the assignment centerpiece

Read papers in this order. Don't skip ahead — each builds on the previous.

- ⭐📖 **FlashAttention paper (Dao et al., 2022)** — https://arxiv.org/abs/2205.14135
- ⭐📖 **FlashAttention-2 paper (Dao, 2023)** — https://arxiv.org/abs/2307.08691 *(this is what you'll implement)*
- 📖 **FlashAttention-3 paper (Shah et al., 2024)** — https://arxiv.org/abs/2407.08608 *(skim only — Hopper-specific, not your target)*

- ⭐📺 **Tri Dao — FlashAttention talk (Stanford MLSys #67)** ⏱ ~1h
  https://www.youtube.com/watch?v=gMOAud7hZg4
  *Author explaining his own work. Watch after reading the v1 paper, before reading v2.*

### Triton — the implementation language

- ⭐📖 **Official Triton tutorials** — https://triton-lang.org/main/getting-started/tutorials/index.html
  *Work through tutorials 1–4 (vector add → matmul → softmax → fused operations) before attempting FlashAttention. Roughly 2 evenings.*

- 📖 **Vik Paruchuri's Triton tutorial notebooks** — https://github.com/VikParuchuri/triton_tutorial
  *Useful supplementary if the official docs feel sparse. Covers the same ground in more verbose, beginner-friendly style.*

### O'Reilly reading

- ⭐📖 **Hands-On LLM Serving and Optimization** — Chapters 1–3 (KV cache, prefill/decode, vLLM mental model)
- 📖 **Raschka — Ch. 6** (training loop optimization details)

---

## 📊 Phase 3 — A4: Data (Weeks 11–12) — YOUR HOME GROUND

This is where your data engineering experience compounds. Lean into it.

### CS336 lectures

- ⭐📺 **L12: Evaluation** ⏱ ~80m
- ⭐📺 **L13: Data 1 — Sources, transformation, filtering** ⏱ ~80m
- ⭐📺 **L14: Data 2 — Mixing, rewriting, SFT** ⏱ ~80m

### Datasets and techniques to know

- ⭐📝 **The FineWeb blog post (Hugging Face, 2024)**
  https://huggingface.co/blog/fineweb
  *Best public account of how a high-quality CC-derived dataset is built. Read before starting your A4 pipeline.*

- 📝 **The FineWeb-Edu blog/dataset card** — https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu
- 📖 **RefinedWeb paper** — https://arxiv.org/abs/2306.01116
- 📖 **The Pile paper** — https://arxiv.org/abs/2101.00027 *(skim — historical context)*
- 📖 **Dolma paper (Allen AI)** — https://arxiv.org/abs/2402.00159 *(modern, well-documented pipeline)*

### O'Reilly reading

- 📖 **Hands-On Generative AI with Transformers and Diffusion Models** — data chapters (skim)
- 📖 **Chip Huyen — *AI Engineering*** — start the data and evaluation chapters here; you'll finish the book in Phase 5

---

## 🪜 Phase 4 — A3 + A5 light pass (Weeks 13–14)

### CS336 lectures (audit pace — watch on 1.25× if comfortable)

- 📺 **L9: Scaling Laws 1** ⏱ ~80m
- 📺 **L11: Scaling Laws 2** ⏱ ~80m
- 📺 **L15: Alignment — RLHF (DPO)** ⏱ ~80m
- 📺 **L16: Alignment — RL (algorithms)** ⏱ ~80m
- 📺 **L17: Alignment — RL (systems)** ⏱ ~80m

### Key papers (skim, don't grind)

- 📖 **Chinchilla / Hoffmann et al.** — https://arxiv.org/abs/2203.15556 *(scaling laws — this is the one you must understand)*
- 📖 **InstructGPT paper** — https://arxiv.org/abs/2203.02155 *(SFT + RLHF context)*
- 📖 **DPO paper (Rafailov et al.)** — https://arxiv.org/abs/2305.18290 *(modern alignment without RL)*

### O'Reilly reading

- ⭐📖 **Chip Huyen — *AI Engineering*** — alignment, evaluation, and post-training chapters

---

## 🚀 Phase 5 — LLMOps Capstone (Weeks 15–16)

No CS336 lectures here — you've finished. Now you're synthesizing.

### Production stack — pick what's relevant

- 📖 **vLLM documentation** — https://docs.vllm.ai
  *Read the "Quickstart" + "Production usage" sections. You'll deploy your capstone behind this.*

- 📖 **Langfuse documentation** — https://langfuse.com/docs
  *Open-source, self-hostable LLM observability. Reasonable choice for a portfolio project.*

- 📖 **Arize Phoenix** — https://docs.arize.com/phoenix
  *Alternative to Langfuse. Either is fine; pick one and don't bikeshed.*

- 📖 **Ragas (RAG evaluation)** — https://docs.ragas.io
  *Eval harness for retrieval pipelines. Direct fit for doc-mate-v2.*

### O'Reilly reading

- ⭐📖 **Chip Huyen — *AI Engineering*** — finish the book. Deployment, monitoring, cost management chapters.
- ⭐📖 **Alammar & Grootendorst — *Hands-On Large Language Models*** — Chapters on RAG, semantic search, reranking, embedding fine-tuning. **This is your capstone bible.**
- 📖 **LLMs in Production** (Manning, on O'Reilly) — operational chapters; reference, not cover-to-cover

### Optional but smart

- 📺 **Karpathy — Let's reproduce GPT-2 (124M)** ⏱ 4h 1m
  https://www.youtube.com/watch?v=l8pRSuU81PU
  *Long, but the most thorough end-to-end training video on YouTube. Watch over 2–3 evenings if your capstone has time.*

- 📺 **Karpathy — Deep Dive into LLMs like ChatGPT** ⏱ ~3h
  https://www.youtube.com/watch?v=7xTGNNLPyMI
  *General-audience but excellent. Useful framing for the capstone blog post.*

---

## 📚 O'Reilly reading order — front-loaded for your 3-month window

Your O'Reilly subscription is the bottleneck resource. Order matters.

| Month | Book | Role |
|-------|------|------|
| **Month 1** | Raschka, *Build a Large Language Model (From Scratch)* | Read cover to cover. Anchor for Phases 0–2. |
| **Month 1** | Alammar/Grootendorst, *Hands-On Large Language Models* — Ch. 3 + RAG/retrieval chapters | Reference now, deep-dive in Phase 5. |
| **Month 2** | *Hands-On LLM Serving and Optimization* — Ch. 1–6 | Aligned with Phase 2 systems work. |
| **Month 2** | Tunstall et al., *NLP with Transformers* | Reference for HF idioms during A1/A4. |
| **Month 3** | Chip Huyen, *AI Engineering* | Read cover to cover. Phase 4–5 backbone. |
| **Month 3** | *LLMs in Production* | Reference for capstone deployment chapter. |

**If you only finish two books:** Raschka + Huyen. That's the minimum viable diet.

---

## 🔖 Ten links to bookmark in your browser

1. CS336 Spring 2025 YouTube playlist — https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_
2. CS336 Spring 2025 site — https://stanford-cs336.github.io/spring2025/
3. CS336 Spring 2026 site (latest material) — http://cs336.stanford.edu/
4. CS336 lecture code repo — https://github.com/stanford-cs336/spring2025-lectures
5. Karpathy nn-zero-to-hero repo — https://github.com/karpathy/nn-zero-to-hero
6. Horace He's brrrr post — https://horace.io/brrr_intro.html
7. Triton tutorials — https://triton-lang.org/main/getting-started/tutorials/index.html
8. FlashAttention-2 paper — https://arxiv.org/abs/2307.08691
9. Hugging Face FineWeb blog — https://huggingface.co/blog/fineweb
10. vLLM docs — https://docs.vllm.ai

---

## A note on consumption discipline

You're going to be tempted to keep adding to this list. Don't.

The point is to finish CS336 with five blog posts and a deployed capstone — not to have read every paper on arXiv. Every "while I'm at it" addition has a hidden cost: a week of Phase 1 you don't get back.

If you finish the 16-week plan with this list, you're done. If new content arrives that's clearly important (a new Tri Dao paper, a new Chip Huyen book), it goes into a `next-quarter.md` file, not into this plan.

Now go.
