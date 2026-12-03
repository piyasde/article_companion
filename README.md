# Article Companion — Learn the Mathematics Behind AI, One Python Experiment at a Time

**Read the explanation. Run the code. Change the inputs. Understand the result.**

`article_companion` is a collection of small, inspectable Python experiments accompanying my technical articles on **AI fundamentals, vector search, vector databases, neural networks, and algorithmic complexity**.

The objective is not to hide the concepts behind a framework. It is to connect the **mathematics**, the **code**, and the **engineering judgment** needed to apply them to real problems. Most examples use deliberately small data so you can follow the calculations and see why an apparently correct mathematical result may not be the most useful business result.

> **Who is this for?** Developers, AI engineers, students, and curious readers who prefer understanding *why an algorithm works* before choosing a library or model.

## Published articles and their companion code

| Article | What you will explore | Start with |
| --- | --- | --- |
| [Why Vector Search Is Mathematically Right and Still Gives a Least-Expected Answer](https://pub.towardsai.net/why-vector-search-is-mathematically-right-and-still-give-the-answer-which-can-be-least-expected-6de0687d3ab9) · *Towards AI* | Sentence vectors, cosine similarity, query expansion, ranking, and the difference between **similarity** and **relevance** | [`vector_search.py`](vector_search.py) |
| [Works of Vector Database After We Have Embeddings](https://pub.towardsai.net/works-of-vector-database-after-we-have-embeddings-5113867eb63e) · *Towards AI* | What happens after embeddings: metadata storage, indexing, filtering, retrieval, updates, and approximate search | [`vector_service.py`](vector_service.py) |
| [How Activation Functions Shape an AI Assistant](https://pub.towardsai.net/how-activation-functions-shape-an-ai-assistant-1cac32b119be) · *Towards AI* | ReLU, GELU, SiLU, GLU, SwiGLU, Sigmoid, Softmax, and their roles in a small Transformer | [`activation_playground.py`](activation_playground.py) and [`transformer_comparison.py`](transformer_comparison.py) |
| [Big O Notation with Variations — A Logical Path to Understanding](https://python.plainenglish.io/big-o-notation-with-variations-a-logical-path-to-understand-different-situations-ff20cacb847c) · *Python in Plain English* | How algorithmic work grows, from constant time to factorial time, with real-world analogies and graphical intuition | **Read the article:** dedicated Big-O scripts are not yet included in this repository |

The repository also contains **additional learning labs** on attention, the Transformer pipeline, cross-entropy, and loss optimization. They complement the articles above and provide a foundation for future write-ups.

## What is inside?

### 1. Vector search and vector-database labs

| File | Focus |
| --- | --- |
| [`vector_search.py`](vector_search.py) | A small sentence corpus, hand-defined concept vectors, cosine ranking, controlled query expansion, CSV export, and optional plots |
| [`vector_service.py`](vector_service.py) | A more operational demonstration using **SQLite for document metadata** and **NumPy or optional FAISS** for vector retrieval, filtering, lifecycle operations, and benchmarks |

**Key takeaway:** A high similarity score is a mathematical observation, not proof that a retrieved passage answers the user's question. Retrieval quality also depends on representation, context, filtering, and evaluation.

### 2. Activation functions, attention, and a miniature Transformer

| File | Focus |
| --- | --- |
| [`mini_transformer.py`](mini_transformer.py) | Shared educational implementation of a tiny Transformer and its mathematical building blocks; imported by other labs |
| [`activation_playground.py`](activation_playground.py) | Compare activation outputs, approximate slopes, gates, and Softmax behavior |
| [`attention_step_by_step.py`](attention_step_by_step.py) | Inspect Query/Key/Value projections, attention scores, causal masking, and weighted value vectors |
| [`transformer_comparison.py`](transformer_comparison.py) | Compare different feed-forward activations in a fixed, **untrained** Transformer; optionally export results to CSV |
| [`sample_activation_values.csv`](sample_activation_values.csv) | Example numerical activation results |
| [`sample_comparison.csv`](sample_comparison.csv) | Example comparison results |

**Key takeaway:** Activation functions shape how features are transformed or gated. Softmax turns competing scores into a distribution; selecting an activation does not, by itself, make a model accurate or aligned with a business task.

### 3. Prediction, loss functions, and gradients

| File | Focus |
| --- | --- |
| [`prediction_loss_optimization_simulation.py`](prediction_loss_optimization_simulation.py) | From next-token prediction to cross-entropy loss and a simple optimization loop |
| [`cross_entropy_simulation.py`](cross_entropy_simulation.py) | Cross-entropy behavior |
| [`weighted_cross_entropy_simulation.py`](weighted_cross_entropy_simulation.py) | Weighted penalties for different types of error |
| [`focal_loss_simulation.py`](focal_loss_simulation.py) | How focal loss down-weights easier examples |
| [`label_smoothing_simulation.py`](label_smoothing_simulation.py) | How softened training targets affect the loss |
| [`loss_gradients_simulation.py`](loss_gradients_simulation.py) | How loss slopes guide parameter updates |

Several of these scripts generate **Matplotlib plots, PNG previews, or animated GIFs**, making the changes easier to follow.

## Quick start

**Requirements:** Python 3.10+ recommended and Git. A CPU is sufficient for these demonstrations; no GPU, API key, or hosted language model is needed.

```bash
# 1. Get the code
git clone https://github.com/piyasde/article_companion.git
cd article_companion

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# On Windows, activate with: .venv\Scripts\activate

# 3. Install the core numerical / visualization packages
python -m pip install --upgrade pip
python -m pip install numpy matplotlib pillow

# 4. Run your first experiment
python vector_search.py --plots
```

The vector-search experiment prints the original and expanded query rankings, writes `vector_lab_output/embeddings_and_scores.csv`, and — with `--plots` — generates charts in `vector_lab_output/`.

**Optional FAISS support:**

```bash
python -m pip install faiss-cpu
```

FAISS is useful for the optional indexing and approximate-nearest-neighbor experiments. The vector-database demonstration can also use the NumPy backend without FAISS. Python's built-in `sqlite3` module requires no separate installation.

## Try the experiments

### Experiment A — Similarity is not the same as relevance

```bash
python vector_search.py
python vector_search.py --plots
python vector_search.py --query "Can sunlight heat water?" --plots
```

**Observe:** How does changing the query affect the cosine scores and the top-ranked sentence? Then edit a concept, synonym, or sample sentence inside the script and compare the results.

### Experiment B — What a vector database adds

```bash
# Exact vector search with SQLite-backed document storage
python vector_service.py --backend numpy --plots

# Optional: use FAISS instead of the NumPy backend
python vector_service.py --backend faiss --plots

# Optional: compare FAISS index approaches on synthetic vectors
python vector_service.py --backend faiss --benchmark --bench-n 5000 --plots
```

**Observe:** How do metadata filtering, document updates, index choice, and approximate retrieval change system behavior? Files from this lab are written under `vector_medium_output/` by default. Its demonstration database is reset on each run, so **do not use that output directory for real data**.

### Experiment C — What activation functions actually change

```bash
python activation_playground.py
python attention_step_by_step.py --prompt "I like"
python transformer_comparison.py --all-prompts
python transformer_comparison.py --activation swiglu --trace
python transformer_comparison.py --all-prompts --csv activation_results.csv
```

**Observe:** Compare gate behavior, attention weights, and output probabilities. The Transformer is intentionally tiny and uses **hand-configured parameters rather than learned weights**; its output is a teaching demonstration, not a language-model benchmark.

### Experiment D — How a model learns from errors

```bash
python prediction_loss_optimization_simulation.py
python cross_entropy_simulation.py
python weighted_cross_entropy_simulation.py
python focal_loss_simulation.py
python label_smoothing_simulation.py
python loss_gradients_simulation.py
```

**Observe:** When a correct prediction becomes more likely, what happens to its loss? How do weighting, focal loss, or label smoothing change the penalty? The visualization scripts can write GIF/PNG files in the working directory or alongside their source file.

## A suggested learning path

1. **Begin with Big O** — learn how work and storage requirements grow with input size.
2. **Explore vector search** — represent information numerically and rank candidate matches.
3. **Move to vector-database operations** — add indexes, metadata, filters, and lifecycle management.
4. **Inspect activation functions** — understand how mathematical transformations affect neural features.
5. **Follow attention and the tiny Transformer** — connect Q, K, V, masking, and feed-forward computation.
6. **Study loss and gradients** — see how predictions can be evaluated and parameters updated.

For each experiment, try the same process: **predict the outcome → run the code → inspect the numbers or charts → change one variable → explain the difference.**

## Important boundaries

This repository is intended for **education and reproducible small-scale exploration**, not as a production-ready AI stack.

- The vector-search demonstration uses **manually defined semantic features**, not embeddings learned by a pretrained model. It is designed to make the mathematics visible.
- The miniature Transformer uses **fixed teaching weights**. It is not pretrained, fine-tuned, or suitable for real-world text generation.
- Synthetic benchmarks illustrate engineering trade-offs; they do not establish production latency, domain relevance, or end-to-end accuracy.
- The code examples favor clarity over completeness, scalability, security hardening, and extensive automated testing.

In practical applications, evaluate retrieval on representative queries, enforce access controls, measure failure cases, and test trade-offs with real workloads before choosing an architecture.

## Feedback and contributions

Questions, corrections, and learning-focused improvements are welcome. You can [open an issue](https://github.com/piyasde/article_companion/issues) or propose a pull request. Useful contributions include clearer comments, reproducible experiments, edge-case tests, and additional comparisons that keep the mathematics approachable.

If an experiment helped you, consider starring the repository so other learners can discover it.

## Author and articles

**Piyas De** — software engineering and applied-AI learning through mathematical intuition, practical Python, and real-life examples.

- [Medium profile and articles](https://medium.com/@piyas.de)
- [GitHub profile](https://github.com/piyasde)

---

*The goal is not to memorize more AI terminology. It is to understand enough of the underlying mathematics to ask better engineering questions.*

**License note:** This repository does not currently contain a `LICENSE` file. Please contact the author for reuse terms beyond those permitted by GitHub's platform terms until a license is added.
