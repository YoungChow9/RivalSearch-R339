# RivalSearch R339

YoungChow9 · supervised English retrieval · version 0.1.0rc1

RivalSearch searches the full text corpus supplied to MTEB. Two encoders find answers and compare each candidate with a bank of titles from the FiQA training split. A supervised ranker uses these features, including regularized whitening computed from the input corpus. A causal language model scores the query title given each of four replies. The residual models refine ranks two through ten. This implementation supplies index and search for plain-text retrieval. It does not expose a general embedding function or accept precomputed candidates.

## Training and evaluation history

Training used 5,500 FiQA2018 train queries and relevance judgments. Declare training_datasets={"FiQA2018"}. The development process included at least eleven evaluations on the same 648 test queries through R339. We inspected judgments and errors, compared prompts and length limits, and used test results to retain baselines and decide which system to report. After R339 we also ran another variant on these queries. The resulting scores are exploratory and do not estimate performance on untouched questions. Inference has no access to relevance judgments on the evaluation split. The bank loader reads only the training IDs and keeps their texts from the original BEIR archive.

An internal R339 run with MTEB 2.23.0 scored 0.88021 nDCG@10. This historical figure is neither an official listing nor a new measurement of this package. The package changes resource allocation, distribution and verification while retaining the ranking weights and score computation. On the 500 FiQA development queries, two entry points for the packaged implementation returned the same top 1,000 lists (nDCG@10 of 0.87233). The top ten differed from an earlier cache on 157 queries. Transfer checks on Money did not establish a consistent gain. See [the full public disclosure](https://github.com/embeddings-benchmark/mteb/discussions/6590). No zero-shot claim is made. The base models may also have prior exposure.

## Installation on Linux

Use Python 3.12 and a CUDA-enabled PyTorch 2.7 installation. The reference hardware is four otherwise idle 80 GB A100 GPUs. Allow at least 110 GB for external models and 35 GB for scratch space. Install the package in a dedicated environment with `python -m pip install . mteb==2.28.20`. Run `python test_package.py` before using the GPUs. Python assertions must be enabled.

Obtain [BEIR fiqa.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip) from the benchmark authors. Run `python prepare_assets.py --root /your/assets --archive /your/fiqa.zip` to validate all local assets. Add `--download` only if you intend to fetch the three model snapshots. Review the upstream Giga Python implementation before executing it. Full-file digests are checked. The package contains no base checkpoints, corpus, query text, qrels, retrieval outputs or identity maps.

Set CUDA_VISIBLE_DEVICES to the explicitly assigned numeric GPU indices in PCI order, WORKERS to their count (1–4), FIQA_ARCHIVE to the original archive, GIGA_PATH to the giga229 directory, QWEN_PATH to the qwen4 directory and TITLE_PATH to the title32 directory. SCRATCH may point to a writable temporary directory. The supplied checker uses these directory names under its root. The package is installed from this checkout. The model registration is a separate contribution to MTEB. To run with that registration, install the MTEB branch containing the adapter in the same environment. With the paths and GPU allocation above, use a fresh results directory and the default test split.

```python
import mteb

model = mteb.get_model("YoungChow9/RivalSearch-R339", revision="0.1.0rc1")
task = mteb.get_task("FiQA2018")
mteb.evaluate(model, tasks=[task], cache=mteb.ResultCache(cache_path="r339-results"),
              co2_tracker=False, raise_error=True)
```

For a standalone installation without the MTEB registration, load the same search implementation with `from rival_search import load` followed by `model = load()`. The package does not include evaluation results.

## Scope and distribution

The model is designed for financial forum questions, flat text documents with empty titles and a large corpus. It excludes identical query and document IDs. The 32B stage requires question lengths of 1–256 tokens. The full pipeline has substantial latency and GPU requirements. It may demote useful answers that were not labeled. The author makes the RivalSearch implementation and ranking weights available for reproducibility. No separate redistribution license is granted for these files. The external models and data remain subject to their own terms.

External dependencies include [Giga-Embeddings-instruct](https://huggingface.co/ai-sage/Giga-Embeddings-instruct), [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B), [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct) and [FiQA2018](https://huggingface.co/datasets/mteb/fiqa). The exact revisions and digests are in the asset checker and the package manifests.
