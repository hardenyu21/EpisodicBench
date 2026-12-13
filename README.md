<div align="center">
  <h2><a href="https://github.com/hardenyu21/EpisodicBench">EpisodicBench: Do Multimodal Embedding Models Really Understand Videos?</a></h2>
  <p>
    📑 <a href="https://arxiv.org/abs/2612.14662"><b>Paper</b></a>
    &nbsp; | &nbsp;
    🤗 <a href="https://huggingface.co/datasets/Vectora/EpisodicBench"><b>Hugging Face</b></a>
  </p>
</div>

## 🔎 Overview

**EpisodicBench** evaluates multimodal embedding models on **partially relevant video retrieval (PRVR)**. Given a query about a specific episode, the model retrieves the full video containing that episode.

The benchmark contains **4,127 videos** and **17,739 queries** covering Semantic Reasoning (SR), Temporal Understanding (TU), Discourse Understanding (DU), and Structured Understanding (SU).

<p align="center">
  <img src="./asset/pipeline.png" width="100%" alt="EpisodicBench construction pipeline from multimodal captioning to human verification">
</p>

**Dataset statistics.** The top row shows video duration, query interval length, and the fraction of each video covered by the query. The bottom row shows the 12 subcategories and the number of queries in each primary category.

<p align="center">
  <img src="./asset/statistics.png" width="100%" alt="Distributions of video duration, query interval length, and interval-to-video ratio">
</p>

<p align="center">
  <img src="./asset/taxonomy.png" width="42%" alt="Query taxonomy with four primary categories in the inner ring and twelve subcategories in the outer ring">
  <img src="./asset/primary_distribution.png" width="55%" alt="Query counts by category: SR 7,669, TU 5,816, DU 2,193, SU 2,061">
</p>

---

## 🛠️ Evaluation

### 1. Environment Setup

```bash
git clone https://github.com/hardenyu21/EpisodicBench.git
cd EpisodicBench
conda create -n episodicbench python=3.12 -y
conda activate episodicbench

pip install torch==2.8.0 torchvision==0.23.0
pip install -r requirements.txt transformers==4.57.1
pip install packaging ninja setuptools wheel
pip install flash-attn==2.8.3.post1 --no-build-isolation
```

### 2. Download EpisodicBench

```bash
hf download Vectora/EpisodicBench --repo-type dataset --local-dir ../EpisodicBench-data
```

The download includes the MP4 videos (about 249 GB) and both query files. The videos are ready for evaluation.

### 3. Evaluate a Model

Run **Qwen3-VL-Embedding-2B** on all 17,739 queries. The evaluator loads the checkpoint from Hugging Face and samples videos at 1 FPS with up to 64 frames per video.

```bash
python run_main_table.py \
  --model qwen3_vl_2b \
  --videos ../EpisodicBench-data/videos \
  --query-file ../EpisodicBench-data/queries/episodic.json \
  > results.json
```

The evaluator prints **R@1** and **R@5** by category and overall, and saves the scores to `results.json`.

<details>
<summary><b>Other models and checkpoints</b></summary>

| Models | `--model` |
| --- | --- |
| Qwen3-VL-Embedding | `qwen3_vl_2b`, `qwen3_vl_8b` |
| Ops-MM | `ops_mm_2b`, `ops_mm_7b` |
| UniTE | `unite_2b`, `unite_7b` |
| GVE | `gve_3b`, `gve_7b` |
| VLM2Vec | `vlm2vec_v2` |
| LCO-Embedding-Omni | `lco_omni_3b`, `lco_omni_7b` |
| Nemotron | `nemotron_3b` |

For local checkpoints, pass `--weights /path/to/checkpoints`. Use the final component of each [model ID](epbench/models/registry.py) as the folder name.

For **UniTE, GVE, and VLM2Vec**, use a separate environment with `transformers==4.50.3 peft==0.15.2` in place of `transformers==4.57.1` in step 1. **VLM2Vec** also requires the following source checkout.

```bash
git clone https://github.com/TIGER-AI-Lab/VLM2Vec
git -C VLM2Vec checkout c52698b38986526ee2bab03050226a8849d89b43
export VLM2VEC_REPO="$PWD/VLM2Vec"
```

</details>

<details>
<summary><b>Evaluation with and without audio</b></summary>

For LCO-Embedding-Omni and Nemotron, install the additional dependencies and select `--audio` or `--no-audio` (default).

```bash
pip install qwen-omni-utils==0.0.9 librosa
python run_main_table.py --model nemotron_3b --audio \
  --videos ../EpisodicBench-data/videos \
  --query-file ../EpisodicBench-data/queries/episodic.json
```

</details>

<details>
<summary><b>Episodic queries, full captions, and short captions</b></summary>

Compare all three query types on the same 1,000 episodes and 4,127 videos.

```bash
for query_type in episodic-subset full-caption short-caption; do
  python run_main_table.py --model qwen3_vl_8b \
    --videos ../EpisodicBench-data/videos \
    --query-file ../EpisodicBench-data/queries/paired_queries.json \
    --query-type "$query_type" > "${query_type}.json"
done
```

</details>

## 🔖 Evaluation Results

<p align="center">
  <img src="./asset/results.png" width="100%" alt="Video-only retrieval results for 12 models. Qwen3-VL-Embedding-8B achieves the highest overall R@1 (48.94%) and R@5 (77.14%).">
</p>

---

## 👍 Acknowledgements

We thank the authors of [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding), [UniTE](https://huggingface.co/friedrichor/Unite-Instruct-Qwen2-VL-2B), and [VLM2Vec](https://github.com/TIGER-AI-Lab/VLM2Vec) for their open-source implementations.

## 📑 Citation

```bibtex
@misc{huang2026episodicbench,
  title         = {{EpisodicBench}: Do Multimodal Embedding Models Really Understand Videos?},
  author        = {Huang, Yu and Yan, Yibo and Zhang, Jiejian and Huo, Jiahao and Cao, Yi and
                   Ou, Mingdong and Li, Jungang and Li, Hanqian and Hei, Yonghua and
                   Xiang, Haowen and Hu, Xuming},
  year          = {2026},
  eprint        = {2612.14662},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.14662}
}
```
