# EpisodicBench: Do Multimodal Embedding Models Really Understand Videos?

**AAAI 2027** · [Paper](https://arxiv.org/abs/2612.14662) · [Dataset](https://huggingface.co/datasets/Vectora/EpisodicBench) · [Quick start](#quick-start) · [Results](#main-results) · [Citation](#citation)

Yu Huang, Yibo Yan, Jiejian Zhang, Jiahao Huo, Yi Cao, Mingdong Ou, Jungang Li, Hanqian Li, Yonghua Hei, Haowen Xiang, Xuming Hu

EpisodicBench asks whether a model can find a video from a person's recollection of a specific moment. A viewer might remember what someone said, why an event happened, or how a situation changed. Given that description, the model ranks **4,127 full videos**. The benchmark contains **17,739 English queries** across four categories.

## One episode, three queries

In [episode 9920](https://huggingface.co/datasets/Vectora/EpisodicBench/blob/main/videos/videomme/pKaPg9ZJ88Q__s02.mp4) (00:45–00:50), two people are talking in a car. The captions describe the scene. The episodic query recalls what the woman says about her mother.

| Query type | Text | Target rank |
| --- | --- | ---: |
| Episodic | A woman describes her mother as someone who never rests, spending even her weekends cleaning the house. | 507 |
| Full caption | A young man and woman are sitting in the front seats of a car, talking and smiling as they drive down a road on a sunny day. | 1 |
| Short caption | A young man and woman sit in the front seats of a car, talking and smiling as they drive. | 1 |

These ranks come from Qwen3-VL-Embedding-8B on the paired evaluation. Across all **1,000 paired episodes**, its R@1 was **49.9%** for episodic queries, **56.2%** for full captions, and **52.4%** for short captions.

## Quick start

The following commands run Qwen3-VL-Embedding-2B on the full benchmark. Use Python 3.12 on Linux with a CUDA GPU that supports BF16 and FlashAttention 2. The paper reports results on NVIDIA H20 GPUs.

### Install

```bash
git clone https://github.com/hardenyu21/EpisodicBench.git
cd EpisodicBench
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt transformers==4.57.1
python -m pip install packaging ninja setuptools wheel
python -m pip install flash-attn==2.8.3.post1 --no-build-isolation
```

### Download the data

The videos occupy about **249 GB**. Run the following command from the repository root to download the videos and both query files into a sibling directory.

```bash
DATA="$PWD/../EpisodicBench-data"
hf download Vectora/EpisodicBench --repo-type dataset --local-dir "$DATA"
```

| Path under `$DATA` | Contents |
| --- | --- |
| `videos/<source>/<video_id>.mp4` | 4,127 videos in seven source directories |
| `queries/episodic.json` | 17,739 queries with target IDs, time intervals, categories, and subcategories |
| `queries/paired_queries.json` | Three descriptions for each of 1,000 episodes, linked to the full set by `global_index` |

All runs use the [same gallery](epbench/candidate_ids.json). Keep the 117 videos that serve only as distractors. If you already have the videos, set `DATA` to the dataset root and preserve the original filenames, including leading zeros.

### Evaluate a model

```bash
python run_main_table.py \
  --model qwen3_vl_2b \
  --videos "$DATA/videos" \
  --query-file "$DATA/queries/episodic.json" \
  > qwen3_vl_2b.json
```

The terminal shows recall for Semantic Reasoning, Temporal Understanding, Discourse Understanding, Structured Understanding, and Overall. The command saves the same results as JSON. Look under `metrics.All` for overall scores, computed across individual queries. For this model, the paper reports **45.01% R@1** and **72.67% R@5**.

## Main results

Table 2 evaluates all 17,739 queries with video only. R@1 and R@5 are the percentages of queries whose target video ranks first or in the top five, respectively. Use the second column as the `--model` argument.

| Model | Model key | R@1 (%) | R@5 (%) |
| --- | --- | ---: | ---: |
| Qwen3-VL-Embedding-8B | `qwen3_vl_8b` | **48.94** | **77.14** |
| Qwen3-VL-Embedding-2B | `qwen3_vl_2b` | 45.01 | 72.67 |
| omni-embed-nemotron-3B | `nemotron_3b` | 44.84 | 70.29 |
| Ops-MM-embedding-v1-7B | `ops_mm_7b` | 43.97 | 72.00 |
| Unite-Instruct-Qwen2-VL-7B | `unite_7b` | 39.15 | 68.52 |
| Ops-MM-embedding-v1-2B | `ops_mm_2b` | 36.22 | 63.66 |
| LCO-Embedding-Omni-7B | `lco_omni_7b` | 34.75 | 59.64 |
| LCO-Embedding-Omni-3B-2605 | `lco_omni_3b` | 32.44 | 57.06 |
| VLM2Vec-V2-2B | `vlm2vec_v2` | 30.76 | 57.02 |
| Unite-Instruct-Qwen2-VL-2B | `unite_2b` | 29.50 | 56.58 |
| GVE-7B | `gve_7b` | 17.44 | 38.12 |
| GVE-3B | `gve_3b` | 14.23 | 32.97 |

## Compare query types

Use the same [1,000 episodes](epbench/paired_episodes.json) for all three runs. The default `episodic` mode evaluates the full set. Select `episodic-subset` for the paired baseline.

```bash
for query_type in episodic-subset full-caption short-caption; do
  python run_main_table.py \
    --model qwen3_vl_8b \
    --videos "$DATA/videos" \
    --query-file "$DATA/queries/paired_queries.json" \
    --query-type "$query_type" \
    > "qwen3_vl_8b_${query_type}.json"
done
```

For a custom query file, keep the same 1,000 `global_index` and `video_id` pairs and supply your text in `query_en`. If the file also has a matching `episodic`, `full_caption`, or `short_caption` field, the evaluator uses that field first. The CLI accepts `--annotations` as an alias for `--query-file`.

## Compare video with and without audio

The three Omni models support `--audio`. The default is `--no-audio`. When audio is enabled, videos without an audio track use visual input only. Text queries follow the same encoding path in both runs.

```bash
python -m pip install qwen-omni-utils==0.0.9 librosa
for mode in no-audio audio; do
  python run_main_table.py \
    --model nemotron_3b \
    --videos "$DATA/videos" \
    --query-file "$DATA/queries/episodic.json" \
    "--$mode" > "nemotron_3b_${mode}.json"
done
```

## Model setup and evaluation details

- **Qwen3-VL and Ops-MM** use the quick-start environment. **LCO and Nemotron** also need the audio packages shown above, even for video-only runs.
- **UniTE, GVE, and VLM2Vec** use a separate environment. Follow the installation steps with `transformers==4.50.3 peft==0.15.2` in place of `transformers==4.57.1`. VLM2Vec also requires the source checkout below.
- **Checkpoints** load from Hugging Face by default. For local weights, pass `--weights /path/to/checkpoints`. Name each subdirectory after the last component of its [checkpoint ID](epbench/models/registry.py). VLM2Vec needs both `Qwen2-VL-2B-Instruct` and `VLM2Vec-V2.0`.

```bash
git clone https://github.com/TIGER-AI-Lab/VLM2Vec
git -C VLM2Vec checkout c52698b38986526ee2bab03050226a8849d89b43
export VLM2VEC_REPO="$PWD/VLM2Vec"
```

Videos are sampled uniformly at 1 FPS with a maximum of 64 frames. The evaluator ranks videos by the dot product of normalized text and video embeddings. The full evaluation rounds scores to float16 and assigns equal ranks to ties. The paired evaluation uses float32 scores, breaks ties by gallery order, and doubles the total pixel budget for Ops-MM and Qwen3-VL.

The encoders use model-specific processing from [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding), [UniTE](https://huggingface.co/friedrichor/Unite-Instruct-Qwen2-VL-2B), and [VLM2Vec](https://github.com/TIGER-AI-Lab/VLM2Vec).

## Citation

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
