# EpisodicBench

Evaluate text-to-video retrieval on 17,739 episodic queries and a fixed gallery of 4,127 videos. Use the same evaluator for the full episodic benchmark, the paired caption comparison, and audio-enabled retrieval. Every run reports R@1 and R@5 (%) for each of the four query categories and overall.

[Paper](https://arxiv.org/abs/2612.14662) · [Dataset](https://huggingface.co/datasets/Vectora/EpisodicBench)

## Data

Provide the revised classified query JSON and a directory of MP4 videos. Each JSON record must contain the integer `global_index`, the string `video_id`, the English text `query_en`, and the `primaryCategory`. Video filenames must be `<video_id>.mp4`, either directly inside the video directory or in one level of subdirectories.

The evaluator aligns targets by video ID and reads the gallery from [candidate_ids.json](epbench/candidate_ids.json). Keep all 4,127 candidates, including the 117 videos that are distractors for every query.

## Installation

Use a Linux CUDA environment with BF16 and FlashAttention 2 support. The reported experiments used NVIDIA H20 GPUs. Install the common dependencies in a Python 3.12 environment:

```bash
pip install torch==2.8.0 torchvision==0.23.0
pip install -r requirements.txt
pip install flash-attn==2.8.3.post1 --no-build-isolation
```

Install the dependencies for the model you want to evaluate. Use separate environments for the two Transformers versions.

| Model keys | Additional packages |
| --- | --- |
| `qwen3_vl_2b`, `qwen3_vl_8b`, `ops_mm_2b`, `ops_mm_7b` | `pip install transformers==4.57.1` |
| `lco_omni_3b`, `lco_omni_7b`, `nemotron_3b` | `pip install transformers==4.57.1 qwen-omni-utils==0.0.9 librosa` |
| `unite_2b`, `unite_7b`, `gve_3b`, `gve_7b`, `vlm2vec_v2` | `pip install transformers==4.50.3 peft==0.15.2` |

For `vlm2vec_v2`, also install the source checkout used by its video backbone:

```bash
git clone https://github.com/TIGER-AI-Lab/VLM2Vec
git -C VLM2Vec checkout c52698b38986526ee2bab03050226a8849d89b43
export VLM2VEC_REPO="$PWD/VLM2Vec"
```

## Evaluate a model

```bash
python run_main_table.py \
  --model qwen3_vl_2b \
  --query-file /path/to/query_all_clsassified.json \
  --videos /path/to/videos > qwen3_vl_2b.json
```

Replace the example paths with your local dataset paths. Checkpoints load from Hugging Face by default. For local weights, add `--weights /path/to/checkpoints` and name each checkpoint directory after the final component of its [model ID](epbench/models/registry.py). VLM2Vec requires both the base model and its adapter.

### Choose the query text

| `--query-type` | Queries | Text source |
| --- | ---: | --- |
| `episodic` (default) | 17,739 | Revised JSON supplied via `--query-file` (alias `--annotations`) |
| `episodic-subset` | 1,000 | Episodic descriptions of the paired episodes |
| `full-caption` | 1,000 | Full captions for those same episodes |
| `short-caption` | 1,000 | Short captions for those same episodes |

Pass a local paired annotation file with `--query-file PATH` and select its text with `--query-type`. You can also place the file at `epbench/paired_queries.json` and omit `--query-file` for paired runs. Each record must contain `global_index`, `video_id`, and either `query_en` or the selected text field (`episodic`, `full_caption`, or `short_caption`). Records are aligned by ID. The [episode index](epbench/paired_episodes.json) supplies the category labels and target IDs for the comparison.

```bash
python run_main_table.py --model qwen3_vl_2b --videos /path/to/videos \
  --query-file /path/to/paired_queries.json --query-type full-caption
```

### Choose video with or without audio

Use `--audio` with `lco_omni_3b`, `lco_omni_7b`, or `nemotron_3b`. The default is `--no-audio`. With audio enabled, each video uses its original audio track if present. Videos without a track use their visual input, and all text queries use the same text-only encoder path.

```bash
python run_main_table.py --model nemotron_3b --videos /path/to/videos \
  --query-file /path/to/query_all_clsassified.json --audio > nemotron_audio.json
```

### Results and evaluation settings

A terminal table shows the query count, R@1, and R@5 for each category and the overall result. Percentages in the overall row are computed over all evaluated queries. Standard output contains the same metrics as JSON (`metrics.All` is the overall row), together with the selected model, query type, audio setting, and gallery size. Redirecting standard output as above saves the JSON while leaving the table visible.

Every mode uses the same 4,127 candidate videos and samples at 1 FPS with a maximum of 64 frames. Full-benchmark runs compare cosine scores rounded to float16 and assign equal ranks to ties. The paired comparison uses float32 scores and breaks ties by the gallery order in `candidate_ids.json`. It uses twice the main experiment's total pixel budget for the Ops-MM and Qwen3-VL families, matching the caption comparison.

The encoder implementations use model-specific processing from [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding), [UniTE](https://huggingface.co/friedrichor/Unite-Instruct-Qwen2-VL-2B), and [VLM2Vec](https://github.com/TIGER-AI-Lab/VLM2Vec).
