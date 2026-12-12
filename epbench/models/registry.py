"""Checkpoint IDs and inference settings for Table 2."""

from pathlib import Path

# key: (encoder family, Hugging Face checkpoint, output dimension)
MODELS = {
    "ops_mm_2b": ("ops_mm", "OpenSearch-AI/Ops-MM-embedding-v1-2B", 1536),
    "unite_2b": ("unite", "friedrichor/Unite-Instruct-Qwen2-VL-2B", 1536),
    "gve_3b": ("gve", "Alibaba-NLP/GVE-3B", 2048),
    "qwen3_vl_2b": ("qwen3_vl", "Qwen/Qwen3-VL-Embedding-2B", 2048),
    "vlm2vec_v2": ("vlm2vec", "VLM2Vec/VLM2Vec-V2.0", 1536),
    "ops_mm_7b": ("ops_mm", "OpenSearch-AI/Ops-MM-embedding-v1-7B", 3584),
    "unite_7b": ("unite", "friedrichor/Unite-Instruct-Qwen2-VL-7B", 3584),
    "gve_7b": ("gve", "Alibaba-NLP/GVE-7B", 3584),
    "qwen3_vl_8b": ("qwen3_vl", "Qwen/Qwen3-VL-Embedding-8B", 4096),
    "lco_omni_3b": ("omni", "LCO-Embedding/LCO-Embedding-Omni-3B-2605", 2048),
    "nemotron_3b": ("omni", "nvidia/omni-embed-nemotron-3b", 2048),
    "lco_omni_7b": ("omni", "LCO-Embedding/LCO-Embedding-Omni-7B", 3584),
}


def model_config(
    key: str, weights: Path | None = None, *, audio=False, paired=False
) -> dict:
    def checkpoint(repo_id):
        return str(weights / repo_id.split("/")[-1]) if weights else repo_id

    family, repo_id, dim = MODELS[key]
    if audio and family != "omni":
        raise ValueError(f"{key} does not support audio input.")
    factor = 32 if family == "qwen3_vl" else 28
    config = {
        "family": family,
        "model_name": checkpoint(repo_id),
        "dim": dim,
        "fps": 1.0,
        "max_frames": 64,
        "min_pixels": 4 * factor**2,
        "max_pixels": 256 * factor**2,
        "total_pixels": 8192 * factor**2,
    }
    if paired and family in {"ops_mm", "qwen3_vl"}:
        config["total_pixels"] *= 2
    if family == "vlm2vec":
        config.update(
            model_name=checkpoint("Qwen/Qwen2-VL-2B-Instruct"),
            checkpoint_path=checkpoint(repo_id),
        )
    if family == "omni":
        config.update(
            omni_family="nv" if key == "nemotron_3b" else "qwen2_5_omni",
            use_audio=audio,
        )
    return config
