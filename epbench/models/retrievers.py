"""Text and video encoders for the EpisodicBench main retrieval experiment."""

import contextlib
import io
import logging
import warnings
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

# qwen_vl_utils 读帧时的 INFO 日志关闭
logging.getLogger("qwen_vl_utils.vision_process").setLevel(logging.WARNING)


# ─────────────────────────────────────────────────────────────────────────────
# 抽象基类
# ─────────────────────────────────────────────────────────────────────────────


class BaseRetriever(ABC):
    """统一的 embedding retriever 接口.

    属性:
      dim        : embedding 维度
      normalize  : 是否 L2 归一化 (默认 True, 与论文一致)
    """

    dim: int
    normalize: bool = True

    @abstractmethod
    def encode_queries(self, captions: list[str], batch_size: int = 16) -> np.ndarray:
        """批量编码文本 query, 返回 (N, D) L2-normalized."""

    @abstractmethod
    def encode_videos(self, video_paths: list[str], batch_size: int = 1) -> np.ndarray:
        """批量编码视频, 返回 (N, D) L2-normalized."""


# ─────────────────────────────────────────────────────────────────────────────
# Qwen3-VL-Embedding
# ─────────────────────────────────────────────────────────────────────────────


class Qwen3VLRetriever(BaseRetriever):
    """Qwen3-VL embedding encoder with separate query and video instructions."""

    QUERY_INSTRUCTION = "Find a video that matches the description."
    VIDEO_INSTRUCTION = "Represent the video for retrieval."

    def __init__(
        self,
        model_name: str,
        normalize: bool = True,
        fps: float = 1.0,
        max_frames: int = 64,
        min_pixels: int = 4 * 32 * 32,
        max_pixels: int = 256 * 32 * 32,
        total_pixels: int = 8192 * 32 * 32,
        max_length: int = 8192,
        **_: Any,
    ):
        self.normalize = normalize
        # Qwen3VLEmbedder 是官方提供的封装, 内部完成抽帧 + forward + pooling + L2 norm
        from epbench.models.qwen3_vl_embedding import Qwen3VLEmbedder

        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_name,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            fps=fps,
            max_frames=max_frames,
            num_frames=max_frames,
            total_pixels=total_pixels,
            max_length=max_length,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )

    def encode_queries(self, captions: list[str], batch_size: int = 16) -> np.ndarray:
        """文本 query 批量编码.

        最后一个不满 batch_size 的 batch 用首条 query 填充到 batch_size,
        消除 padding 数量差异对 embedding 的潜在影响 (与 Qwen3-VL-Embedding 官方
        推理代码一致).
        """
        all_embeds = []
        for i in tqdm(range(0, len(captions), batch_size), desc="[Qwen3VL] queries"):
            batch = captions[i : i + batch_size]
            real_len = len(batch)
            if real_len < batch_size:
                batch = batch + [batch[0]] * (batch_size - real_len)
            inputs = [{"text": c, "instruction": self.QUERY_INSTRUCTION} for c in batch]
            with contextlib.redirect_stderr(io.StringIO()):
                embs = self.embedder.process(inputs, normalize=self.normalize)
            all_embeds.append(embs[:real_len].cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)

    def encode_videos(self, video_paths: list[str], batch_size: int = 1) -> np.ndarray:
        """视频逐条编码 (batch_size=1, 显存约束)."""
        all_embeds = []
        for i in tqdm(range(0, len(video_paths), batch_size), desc="[Qwen3VL] videos"):
            inputs = [
                {"video": p, "instruction": self.VIDEO_INSTRUCTION}
                for p in video_paths[i : i + batch_size]
            ]
            with contextlib.redirect_stderr(io.StringIO()):
                embs = self.embedder.process(inputs, normalize=self.normalize)
            all_embeds.append(embs.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# VLM2Vec V2.0
# ─────────────────────────────────────────────────────────────────────────────


class VLM2VecV2Retriever(BaseRetriever):
    """VLM2Vec-V2.0: Qwen2-VL-2B-Instruct + LoRA.

    使用 VLM2Vec 的 Qwen2-VL backbone 和 LoRA 权重. 需要把 VLM2Vec 仓库根加入 sys.path
    (通过环境变量 VLM2VEC_REPO 指定, 默认 ./VLM2Vec).
    """

    def __init__(
        self,
        model_name: str,
        checkpoint_path: str,
        normalize: bool = True,
        fps: float = 1.0,
        max_frames: int = 64,
        min_pixels: int = 4 * 28 * 28,
        max_pixels: int = 256 * 28 * 28,
        total_pixels: int = 8192 * 28 * 28,
        **_: Any,
    ):
        import os
        import sys

        vlm2vec_repo = os.environ.get("VLM2VEC_REPO", "./VLM2Vec")
        sys.path.insert(0, vlm2vec_repo)

        from peft import PeftModel
        from qwen_vl_utils import process_vision_info
        from src.model.vlm_backbone.qwen2_vl import (
            Qwen2VLForConditionalGeneration,
            Qwen2VLImageProcessor,
            Qwen2VLProcessor,
        )
        from src.model.vlm_backbone.qwen2_vl.tokenization_qwen2_fast import (
            Qwen2TokenizerFast,
        )
        from transformers import AutoConfig

        self.fps, self.max_frames = fps, max_frames
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.total_pixels = total_pixels
        self._process_vision_info = process_vision_info
        self._video_token = "<|video_pad|>"
        size = {"shortest_edge": 4 * 28**2, "longest_edge": 1280 * 28**2}
        self.processor = Qwen2VLProcessor.from_pretrained(
            checkpoint_path,
            size=size,
            image_processor=Qwen2VLImageProcessor.from_pretrained(
                checkpoint_path, size=size
            ),
            tokenizer=Qwen2TokenizerFast.from_pretrained(checkpoint_path),
        )
        config = AutoConfig.from_pretrained(model_name)
        config._attn_implementation = "flash_attention_2"
        config.vision_config._attn_implementation = "flash_attention_2"
        base = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            config=config,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
        adapter = PeftModel.from_pretrained(base, checkpoint_path)
        self.model = adapter.merge_and_unload().to("cuda", dtype=torch.bfloat16).eval()

    def _embed(self, inputs):
        # Both modalities are encoded one example at a time, without padding.
        output = self.model(**inputs, return_dict=True, output_hidden_states=True)
        return torch.nn.functional.normalize(output.hidden_states[-1][:, -1], dim=-1)

    @torch.no_grad()
    def encode_queries(self, captions: list[str], batch_size: int = 16) -> np.ndarray:
        """裸 query string, 无 instruction 前缀 (与 VLM2Vec-V2.0 官方 demo 一致)."""
        all_embeds = []
        for cap in tqdm(captions, desc="[VLM2Vec] queries"):
            inputs = self.processor(text=cap, images=None, return_tensors="pt")
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            reps = self._embed(inputs)
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)

    @torch.no_grad()
    def encode_videos(self, video_paths: list[str], batch_size: int = 1) -> np.ndarray:
        """视频逐条编码, prompt 用 '<|video_pad|> Represent the given video.'."""
        all_embeds = []
        for path in tqdm(video_paths, desc="[VLM2Vec] videos"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": path,
                            "fps": self.fps,
                            "max_frames": self.max_frames,
                            "min_pixels": self.min_pixels,
                            "max_pixels": self.max_pixels,
                            "total_pixels": self.total_pixels,
                        },
                        {"type": "text", "text": "Describe this video."},
                    ],
                }
            ]
            with contextlib.redirect_stderr(io.StringIO()):
                _, video_inputs = self._process_vision_info(messages)
            inputs = self.processor(
                text=f"{self._video_token} Represent the given video.",
                videos=video_inputs,
                return_tensors="pt",
            )
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            inputs["pixel_values_videos"] = inputs["pixel_values_videos"].unsqueeze(0)
            inputs["video_grid_thw"] = inputs["video_grid_thw"].unsqueeze(0)
            reps = self._embed(inputs)
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Ops-MM-embedding-v1 (last token pooling)
# ─────────────────────────────────────────────────────────────────────────────


class OpsMMRetriever(BaseRetriever):
    """Ops-MM-embedding-v1-2B/7B (Qwen2-VL finetune)."""

    QUERY_INSTRUCTION = "Find a video that matches the description."
    VIDEO_INSTRUCTION = "Represent the video for retrieval."
    VIDEO_TOKEN = "<|video_pad|>"

    def __init__(
        self,
        model_name: str,
        normalize: bool = True,
        fps: float = 1.0,
        max_frames: int = 64,
        min_pixels: int = 4 * 28 * 28,
        max_pixels: int = 256 * 28 * 28,
        total_pixels: int = 8192 * 28 * 28,
        **_: Any,
    ):
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*fast processor.*")
        from qwen_vl_utils import process_vision_info
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._process_vision_info = process_vision_info
        self.normalize = normalize
        self.fps, self.max_frames = fps, max_frames
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.total_pixels = total_pixels
        self.processor = AutoProcessor.from_pretrained(
            model_name, min_pixels=min_pixels, max_pixels=max_pixels
        )
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        ).eval()

    def _pool(self, hidden_states: torch.Tensor) -> torch.Tensor:
        reps = hidden_states[:, -1, :]
        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps

    def _build_prompt(self, instruction: str, content: str = "") -> str:
        return (
            f"<|im_start|>system\n{instruction}<|im_end|>\n"
            f"<|im_start|>user\n{content}<|im_end|>\n"
            f"<|im_start|>assistant\n<|endoftext|>"
        )

    @torch.no_grad()
    def encode_queries(self, captions: list[str], batch_size: int = 16) -> np.ndarray:
        all_embeds = []
        for i in tqdm(range(0, len(captions), batch_size), desc="[OpsMM] queries"):
            batch = captions[i : i + batch_size]
            prompts = [self._build_prompt(self.QUERY_INSTRUCTION, c) for c in batch]
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            out = self.model(**inputs, output_hidden_states=True)
            reps = self._pool(out.hidden_states[-1])
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)

    @torch.no_grad()
    def encode_videos(self, video_paths: list[str], batch_size: int = 1) -> np.ndarray:
        all_embeds = []
        for path in tqdm(video_paths, desc="[OpsMM] videos"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": path,
                            "fps": self.fps,
                            "max_frames": self.max_frames,
                            "min_pixels": self.min_pixels,
                            "max_pixels": self.max_pixels,
                            "total_pixels": self.total_pixels,
                        },
                        {"type": "text", "text": self.VIDEO_INSTRUCTION},
                    ],
                }
            ]
            with contextlib.redirect_stderr(io.StringIO()):
                _, video_inputs = self._process_vision_info(messages)
            prompt = self._build_prompt(
                self.VIDEO_INSTRUCTION, f"{self.VIDEO_TOKEN} {self.VIDEO_INSTRUCTION}"
            )
            inputs = self.processor(
                text=[prompt], videos=video_inputs, return_tensors="pt", padding=True
            )
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            out = self.model(**inputs, output_hidden_states=True)
            reps = self._pool(out.hidden_states[-1])
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# GVE (Qwen2.5-VL finetune)
# ─────────────────────────────────────────────────────────────────────────────


class GVERetriever(BaseRetriever):
    """GVE-3B/7B, last token pooling, 带 system prompt."""

    QUERY_INSTRUCTION = "Find a video that matches the description."
    VIDEO_INSTRUCTION = "Describe this video."

    def __init__(
        self,
        model_name: str,
        normalize: bool = True,
        fps: float = 1.0,
        max_frames: int = 64,
        min_pixels: int = 4 * 28 * 28,
        max_pixels: int = 256 * 28 * 28,
        total_pixels: int = 8192 * 28 * 28,
        **_: Any,
    ):
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*fast processor.*")
        from qwen_vl_utils import process_vision_info
        from transformers import AutoModel, AutoProcessor

        self._process_vision_info = process_vision_info
        self.normalize = normalize
        self.fps, self.max_frames = fps, max_frames
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.total_pixels = total_pixels
        self.processor = AutoProcessor.from_pretrained(
            model_name, trust_remote_code=True, use_fast=True
        )
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        ).eval()

    def _embed(self, inputs: dict[str, torch.Tensor]) -> np.ndarray:
        with torch.no_grad():
            outputs = self.model(**inputs)
        reps = outputs["last_hidden_state"][:, -1, :]
        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps.cpu().float().numpy()

    @staticmethod
    def _build_messages(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": content},
        ]

    def encode_queries(self, captions: list[str], batch_size: int = 16) -> np.ndarray:
        all_embeds = []
        for i in tqdm(range(0, len(captions), batch_size), desc="[GVE] queries"):
            batch = captions[i : i + batch_size]
            msgs = [self._build_messages([{"type": "text", "text": c}]) for c in batch]
            texts = [
                self.processor.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True
                )
                for m in msgs
            ]
            inputs = self.processor(text=texts, return_tensors="pt", padding=True).to(
                "cuda"
            )
            all_embeds.append(self._embed(inputs))
        return np.concatenate(all_embeds, axis=0)

    def encode_videos(self, video_paths: list[str], batch_size: int = 1) -> np.ndarray:
        all_embeds = []
        for path in tqdm(video_paths, desc="[GVE] videos"):
            messages = self._build_messages(
                [
                    {
                        "type": "video",
                        "video": path,
                        "fps": self.fps,
                        "max_frames": self.max_frames,
                        "min_pixels": self.min_pixels,
                        "max_pixels": self.max_pixels,
                        "total_pixels": self.total_pixels,
                    },
                    {"type": "text", "text": self.VIDEO_INSTRUCTION},
                ]
            )
            texts = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            _, video_inputs, video_kwargs = self._process_vision_info(
                messages, return_video_kwargs=True
            )
            inputs = self.processor(
                text=[texts],
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
                **video_kwargs,
            ).to("cuda")
            all_embeds.append(self._embed(inputs))
        return np.concatenate(all_embeds, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Unite (Qwen2-VL finetune, prompt 末尾加 <|endoftext|>)
# ─────────────────────────────────────────────────────────────────────────────


class UniteRetriever(BaseRetriever):
    """Unite-Instruct-Qwen2-VL-2B/7B.

    使用 Unite 官方 modeling_unite.py 中的 UniteQwen2VL 类 (trust_remote_code).
    forward 内已做 L2 normalize, 直接返回 normalized embedding.
    """

    VIDEO_INSTRUCTION = "\nSummary above video in one word:"
    QUERY_INSTRUCTION = "\nSummary above sentence in one word:"

    def __init__(
        self,
        model_name: str,
        normalize: bool = True,
        fps: float = 1.0,
        max_frames: int = 64,
        min_pixels: int = 4 * 28 * 28,
        max_pixels: int = 256 * 28 * 28,
        total_pixels: int = 8192 * 28 * 28,
        **_: Any,
    ):
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*fast processor.*")
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor

        from epbench.models.modeling_unite import UniteQwen2VL

        self._process_vision_info = process_vision_info
        self.fps, self.max_frames = fps, max_frames
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.total_pixels = total_pixels
        self.processor = AutoProcessor.from_pretrained(
            model_name, min_pixels=min_pixels, max_pixels=max_pixels
        )
        self.processor.tokenizer.padding_side = "left"
        self.model = UniteQwen2VL.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        ).eval()

    def _make_inputs(self, messages: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """messages → processor inputs, prompt 末尾追加 <|endoftext|> (Unite 约定)."""
        text = (
            self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            + "<|endoftext|>"
        )
        image_inputs, video_inputs = self._process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        return {k: v.to("cuda") for k, v in inputs.items()}

    def encode_queries(self, captions: list[str], batch_size: int = 16) -> np.ndarray:
        all_embeds = []
        for cap in tqdm(captions, desc="[Unite] queries"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": cap},
                        {"type": "text", "text": self.QUERY_INSTRUCTION},
                    ],
                }
            ]
            with torch.no_grad():
                reps = self.model(**self._make_inputs(messages))
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)

    def encode_videos(self, video_paths: list[str], batch_size: int = 1) -> np.ndarray:
        all_embeds = []
        for path in tqdm(video_paths, desc="[Unite] videos"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": path,
                            "fps": self.fps,
                            "max_frames": self.max_frames,
                            "min_pixels": self.min_pixels,
                            "max_pixels": self.max_pixels,
                            "total_pixels": self.total_pixels,
                        },
                        {"type": "text", "text": self.VIDEO_INSTRUCTION},
                    ],
                }
            ]
            with torch.no_grad():
                reps = self.model(**self._make_inputs(messages))
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# OmniLLM (LCO-Embedding-Omni / omni-embed-nemotron), 支持 audio 开关
# ─────────────────────────────────────────────────────────────────────────────


class OmniRetriever(BaseRetriever):
    """Audio-optional retrieval with LCO last-token or Nemotron mean pooling."""

    def __init__(
        self,
        model_name: str,
        omni_family: str = "qwen2_5_omni",
        use_audio: bool = False,
        normalize: bool = True,
        fps: float = 1.0,
        max_frames: int = 64,
        min_pixels: int = 4 * 28 * 28,
        max_pixels: int = 256 * 28 * 28,
        total_pixels: int = 8192 * 28 * 28,
        **_: Any,
    ):
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", message=".*fast processor.*")
        warnings.filterwarnings("ignore", message=".*System prompt modified.*")
        from qwen_omni_utils import process_mm_info
        from transformers import AutoProcessor

        self._process_mm_info = process_mm_info

        self.model_name = model_name
        self.use_audio = use_audio
        self.normalize = normalize
        self.fps, self.max_frames = fps, max_frames
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        self.total_pixels = total_pixels
        self.family = omni_family
        self._infer_instruction()

        if self.family == "nv":
            self._load_nv()
            self.processor = AutoProcessor.from_pretrained(
                model_name, trust_remote_code=True
            )
        else:
            self._load_qwen2_5_omni()
            self.processor = AutoProcessor.from_pretrained(model_name)
        self.processor.tokenizer.padding_side = "left"

    def _infer_instruction(self):
        """LCO-Embedding-Omni 官方推荐 video/text 末尾加 'Summarize the above X in one word:'.
        其他 omni (e5/nemotron) 官方 demo 不加 instruction.
        """
        if self.family == "qwen2_5_omni":
            self.video_instruction = "\nSummarize the above video in one word:"
            self.query_template = "{}\nSummarize the above text in one word:"
        else:
            self.video_instruction = ""
            self.query_template = "{}"

    def _load_qwen2_5_omni(self):
        """Load the published LCO thinker checkpoint."""
        from transformers import Qwen2_5OmniThinkerForConditionalGeneration

        self.model = (
            Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                self.model_name,
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            )
            .to(self._device())
            .eval()
        )
        self.model.padding_side = "left"

    def _load_nv(self):
        """加载 NVOmniEmbedModel (omni-embed-nemotron), trust_remote_code."""
        from transformers import AutoModel

        self.model = (
            AutoModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                trust_remote_code=True,
            )
            .to(self._device())
            .eval()
        )
        self.model.padding_side = "left"

    @staticmethod
    def _device():
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _build_video_message(self, video_path: str) -> list[dict[str, Any]]:
        content = [
            {
                "type": "video",
                "video": video_path,
                "fps": self.fps,
                "max_frames": self.max_frames,
                "min_pixels": self.min_pixels,
                "max_pixels": self.max_pixels,
                "total_pixels": self.total_pixels,
            }
        ]
        if self.video_instruction:
            content.append({"type": "text", "text": self.video_instruction})
        return [{"role": "user", "content": content}]

    def _build_text_message(self, text: str) -> list[dict[str, Any]]:
        return [
            {
                "role": "user",
                "content": [{"type": "text", "text": self.query_template.format(text)}],
            }
        ]

    @torch.no_grad()
    def _encode_message(
        self, message: list[dict[str, Any]], use_audio: bool
    ) -> torch.Tensor:
        """单条 message → (1, D) L2-normed embedding, 按 family 分支."""
        if self.family == "nv":
            return self._encode_nv(message, use_audio)
        return self._encode_qwen2_5_omni(message, use_audio)

    @torch.no_grad()
    def _encode_qwen2_5_omni(self, message, use_audio: bool) -> torch.Tensor:
        """Qwen2.5-Omni-Thinker 编码, last-token pooling.

        apply_chat_template 返回 str 后追加 'averylongword' 防止 left-pad 时
        last token 落在 pad 上 ( trick 来自 Qwen-Omni 官方 demo).
        """
        text = (
            self.processor.apply_chat_template(
                message, tokenize=False, add_generation_prompt=True
            )
            + "averylongword"
        )
        audio_inputs, image_inputs, video_inputs = self._process_mm_info(
            message, use_audio_in_video=use_audio
        )
        inputs = self.processor(
            text=text,
            audio=audio_inputs,
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding="longest",
            use_audio_in_video=use_audio,
        )
        inputs = {k: v.to(self._device()) for k, v in inputs.items()}
        cache_position = torch.arange(
            0, inputs["input_ids"].shape[1], device=self._device()
        )
        inputs = self.model.prepare_inputs_for_generation(
            **inputs, use_cache=True, cache_position=cache_position
        )
        out = self.model(**inputs, return_dict=True, output_hidden_states=True)
        reps = out.hidden_states[-1][:, -1]
        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps

    @torch.no_grad()
    def _encode_nv(self, message, use_audio: bool) -> torch.Tensor:
        """NVOmniEmbedModel 编码, attention_mask 加权 mean pooling."""
        text = self.processor.apply_chat_template(
            message, add_generation_prompt=False, tokenize=False
        )
        audio_inputs, image_inputs, video_inputs = self._process_mm_info(
            message, use_audio_in_video=use_audio
        )
        inputs = self.processor(
            text=text,
            audio=audio_inputs,
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            text_kwargs={"truncation": True, "padding": True, "max_length": 204800},
            videos_kwargs={
                "min_pixels": self.min_pixels,
                "max_pixels": self.max_pixels,
                "use_audio_in_video": use_audio,
            },
            audio_kwargs={"max_length": 2048000},
        )
        inputs = {k: v.to(self._device()) for k, v in inputs.items()}
        out = self.model(**inputs, output_hidden_states=True, return_dict=True)
        last_hidden = out.hidden_states[-1]
        attn = inputs["attention_mask"]
        masked = last_hidden.masked_fill(~attn[..., None].bool(), 0.0)
        reps = masked.sum(dim=1) / attn.sum(dim=1)[..., None]
        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps

    def encode_queries(self, captions: list[str], batch_size: int = 16) -> np.ndarray:
        all_embeds = []
        for cap in tqdm(captions, desc=f"[Omni:{self.family}] queries"):
            msg = self._build_text_message(cap)
            reps = self._encode_message(msg, use_audio=False)
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)

    def encode_videos(self, video_paths: list[str], batch_size: int = 1) -> np.ndarray:
        all_embeds = []
        for p in tqdm(video_paths, desc=f"[Omni:{self.family}] videos"):
            msg = self._build_video_message(p)
            use_audio = False
            if self.use_audio:
                import av

                with av.open(p) as container:
                    use_audio = bool(container.streams.audio)
            reps = self._encode_message(msg, use_audio=use_audio)
            all_embeds.append(reps.cpu().float().numpy())
        return np.concatenate(all_embeds, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# 工厂
# ─────────────────────────────────────────────────────────────────────────────


def build_retriever(cfg: dict[str, Any]) -> BaseRetriever:
    """Construct a Table 2 encoder from the model registry."""
    family = cfg["family"]
    cls = {
        "qwen3_vl": Qwen3VLRetriever,
        "vlm2vec": VLM2VecV2Retriever,
        "ops_mm": OpsMMRetriever,
        "gve": GVERetriever,
        "unite": UniteRetriever,
        "omni": OmniRetriever,
    }.get(family)
    if cls is None:
        raise ValueError(f"unknown family: {family}")
    kwargs = {key: value for key, value in cfg.items() if key not in {"family", "dim"}}
    return cls(**kwargs)
