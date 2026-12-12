"""Evaluate text-to-video retrieval on the complete EpisodicBench gallery."""

import argparse
import contextlib
import json
import os
import sys
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np

from epbench.models.registry import MODELS, model_config

CANDIDATES = Path(__file__).resolve().parent / "epbench" / "candidate_ids.json"
PAIRED_QUERIES = CANDIDATES.with_name("paired_queries.json")
PAIRED_TYPES = {
    "episodic-subset": "episodic",
    "full-caption": "full_caption",
    "short-caption": "short_caption",
}
CATEGORIES = (
    "Semantic Reasoning",
    "Temporal Understanding",
    "Discourse Understanding",
    "Structured Understanding",
)


def load_queries(annotations, query_type):
    if query_type in PAIRED_TYPES:
        reference = json.loads(
            CANDIDATES.with_name("paired_episodes.json").read_text(encoding="utf-8")
        )
        path = annotations or PAIRED_QUERIES
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing query file at {path}. Supply the paired annotations with --query-file."
            )
        records = json.loads(path.read_text(encoding="utf-8"))
        by_id = {row["global_index"]: row for row in records}
        if len(records) != len(reference) or by_id.keys() != {
            r["global_index"] for r in reference
        }:
            raise ValueError(
                "Expected the 1,000 distinct query IDs from the paired comparison."
            )
        rows = []
        for ref in reference:
            row = by_id[ref["global_index"]]
            if (
                row["video_id"] != ref["video_id"]
                or row.get("primaryCategory", ref["primaryCategory"])
                != ref["primaryCategory"]
            ):
                raise ValueError(
                    f"Incorrect target or category for query {ref['global_index']}."
                )
            phrase = row.get(PAIRED_TYPES[query_type], row.get("query_en"))
            if not isinstance(phrase, str) or not phrase.strip():
                raise ValueError(
                    f"Missing {query_type} text for query {ref['global_index']}."
                )
            rows.append(
                {
                    "global_index": ref["global_index"],
                    "video_id": ref["video_id"],
                    "primaryCategory": ref["primaryCategory"],
                    "query_en": phrase,
                }
            )
        return rows
    if annotations is None:
        raise ValueError("The full episodic evaluation requires --query-file.")
    rows = json.loads(annotations.read_text(encoding="utf-8"))
    rows.sort(key=lambda row: row["global_index"])
    if [row["global_index"] for row in rows] != list(range(17739)):
        raise ValueError("Expected 17,739 unique query indices (0 through 17738).")
    for row in rows:
        if row["primaryCategory"] not in CATEGORIES or not row["query_en"].strip():
            raise ValueError(f"Invalid annotation for query {row['global_index']}")
    expected_counts = dict(zip(CATEGORIES, (7669, 5816, 2193, 2061)))
    if Counter(row["primaryCategory"] for row in rows) != expected_counts:
        raise ValueError("Category counts differ from the revised Table 2 annotations.")
    return rows


def load_benchmark(annotations, video_dir, query_type="episodic"):
    rows = load_queries(annotations, query_type)
    ids = json.loads(CANDIDATES.read_text())
    if query_type == "episodic":
        ids.sort()
    index = {vid: i for i, vid in enumerate(ids)}
    if len(ids) != 4127 or len(index) != len(ids):
        raise ValueError("Invalid Table 2 candidate ID list.")
    if any(row["video_id"] not in index for row in rows):
        raise ValueError("A target video is missing from the candidate gallery.")
    paths = {}
    video_dir = video_dir.resolve()
    # Dataset directories may be mounted or symlinked individually.
    for path in chain(video_dir.glob("*.mp4"), video_dir.glob("*/*.mp4")):
        if path.stem in index:
            if path.stem in paths:
                raise ValueError(
                    f"Multiple videos for {path.stem}: {paths[path.stem]}, {path}"
                )
            paths[path.stem] = path
    missing = sorted(index.keys() - paths.keys())
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} candidate videos, including {missing[:5]}"
        )
    targets = np.array([index[row["video_id"]] for row in rows])
    return rows, [str(paths[vid]) for vid in ids], targets


def compute_ranks(queries, videos, targets, paired=False):
    """Apply the score precision and tie rule of the selected experiment."""
    ranks = np.empty(len(queries), dtype=np.int32)
    for start in range(0, len(queries), 256):
        stop = min(start + 256, len(queries))
        scores = queries[start:stop] @ videos.T
        if not paired:
            scores = scores.astype(np.float16)
        correct = scores[np.arange(stop - start), targets[start:stop]]
        higher = scores > correct[:, None]
        if paired:
            higher |= (scores == correct[:, None]) & (
                np.arange(len(videos)) < targets[start:stop, None]
            )
        ranks[start:stop] = 1 + higher.sum(axis=1)
    return ranks


def recall(ranks):
    return {
        "queries": len(ranks),
        **{f"R@{k}": float(np.mean(ranks <= k) * 100) for k in (1, 5)},
    }


def summarize(rows, ranks):
    labels = np.asarray([row["primaryCategory"] for row in rows])
    return {
        **{category: recall(ranks[labels == category]) for category in CATEGORIES},
        "All": recall(ranks),
    }


def evaluate(args):
    paired = args.query_type in PAIRED_TYPES
    config = model_config(args.model, args.weights, audio=args.audio, paired=paired)
    rows, paths, targets = load_benchmark(
        args.annotations, args.videos, args.query_type
    )
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"
    from epbench.models.retrievers import build_retriever

    encoder = build_retriever(config)
    videos = encoder.encode_videos(paths, batch_size=1)
    queries = encoder.encode_queries([row["query_en"] for row in rows], batch_size=16)
    for vectors, count in ((videos, len(paths)), (queries, len(rows))):
        if vectors.shape != (count, config["dim"]) or not np.isfinite(vectors).all():
            raise ValueError("Encoder returned invalid embeddings.")
    ranks = compute_ranks(
        queries.astype(np.float32, copy=False),
        videos.astype(np.float32, copy=False),
        targets,
        paired=paired,
    )
    return {
        "model": args.model,
        "audio": args.audio,
        "query_type": args.query_type,
        "videos": len(paths),
        "queries": len(rows),
        "metrics": summarize(rows, ranks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument(
        "--videos",
        type=Path,
        required=True,
        help="Root containing <video_id>.mp4 files",
    )
    parser.add_argument(
        "--query-file",
        "--annotations",
        dest="annotations",
        type=Path,
        help="Query JSON (paired runs also accept a local epbench/paired_queries.json)",
    )
    parser.add_argument(
        "--weights", type=Path, help="Directory containing local checkpoint folders"
    )
    parser.add_argument(
        "--query-type", choices=["episodic", *PAIRED_TYPES], default="episodic"
    )
    parser.add_argument(
        "--audio",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use available video audio tracks with an Omni model (default: off)",
    )
    args = parser.parse_args()
    if args.audio and MODELS[args.model][0] != "omni":
        parser.error("--audio requires an Omni model.")
    if args.query_type == "episodic" and args.annotations is None:
        parser.error("The full episodic evaluation requires --query-file.")

    with contextlib.redirect_stdout(sys.stderr):
        result = evaluate(args)
    print(
        f"{'Category':26} {'Queries':>7} {'R@1 (%)':>9} {'R@5 (%)':>9}", file=sys.stderr
    )
    for name, metrics in result["metrics"].items():
        label = "Overall" if name == "All" else name
        print(
            f"{label:26} {metrics['queries']:7d} {metrics['R@1']:9.2f} {metrics['R@5']:9.2f}",
            file=sys.stderr,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
