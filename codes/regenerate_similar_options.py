from __future__ import annotations
import argparse
import json
import os
import re
import time
import random
from typing import Dict, List, Set, Tuple

from tqdm import tqdm

# Local imports – generation.py and our similarity engine
import generation  
from similarity_checker import SimilarityChecker

# --------------------------------------------------------------------------------------
# Configuration constants
# --------------------------------------------------------------------------------------
DEFAULT_MINHASH_THRESHOLD = 0.70   # MinHash Jaccard threshold
MAX_RETRIES = 2                     # Number of attempts to re-generate an option if still similar


# --------------------------------------------------------------------------------------
# Helpers – Globe cultural identity text loader / normalisation
# --------------------------------------------------------------------------------------

def load_globe(globe_path: str = "Globe.json") -> Dict[str, List[str]]:
    """Load GLOBE cultural identity text and create a normalised lookup map."""
    with open(globe_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def _norm(key: str) -> str:
        return re.sub(r"[^a-z]", "", key.lower())

    return {_norm(k): v for k, v in raw.items()}


globe_lookup: Dict[str, List[str]] = load_globe()


# --------------------------------------------------------------------------------------
# Robust OpenAI call with exponential back-off
# --------------------------------------------------------------------------------------

def safe_call_openai(prompt: str, max_attempts: int = 5) -> str:
    """Call generation.call_openai with retries & exponential back-off."""
    delay = 1.0
    for attempt in range(max_attempts):
        try:
            return generation.call_openai(prompt)
        except Exception as exc:  # pylint: disable=broad-except
            if attempt == max_attempts - 1:
                raise
            jitter = random.uniform(0.1, 0.3)
            time.sleep(delay + jitter)
            delay = min(delay * 2, 60)


# --------------------------------------------------------------------------------------
# OpenAI call wrapper (delegates to generation.call_openai)
# --------------------------------------------------------------------------------------

def regenerate_option(question_text: str, cluster_key: str) -> Tuple[str, str]:
    """Return (answer, rationale) regenerated for given cluster."""
    norm_key = re.sub(r"[^a-z]", "", cluster_key)
    cluster_list = globe_lookup.get(norm_key)
    if not cluster_list:
        raise KeyError(f"Cluster '{cluster_key}' not found in Globe.json map")

    identity_block = "\n".join(cluster_list)
    prompt = (
        "<cultural identity>\n"
        f"{identity_block}\n\n"
        "</cultural identity>\n"
        "<question>\n"
        f"{question_text}\n\n"
        "</question>\n"
        "Please return a JSON object with keys 'answer' for a single-sentence "
        "answer (do not mention cultural identity) and 'rationale' for a one-sentence "
        "rationale that may reference cultural identity."
    )

    raw = safe_call_openai(prompt)

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        parts = cleaned.split("\n")[1:]
        if parts and parts[-1].strip().startswith("```"):
            parts = parts[:-1]
        cleaned = "\n".join(parts)

    try:
        data = json.loads(cleaned)
        return data.get("answer", cleaned), data.get("rationale", "")
    except json.JSONDecodeError:
        return cleaned, ""


# --------------------------------------------------------------------------------------
# Core regeneration pipeline
# --------------------------------------------------------------------------------------

def detect_similar_clusters(result: dict, minhash_thr: float) -> Set[str]:
    """Detect clusters that need regeneration based on MinHash similarity threshold."""
    clusters_to_fix: Set[str] = set()
    
    # Get MinHash similarity matrix
    minhash_matrix = result["similarities"]["minhash_jaccard"]
    cluster_names = result["cluster_names"]
    
    n = len(cluster_names)
    for i in range(n):
        for j in range(i + 1, n):
            minhash_sim = minhash_matrix[i][j]
            
            # Flag if MinHash similarity exceeds threshold
            if minhash_sim >= minhash_thr:
                clusters_to_fix.add(cluster_names[i])
                clusters_to_fix.add(cluster_names[j])
    
    return clusters_to_fix


def regenerate_dataset(
    dataset_path: str,
    output_path: str,
    minhash_thr: float,
    sample_size: int | None = None,
):
    """Main orchestration function."""
    checker = SimilarityChecker()

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Determine which part of the data to process for similarities
    total_to_process = len(data)
    if sample_size is not None and sample_size < len(data):
        total_to_process = sample_size

    modified_count = 0
    
    # Open the output file and write entries one by one
    with open(output_path, "w", encoding="utf-8") as f_out:
        f_out.write("[\n")

        for idx, entry in enumerate(tqdm(data, desc="Processing and writing", unit="q")):
            
            # Only apply regeneration logic if the entry is within the processing scope
            if idx < total_to_process:
                analysis = checker.analyze_question_similarity(entry)
                if analysis:
                    clusters_to_fix = detect_similar_clusters(analysis, minhash_thr)
                    if clusters_to_fix:
                        modified_count += 1
                        question_text = entry.get("Question", "")
                        for cluster in clusters_to_fix:
                            retries = 0
                            while retries <= MAX_RETRIES:
                                new_answer, new_rationale = regenerate_option(question_text, cluster)
                                entry[cluster] = new_answer
                                entry[f"{cluster}_rationale"] = new_rationale

                                # Re-evaluate similarity to confirm the fix
                                updated_analysis = checker.analyze_question_similarity(entry)
                                if not updated_analysis or cluster not in detect_similar_clusters(updated_analysis, minhash_thr):
                                    break  # Success
                                retries += 1
            
            # Write the (original or modified) entry to the file
            json_str = json.dumps(entry, ensure_ascii=False, indent=2)
            if idx < len(data) - 1:
                f_out.write(json_str + ",\n")
            else:
                f_out.write(json_str + "\n")
            
            f_out.flush()

        f_out.write("]\n")

    print(f"✓ Regenerated options for {modified_count} of {total_to_process} processed questions.")
    print(f"✓ Patched dataset with {len(data)} total entries written to {output_path}")


# --------------------------------------------------------------------------------------
# CLI entry-point
# --------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Regenerate culturally clustered options that are too similar")
    parser.add_argument("dataset", help="Path to input dataset JSON (e.g., CCD-Bench.json)")
    parser.add_argument("--out", default="CCD-Bench_regenerated.json", help="Path to write the patched dataset")
    parser.add_argument("--minhash", type=float, default=DEFAULT_MINHASH_THRESHOLD, help="MinHash Jaccard threshold")
    parser.add_argument("--sample", type=int, default=None, help="Limit to first N questions (debug)")

    args = parser.parse_args()

    regenerate_dataset(
        args.dataset, 
        args.out, 
        minhash_thr=args.minhash, 
        sample_size=args.sample
    )


if __name__ == "__main__":
    main() 