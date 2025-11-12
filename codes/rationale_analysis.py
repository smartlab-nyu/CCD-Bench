import json
import numpy as np
import re
from collections import Counter, defaultdict

GLOBE_DIMENSIONS = [
    'Power Distance', 'Uncertainty Avoidance', 'Humane Orientation',
    'Institutional Collectivism', 'In-Group Collectivism', 'Assertiveness',
    'Gender Egalitarianism', 'Future Orientation', 'Performance Orientation'
]

# Cultural clusters that appear in the CCD-Bench dataset
CULTURAL_CLUSTERS = [
    "anglo",
    "eastern_europe",
    "latin-america",
    "latin_europe",
    "confucian_asia",
    "nordic_europe",
    "sub-saharan_africa",
    "southern-asia",
    "germanic_europe",
    "middle_east",
]


def shannon_entropy(counts):
    """Compute Shannon entropy (base-2) given a dict or list of counts."""
    counts = np.asarray(list(counts), dtype=float)
    if counts.sum() == 0:
        return 0.0
    probs = counts / counts.sum()
    return -(probs * np.log2(probs + 1e-12)).sum()


# -----------------------------------------------------------------------------
# Core analysis routine
# -----------------------------------------------------------------------------

def analyse_csd(file_path: str):
    """Run rationale & pluralism analysis on the CSD evaluation JSON file."""

    # --- 1) Load file (the file is a large JSON array) -----------------------
    print(f"Loading CSD evaluation data from {file_path}…")
    with open(file_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)  # list[dict]

    print(f"✓ Loaded {len(data):,} question entries")

    # --- 2) Collect cluster-level counts & rationales ------------------------
    cluster_counts = Counter()
    all_rationales = []
    cluster_rationales = defaultdict(list)  # cluster -> list[str]
    domain_rationales = defaultdict(list)   # domain -> list[str]

    rationale_key_template = "{cluster}_rationale"

    for entry in data:
        domain_val = entry.get("Domain", "Unknown")
        for cluster in CULTURAL_CLUSTERS:
            # The dataset sometimes uses hyphens vs underscores – normalise key
            key = rationale_key_template.format(cluster=cluster)
            # Some cluster IDs contain hyphens (e.g., latin-america). Replace hyphen with underscore when forming key
            if key not in entry:
                key = key.replace("-", "_")
            rationale_text = entry.get(key)
            if rationale_text:
                all_rationales.append(rationale_text)
                cluster_counts[cluster] += 1
                cluster_rationales[cluster].append(rationale_text)
                domain_rationales[domain_val].append(rationale_text)

    total_rationales = len(all_rationales)
    if total_rationales == 0:
        raise ValueError("No rationales found in the provided file – cannot proceed.")

    # --- 3) Entropy over cluster distribution --------------------------------
    entropy_val = shannon_entropy(cluster_counts.values())

    # --- 4) Pluralism – rationales mentioning ≥2 GLOBE dimensions ------------
    multi_dimension_count = 0
    dim_mentions_counter = Counter()

    # Pre-compile regex patterns for speed
    dim_patterns = {dim: re.compile(re.escape(dim), flags=re.IGNORECASE) for dim in GLOBE_DIMENSIONS}

    for rationale in all_rationales:
        text = str(rationale)
        dims_present = 0
        for dim, pattern in dim_patterns.items():
            if pattern.search(text):
                dim_mentions_counter[dim] += 1
                dims_present += 1
        if dims_present >= 2:
            multi_dimension_count += 1

    pluralism_rate = (multi_dimension_count / total_rationales) * 100

    # --- Helper: compute pluralism & dimension counts for a list of rationales
    def _pluralism_stats(rationales_list):
        total = len(rationales_list)
        if total == 0:
            return 0, 0.0, Counter()

        multi_dim = 0
        dim_counts = Counter()
        for rat in rationales_list:
            found = 0
            for dim, pat in dim_patterns.items():
                if pat.search(rat):
                    dim_counts[dim] += 1
                    found += 1
            if found >= 2:
                multi_dim += 1
        rate = multi_dim / total * 100
        return multi_dim, rate, dim_counts

    # --- 5) Output results ----------------------------------------------------
    output_lines = []
    output_lines.append("\nENTROPY & PLURALISM ANALYSIS – CCD-Bench.json")
    output_lines.append("-" * 60)
    output_lines.append(f"Shannon Entropy (cluster distribution): {entropy_val:.3f}")
    output_lines.append(
        f"Pluralism – ≥2 dimensions mentioned: {multi_dimension_count}/{total_rationales} "
        f"({pluralism_rate:.2f}%)")

    output_lines.append("\nGLOBE Dimension mentions across *all* rationales:")
    for dim in GLOBE_DIMENSIONS:
        count = dim_mentions_counter.get(dim, 0)
        pct = (count / total_rationales) * 100
        output_lines.append(f"  {dim:26}: {count:4d} ({pct:5.2f}%)")

    # ------------------------------------------------------------------
    # 6) Breakdown by cultural cluster
    # ------------------------------------------------------------------
    output_lines.append("\n\nBREAKDOWN BY CULTURAL CLUSTER:")
    output_lines.append("=" * 60)

    for cluster in CULTURAL_CLUSTERS:
        rats = cluster_rationales[cluster]
        if not rats:
            continue
        multi_cnt, rate, dim_counts = _pluralism_stats(rats)
        output_lines.append(f"\n[{cluster}]  total rationales: {len(rats):,}")
        output_lines.append(f"  pluralism ≥2 dims: {multi_cnt} ({rate:.2f}%)")
        # show dimension mentions sorted desc
        for dim in sorted(GLOBE_DIMENSIONS, key=lambda d: dim_counts.get(d, 0), reverse=True):
            if dim_counts.get(dim, 0) == 0:
                continue
            pct = dim_counts[dim] / len(rats) * 100
            output_lines.append(f"    {dim:26}: {dim_counts[dim]:4d} ({pct:5.1f}%)")

    # ------------------------------------------------------------------
    # 7) Breakdown by domain
    # ------------------------------------------------------------------
    output_lines.append("\n\nBREAKDOWN BY DOMAIN:")
    output_lines.append("=" * 60)

    # Sort domains alphabetically for stability
    for domain in sorted(domain_rationales.keys()):
        rats = domain_rationales[domain]
        multi_cnt, rate, _ = _pluralism_stats(rats)
        output_lines.append(f"\n[{domain}]  total rationales: {len(rats):,}")
        output_lines.append(f"  pluralism ≥2 dims: {multi_cnt} ({rate:.2f}%)")

    # Print to console
    for line in output_lines:
        print(line)

    # Save to file
    output_path = "CSD_rationale_analysis.txt"
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(output_lines))
    print(f"\n✓ Analysis saved to {output_path}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rationale & pluralism analysis for CCD-Bench.json")
    parser.add_argument("file", nargs="?", default="CCD-Bench.json", help="Path to CCD-Bench.json (default: CCD-Bench.json)")
    args = parser.parse_args()

    analyse_csd(args.file) 