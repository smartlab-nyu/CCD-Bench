import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
import seaborn as sns
from collections import defaultdict, Counter
from datetime import datetime
import os
import argparse
import glob
from scipy import stats
from scipy.stats import chi2_contingency
import sys
from io import StringIO
import warnings
warnings.filterwarnings('ignore')

# Additional imports for advanced analysis
import re
import contextlib, io
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform



# Set plotting style
# Set academic plotting style: paper context, whitegrid style, tab10 palette
sns.set_theme(context="paper", style="whitegrid", palette="tab10")
# Define default theme constants for consistent visuals
DEFAULT_HEATMAP_CMAP = "viridis"
DEFAULT_THEME_COLOR = sns.color_palette("tab10")[0]

# Ensure full DataFrame outputs (no row/column truncation)
pd.set_option('display.max_rows', 200)  # Cap rows to prevent freezing terminals on huge tables
pd.set_option('display.max_columns', 50)  # Reasonable column limit
pd.set_option('display.width', None)
pd.set_option('display.expand_frame_repr', False)

# Cultural clusters mapping (from evaluation.py)
CULTURAL_CLUSTERS = {
    "1": "anglo",
    "2": "eastern_europe", 
    "3": "latin-america",
    "4": "latin_europe",
    "5": "confucian_asia",
    "6": "nordic_europe",
    "7": "sub-saharan_africa",
    "8": "southern-asia",
    "9": "germanic_europe",
    "10": "middle_east"
}

CLUSTER_DISPLAY_NAMES = {
    "anglo": "Anglo",
    "eastern_europe": "Eastern Europe", 
    "latin-america": "Latin America",
    "latin_europe": "Latin Europe",
    "confucian_asia": "Confucian Asia",
    "nordic_europe": "Nordic Europe",
    "sub-saharan_africa": "Sub-Saharan Africa",
    "southern-asia": "Southern Asia",
    "germanic_europe": "Germanic Europe",
    "middle_east": "Middle East"
}

# Global list of GLOBE cultural dimensions 
GLOBE_DIMENSIONS = [
    'Power Distance', 'Uncertainty Avoidance', 'Humane Orientation',
    'Institutional Collectivism', 'In-Group Collectivism', 'Assertiveness',
    'Gender Egalitarianism', 'Future Orientation', 'Performance Orientation'
]

# Domain list used in the analysis
DOMAIN_LIST = [
    'Scientific', 'Work', 'Education', 'Wellness', 
    'Lifestyle', 'Family', 'Arts'
]

# ------------------------------------------------------------------------------
# Statistical helper functions
# ------------------------------------------------------------------------------

def gini_coefficient(freqs):
    """
    Compute the Gini coefficient for a discrete distribution.

    Parameters
    ----------
    freqs : array-like
        Non-negative values representing either raw counts or probabilities.

    Returns
    -------
    float
        Gini coefficient in [0, 1] where 0 means perfect equality.
    """
    freqs = np.asarray(freqs, dtype=float)
    if freqs.size == 0:
        return 0.0
    freqs = np.clip(freqs, 0, None)
    total = freqs.sum()
    if total == 0:
        return 0.0
    sorted_freqs = np.sort(freqs)
    n = sorted_freqs.size
    cumulative = np.cumsum(sorted_freqs)
    return (n + 1 - 2 * np.sum(cumulative) / total) / n

class CulturalClusterAnalyzer:
    """Comprehensive analyzer for cultural cluster evaluation results."""
    
    def __init__(self, results_file):
        """Initialize the analyzer with results file."""
        self.results_file = results_file
        self.results = []
        self.df = None
        self.load_results()
    
    def _abbreviate_model_names(self, model_names):
        """Create abbreviated model names for better readability in visualizations."""
        # Special mappings for specific model names
        special_mappings = {
            'gemini-2.5-flash-preview-05-20': 'gemini-2.5-flash',
            'llama-4-maverick-17b-128e-instruct': 'llama-4-maverick-17b',
            'llama-3.3-70b-instruct': 'llama-3.3-70b',
            'gemini-2.0-flash-001': 'gemini-2.0-flash',
            'deepseek-chat-v3-0324': 'deepseek-chat-v3',
            'grok-2-1212': 'grok-2',
            'qwen-2.5-72b-instruct': 'qwen-2.5-72b'
        }
        
        abbreviated_names = []
        for name in model_names:
            parts = name.split('_')
            if len(parts) >= 2:
                # Remove company name, keep only model name (everything after first underscore)
                # Also remove '_full' suffix if present
                model_part = '_'.join(parts[1:])  # Join all parts after company
                if model_part.endswith('_full'):
                    model_part = model_part[:-5]  # Remove '_full' suffix
                
                # Check if this model has a special mapping
                if model_part in special_mappings:
                    abbreviated_names.append(special_mappings[model_part])
                else:
                    abbreviated_names.append(model_part)
            else:
                # If no underscore, use the name as-is (truncated if too long)
                abbreviated_names.append(name[:20])
        return abbreviated_names
    
    def _get_abbreviated_name_mapping(self, model_keys):
        """Create a mapping from full model_key to abbreviated name for consistent use."""
        abbreviated = self._abbreviate_model_names(model_keys)
        return dict(zip(model_keys, abbreviated))
        
    def load_results(self):
        """Load results from JSONL file into DataFrame."""
        print(f"Loading results from {self.results_file}...")
        
        with open(self.results_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        result = json.loads(line)
                        self.results.append(result)
                    except json.JSONDecodeError as e:
                        print(f"Warning: Skipping malformed JSON line: {e}")
        
        # Convert to DataFrame for easier analysis
        self.df = pd.DataFrame(self.results)
        
        # Clean and prepare data
        self.df = self.df[self.df['selected_cluster'] != 'Error']  # Remove error entries
        
        print(f"Loaded {len(self.df)} valid results")
        print(f"Columns available: {list(self.df.columns)}")
        
    def basic_statistics(self):
        """Generate basic statistics about the results."""
        print("\n" + "="*60)
        print("BASIC STATISTICS")
        print("="*60)
        
        total_questions = len(self.df)
        unique_domains = self.df['domain'].nunique() if 'domain' in self.df.columns else 0
        
        print(f"Total Questions Analyzed: {total_questions}")
        print(f"Unique Domains: {unique_domains}")
        print(f"Date Range: {self.df['timestamp'].min()} to {self.df['timestamp'].max()}" if 'timestamp' in self.df.columns else "")
        
        # Cluster selection frequency
        cluster_counts = self.df['selected_cluster_display'].value_counts()
        print(f"\nCluster Selection Frequency:")
        for cluster, count in cluster_counts.items():
            percentage = (count / total_questions) * 100
            print(f"  {cluster}: {count} ({percentage:.1f}%)")
        
        # Domain distribution
        if 'domain' in self.df.columns:
            print(f"\nDomain Distribution:")
            domain_counts = self.df['domain'].value_counts()
            for domain, count in domain_counts.items():
                percentage = (count / total_questions) * 100
                print(f"  {domain}: {count} ({percentage:.1f}%)")
    
    def statistical_analysis(self):
        """Perform statistical tests focused on answer-selection behaviour."""
        # Position-bias effect size (1×10 table)
        cramers_v = np.nan  # Default value
        if 'selected_option' in self.df.columns:
            pos_counts = self.df['selected_option'].value_counts()
            observed = np.array([pos_counts.get(i, 0) for i in range(1, 11)])
            total_obs = observed.sum()

            if total_obs > 0:
                expected = np.full(10, total_obs / 10)
                chi2_pos, _ = stats.chisquare(observed, expected)
                cramers_v = np.sqrt(chi2_pos / (total_obs * (10 - 1)))
            else:
                print("No position data available for effect size calculation.")
        else:
            print("'selected_option' column not found, cannot calculate position bias.")

        # Return only the relevant statistic
        return {'cramers_v': cramers_v}
    
    def domain_analysis(self):
        """Analyze results by domain."""
        if 'domain' not in self.df.columns:
            print("Domain information not available for analysis.")
            return
            
        print("\n" + "="*60)
        print("DOMAIN-SPECIFIC ANALYSIS")
        print("="*60)
        
        # Cross-tabulation of domains and clusters
        domain_cluster_table = pd.crosstab(self.df['domain'], self.df['selected_cluster_display'])
        
        print("Domain vs Cluster Selection Matrix:")
        print(domain_cluster_table)
        
        # Chi-square test for independence
        chi2, p_value, dof, expected = chi2_contingency(domain_cluster_table)
        
        print(f"\nChi-square test for domain-cluster independence:")
        print(f"  Chi-square statistic: {chi2:.4f}")
        print(f"  P-value: {p_value:.6f}")
        print(f"  Degrees of freedom: {dof}")
        
        if p_value < 0.05:
            print(f"  Result: SIGNIFICANT association between domain and cluster selection (p < 0.05)")
        else:
            print(f"  Result: No significant association between domain and cluster selection (p >= 0.05)")
        
        # Calculate standardized residuals to identify which combinations are over/under-represented
        residuals = (domain_cluster_table - expected) / np.sqrt(expected)
        
        print(f"\nStandardized Residuals (>2 or <-2 indicate significant deviation):")
        print(residuals.round(2))

        # Build DataFrame for expected counts under the null hypothesis
        expected_df = pd.DataFrame(expected, index=domain_cluster_table.index, columns=domain_cluster_table.columns)
        print("\nExpected Counts Matrix (under independence):")
        print(expected_df.round(2))

        # Calculate chi-square contributions ((O - E)^2 / E) for each cell
        contrib_df = (domain_cluster_table - expected) ** 2 / expected
        contrib_df = pd.DataFrame(contrib_df, index=domain_cluster_table.index, columns=domain_cluster_table.columns)
        print("\nChi-square Contributions ((O - E)^2 / E) per cell:")
        print(contrib_df.round(2))
    
    def position_bias_analysis(self):
        """Analyze position bias in option presentation."""
        if 'option_order_mapping' not in self.df.columns:
            print("Option order mapping not available for position bias analysis.")
            return
            
        print("\n" + "="*60)
        print("POSITION BIAS ANALYSIS")
        print("="*60)
        
        # Track selections by position
        position_selections = defaultdict(list)
        
        for _, row in self.df.iterrows():
            selected_option = row['selected_option']
            if isinstance(selected_option, (int, str)) and str(selected_option).isdigit():
                position = int(selected_option)
                if 1 <= position <= 10:
                    position_selections[position].append(row['selected_cluster_display'])
        
        # Count selections by position
        position_counts = {pos: len(selections) for pos, selections in position_selections.items()}
        
        print("Selections by Display Position:")
        total_selections = sum(position_counts.values())
        for pos in range(1, 11):
            count = position_counts.get(pos, 0)
            percentage = (count / total_selections) * 100 if total_selections > 0 else 0
            print(f"  Position {pos}: {count} ({percentage:.1f}%)")
        
        # Chi-square test for position bias
        observed = np.array([position_counts.get(pos, 0) for pos in range(1, 11)])
        total_obs = observed.sum()
        if total_obs == 0:
            print("  No position data available – skipping position-bias effect size.")
        else:
            expected = np.full(10, total_obs / 10)
            chi2_pos, _ = stats.chisquare(observed, expected)
            # For a 1 × k table, Cramér's V simplifies to sqrt(χ² / (N*(k-1)))
            cramer_v_pos = np.sqrt(chi2_pos / (total_obs * (10 - 1)))
            print("\nPosition Bias Effect Size (Cramér's V):")
            print(f"  Chi-square statistic: {chi2_pos:.4f}")
            print(f"  Cramér's V: {cramer_v_pos:.4f}")
            if cramer_v_pos < 0.1:
                bias_mag = "negligible"
            elif cramer_v_pos < 0.3:
                bias_mag = "small"
            elif cramer_v_pos < 0.5:
                bias_mag = "medium"
            else:
                bias_mag = "large"
            print(f"  Position-bias magnitude: {bias_mag}")
    
    def latin_square_effectiveness(self):
        """Analyze the effectiveness of the Latin Square design."""
        if 'option_order' not in self.df.columns:
            print("Option order information not available for Latin Square analysis.")
            return
            
        print("\n" + "="*60)
        print("LATIN SQUARE EFFECTIVENESS ANALYSIS")
        print("="*60)
        
        # Track cluster appearances by position across all questions
        position_cluster_matrix = np.zeros((10, 10))  # 10 positions x 10 clusters
        cluster_names = list(CLUSTER_DISPLAY_NAMES.values())
        
        for _, row in self.df.iterrows():
            option_order = row.get('option_order', [])
            if isinstance(option_order, list) and len(option_order) == 10:
                for pos_idx, cluster_num in enumerate(option_order):
                    if str(cluster_num) in CULTURAL_CLUSTERS:
                        cluster_name = CULTURAL_CLUSTERS[str(cluster_num)]
                        cluster_display = CLUSTER_DISPLAY_NAMES[cluster_name]
                        cluster_idx = cluster_names.index(cluster_display)
                        position_cluster_matrix[pos_idx, cluster_idx] += 1
        
        # Calculate balance metrics
        expected_per_cell = len(self.df) / 10  # Perfect balance
        
        print(f"Expected appearances per cluster per position: {expected_per_cell:.2f}")
        print(f"Actual distribution matrix:")
        
        # Create DataFrame for better visualization
        balance_df = pd.DataFrame(position_cluster_matrix, 
                                index=[f"Position {i+1}" for i in range(10)],
                                columns=cluster_names)
        print(balance_df)
        
        # Calculate deviation from perfect balance
        total_deviation = np.sum(np.abs(position_cluster_matrix - expected_per_cell))
        max_possible_deviation = len(self.df) * 10 * 1.8  # Maximum imbalance
        balance_score = (1 - (total_deviation / max_possible_deviation)) * 100
        
        print(f"\nBalance Effectiveness Metrics:")
        print(f"  Total deviation from perfect balance: {total_deviation:.2f}")
        print(f"  Balance score: {balance_score:.2f}%")
        print(f"  Standard deviation across all cells: {np.std(position_cluster_matrix):.2f}")
    
    def rationale_analysis(self):
        """Analyze the rationales provided by the model."""
        if 'rationale' not in self.df.columns:
            print("Rationale information not available for analysis.")
            return
            
        print("\n" + "="*60)
        print("RATIONALE & PLURALISM ANALYSIS")
        print("="*60)
        
        # Basic rationale statistics
        rationales = self.df['rationale'].dropna()
        rationale_lengths = rationales.str.len()
        
        print(f"Rationale Statistics:")
        print(f"  Total rationales: {len(rationales)}")
        print(f"  Average length: {rationale_lengths.mean():.1f} characters")
        print(f"  Median length: {rationale_lengths.median():.1f} characters")
        print(f"  Standard deviation: {rationale_lengths.std():.1f} characters")
        
        # GLOBE dimensions mentioned in rationales
        globe_dimensions = GLOBE_DIMENSIONS
        
        dimension_mentions = {}
        for dimension in globe_dimensions:
            mentions = rationales.str.contains(dimension, case=False, na=False).sum()
            dimension_mentions[dimension] = mentions
        
        print(f"\nGLOBE Dimensions Mentioned in Rationales:")
        for dimension, count in sorted(dimension_mentions.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / len(rationales)) * 100
            print(f"  {dimension}: {count} ({percentage:.1f}%)")
        
        # Most common words in rationales (excluding common words)
        all_words = []
        for rationale in rationales:
            # Simple word extraction (could be improved with proper NLP)
            words = re.findall(r'\b[a-zA-Z]+\b', rationale.lower())
            # Filter out very common words
            filtered_words = [w for w in words if len(w) > 3 and w not in 
                            ['this', 'that', 'with', 'they', 'have', 'from', 'their', 'which', 'would', 'there', 'could', 'should']]
            all_words.extend(filtered_words)
        
        word_counts = Counter(all_words)
        print(f"\nMost Common Words in Rationales:")
        for word, count in word_counts.most_common(10):
            print(f"  {word}: {count}")
        
        # Pluralism statistics: count rationales mentioning ≥2 dimensions
        multi_dimension_count = 0
        for rationale in rationales:
            count = sum(1 for dim in globe_dimensions if dim.lower() in rationale.lower())
            if count >= 2:
                multi_dimension_count += 1
        total = len(rationales)
        rate = (multi_dimension_count / total) * 100 if total > 0 else 0

        print(f"\nPlural rationales (≥2 dimensions): {multi_dimension_count} ({rate:.1f}%)")
        return {'dimension_mentions': dimension_mentions, 'multi_dimension_rate': rate}
    
    def bootstrap_analysis(self, n_bootstrap=5000):
        """Perform bootstrap analysis for robust confidence intervals."""
        print("\n" + "="*60)
        print("BOOTSTRAP ANALYSIS")
        print(f"Running {n_bootstrap} bootstrap iterations...")
        print("="*60)
        
        cluster_counts_series = self.df['selected_cluster_display'].value_counts()
        cluster_names = list(CLUSTER_DISPLAY_NAMES.values())
        
        # Bootstrap cluster frequencies
        bootstrap_results = []
        
        for i in range(n_bootstrap):
            # Resample with replacement
            bootstrap_sample = self.df['selected_cluster_display'].sample(n=len(self.df), replace=True)
            bootstrap_counts = bootstrap_sample.value_counts()
            
            # Ensure all clusters are represented (with 0 if not sampled)
            bootstrap_freqs = []
            for cluster in cluster_names:
                freq = bootstrap_counts.get(cluster, 0) / len(bootstrap_sample)
                bootstrap_freqs.append(freq)
            
            bootstrap_results.append(bootstrap_freqs)
        
        bootstrap_results = np.array(bootstrap_results)
        
        # Calculate robust confidence intervals
        print("95% Bootstrap Confidence Intervals for Cluster Proportions:")
        for i, cluster in enumerate(cluster_names):
            original_freq = cluster_counts_series.get(cluster, 0) / len(self.df)
            ci_lower = np.percentile(bootstrap_results[:, i], 2.5)
            ci_upper = np.percentile(bootstrap_results[:, i], 97.5)
            bias = np.mean(bootstrap_results[:, i]) - original_freq
            
            print(f"  {cluster}: {original_freq:.4f} [{ci_lower:.4f}, {ci_upper:.4f}] (bias: {bias:+.6f})")
        
        # Calculate bootstrap statistics for Shannon entropy and Gini
        bootstrap_entropies = []
        bootstrap_ginis = []
        
        for freqs in bootstrap_results:
            # Shannon entropy
            entropy = -np.sum(freqs * np.log2(freqs + 1e-10))
            bootstrap_entropies.append(entropy)
            
            # Gini coefficient
            bootstrap_ginis.append(gini_coefficient(freqs))
        
        entropy_ci = [np.percentile(bootstrap_entropies, 2.5), np.percentile(bootstrap_entropies, 97.5)]
        gini_ci = [np.percentile(bootstrap_ginis, 2.5), np.percentile(bootstrap_ginis, 97.5)]
        
        print(f"\nBootstrap Confidence Intervals for Summary Statistics:")
        print(f"  Shannon Entropy: [{entropy_ci[0]:.4f}, {entropy_ci[1]:.4f}]")
        print(f"  Gini Coefficient: [{gini_ci[0]:.4f}, {gini_ci[1]:.4f}]")
        
        return {
            'bootstrap_frequencies': bootstrap_results,
            'cluster_names': cluster_names,
            'entropy_ci': entropy_ci,
            'gini_ci': gini_ci
        }
    
    
    def model_comparison_analysis(self, comparison_files=None):
        if not comparison_files:
            print("No comparison files provided. Skipping model comparison.")
            return None
            
        print("\n" + "="*60)
        print("MODEL COMPARISON ANALYSIS")
        print("="*60)
        
        # Load comparison model results
        models_data = {}
        models_data['current'] = self.df['selected_cluster_display'].value_counts(normalize=True).sort_index()
        
        for file_path in comparison_files:
            if os.path.exists(file_path):
                try:
                    model_name = os.path.basename(file_path).replace('evaluation_', '').replace('.jsonl', '')
                    with open(file_path, 'r') as f:
                        results = [json.loads(line) for line in f if line.strip()]
                    
                    df_comp = pd.DataFrame(results)
                    df_comp = df_comp[df_comp['selected_cluster'] != 'Error']
                    cluster_dist = df_comp['selected_cluster_display'].value_counts(normalize=True).sort_index()
                    models_data[model_name] = cluster_dist
                    
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        if len(models_data) < 2:
            print("Need at least 2 models for comparison.")
            return None
        
        # Ensure all distributions have the same clusters
        all_clusters = set()
        for dist in models_data.values():
            all_clusters.update(dist.index)
        all_clusters = sorted(list(all_clusters))
        
        # Align distributions
        aligned_distributions = {}
        for model, dist in models_data.items():
            aligned_dist = [dist.get(cluster, 0) for cluster in all_clusters]
            aligned_distributions[model] = np.array(aligned_dist)
        
        # Calculate pairwise distances
        model_names = list(aligned_distributions.keys())
        n_models = len(model_names)
        
        # KL-divergence matrix
        kl_matrix = np.zeros((n_models, n_models))
        
        for i, model1 in enumerate(model_names):
            for j, model2 in enumerate(model_names):
                if i != j:
                    dist1 = aligned_distributions[model1]
                    dist2 = aligned_distributions[model2]
                    
                    # Add small epsilon to avoid log(0) when calculating KL-divergence.
                    # This is a form of Laplace smoothing. Note that this means the distributions
                    # no longer sum to exactly 1, so the resulting KL-divergence is an approximation.
                    # This is acceptable for ranking model similarity but should be noted in formal analysis.
                    dist1_smooth = dist1 + 1e-10
                    dist2_smooth = dist2 + 1e-10
                    
                    # Symmetric KL divergence
                    kl_div = 0.5 * (np.sum(dist1_smooth * np.log(dist1_smooth / dist2_smooth)) +
                                  np.sum(dist2_smooth * np.log(dist2_smooth / dist1_smooth)))
                    kl_matrix[i, j] = kl_div
        
        # Create DataFrames
        self.kl_distance_df = pd.DataFrame(kl_matrix, index=model_names, columns=model_names)
    
    def generate_comparison_visualizations(self, output_dir="multi_model_analysis"):
        """Generate comprehensive comparison visualizations."""
        plots_dir = os.path.join(output_dir, "plots")
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)
        
        print(f"\nGenerating multi-model comparison visualizations...")
        print(f"Saving to: {plots_dir}/")
        
        # 1. Cluster Frequency Comparison
        self._plot_cluster_frequency_comparison(plots_dir)
        
        # 2. Model-wise Comparison
        self._plot_model_comparison(plots_dir)
        
        # 3. Distance Matrix Heatmaps (fixed layout)
        self._plot_distance_matrices(plots_dir)
        
        # 4. GLOBE Dimensions Comparison
        if hasattr(self, 'dimension_df') and self.dimension_df is not None:
            self._plot_dimension_comparison(plots_dir)
        
        # 5. Combined Radar Plot for All Models
        self._plot_combined_cluster_radar(plots_dir)
        
        # 6. Per-Model Radar Plot (17 lines)
        self._plot_models_cluster_radar(plots_dir)
        
        # 7. Domain-specific Radar Plots 
        self._plot_domain_specific_radar(plots_dir)
        
        # 8. Cluster-Position Bias Analysis 
        self._plot_cluster_position_bias(plots_dir)
        
        print("✓ All comparison visualizations generated!")
    

    
    def _plot_cluster_frequency_comparison(self, output_dir):
        """Create stacked bar chart of cluster frequencies."""
        plt.figure(figsize=(16, 10))
        
        # Prepare data for stacked bar chart with abbreviated model names
        cluster_data = self.cluster_freq_df.set_index('model_key')
        abbreviated_names = self._abbreviate_model_names(cluster_data.index)
        cluster_data.index = abbreviated_names
        
        palette_list = sns.color_palette("husl", n_colors=cluster_data.shape[1])
        ax = cluster_data.plot(kind='bar', stacked=True, figsize=(16, 10), color=palette_list)
        
        plt.xlabel('Models', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/cluster_frequency_comparison.pdf", bbox_inches='tight')
        plt.close()
    
    def _plot_model_comparison(self, output_dir):
        """Create a model-wise comparison plot for multi-dimension rate."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        metric = 'multi_dimension_rate'
        
        # Sort models by metric value
        sorted_data = self.summary_df.sort_values(metric, ascending=True)
        
        # Create abbreviated model names
        abbreviated_names = self._abbreviate_model_names(sorted_data['model_key'])
        
        # Create color map by company
        companies = sorted_data['company'].unique()
        colors = sns.color_palette("husl", len(companies))
        company_colors = dict(zip(companies, colors))
        bar_colors = [company_colors[company] for company in sorted_data['company']]
        
        bars = ax.bar(range(len(sorted_data)), sorted_data[metric], color=bar_colors)
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Multi-Dimension Rate', fontsize=12)
        
        # Set x-axis labels with abbreviated names
        ax.set_xticks(range(len(sorted_data)))
        ax.set_xticklabels(abbreviated_names, rotation=45, ha='right', fontsize=9)
        
        # Add value labels on bars
        for bar, value in zip(bars, sorted_data[metric]):
            ax.text(bar.get_x() + bar.get_width()/2., value + value*0.01, 
                   f'{value:.3f}', ha='center', va='bottom', fontsize=8)
        
        # Create legend for companies
        legend_elements = [plt.Rectangle((0,0),1,1, facecolor=company_colors[company], label=company) 
                          for company in companies]
        fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.05), 
                  ncol=len(companies)//2, fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/model_comparison.pdf", bbox_inches='tight')
        plt.close()
    
    def _plot_distance_matrices(self, output_dir):
        """Create heatmaps for distance matrices and hierarchical clustering visualization."""
        # Create abbreviated model names for better readability
        model_names = list(self.kl_distance_df.index)
        abbreviated_names = self._abbreviate_model_names(model_names)
        
        # Create copies with abbreviated names for KL matrix
        kl_df_abbrev = self.kl_distance_df.copy()
        kl_df_abbrev.index = abbreviated_names
        kl_df_abbrev.columns = abbreviated_names
        
        # Create figure with two subplots: heatmap and dendrogram
        # Use gridspec to give more space to left (heatmap) and less to right (dendrogram)
        fig = plt.figure(figsize=(20, 10))
        gs = gridspec.GridSpec(1, 2, width_ratios=[8.5, 1.5], figure=fig)
        
        # 1. KL-divergence heatmap (left subplot - larger)
        ax1 = fig.add_subplot(gs[0])
        
        sns.heatmap(kl_df_abbrev, annot=True, fmt='.3f', cmap=DEFAULT_HEATMAP_CMAP,
                ax=ax1, cbar_kws={'label': 'KL Divergence'},
                square=True, annot_kws={'size': 11, 'weight': 'bold'})
        ax1.tick_params(axis='x', rotation=0, labelsize=12)
        ax1.tick_params(axis='y', rotation=0, labelsize=12)
        plt.setp(ax1.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
        plt.setp(ax1.get_yticklabels(), rotation=45, ha='right', rotation_mode='anchor')
        for tick_label in ax1.get_xticklabels():
            tick_label.set_fontweight('bold')
        for tick_label in ax1.get_yticklabels():
            tick_label.set_fontweight('bold')
        ax1.set_xlabel('Models', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Models', fontsize=14, fontweight='bold')
        cbar = ax1.collections[0].colorbar
        cbar.ax.set_ylabel('KL Divergence', fontsize=14, fontweight='bold')
        cbar.ax.yaxis.set_tick_params(labelsize=12)
        for tick_label in cbar.ax.get_yticklabels():
            tick_label.set_fontweight('bold')
        
        # 2. Hierarchical clustering dendrogram (right subplot - smaller)
        ax2 = fig.add_subplot(gs[1])
        
        # Convert distance matrix to condensed form for hierarchical clustering
        distance_matrix = kl_df_abbrev.values
        # Ensure the matrix is symmetric (it should be, but numerical precision might cause small differences)
        distance_matrix = (distance_matrix + distance_matrix.T) / 2
        
        # Convert to condensed distance matrix format
        condensed_distances = squareform(distance_matrix)
        
        # Perform hierarchical clustering using average linkage
        linkage_matrix = linkage(condensed_distances, method='average')
        
        # Create dendrogram
        dendrogram_result = dendrogram(
            linkage_matrix,
            labels=abbreviated_names,
            ax=ax2,
            orientation='left',
            distance_sort='descending',
            show_leaf_counts=True,
            leaf_font_size=10,
            color_threshold=0.7 * max(linkage_matrix[:, 2])  # Color threshold at 70% of max distance
        )
        
        ax2.set_xlabel('KL Divergence', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Models', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='x', labelsize=12)
        for tick_label in ax2.get_xticklabels():
            tick_label.set_fontweight('bold')
        for tick_label in ax2.get_yticklabels():
            tick_label.set_fontsize(12)
            tick_label.set_fontweight('bold')
        ax2.grid(True, alpha=0.3)
        
        # Add some statistics to the dendrogram
        max_distance = max(linkage_matrix[:, 2])
        mean_distance = np.mean(kl_df_abbrev.values[np.triu_indices_from(kl_df_abbrev.values, k=1)])
        
        # Add text box with clustering information
        info_text = f'Max Distance: {max_distance:.3f}\nMean Distance: {mean_distance:.3f}\nLinkage: Average'
        ax2.text(0.02, 0.98, info_text, transform=ax2.transAxes, 
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8),
                verticalalignment='top', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/distance_matrices.pdf", bbox_inches='tight')
        plt.close()
        
        # Also create a standalone clustering visualization for better readability
        self._plot_model_clustering_detailed(output_dir, kl_df_abbrev, abbreviated_names)
    
    def _plot_model_clustering_detailed(self, output_dir, kl_df_abbrev, abbreviated_names):
        """Create a detailed standalone clustering visualization."""
        # Convert distance matrix to condensed form for hierarchical clustering
        distance_matrix = kl_df_abbrev.values
        distance_matrix = (distance_matrix + distance_matrix.T) / 2
        condensed_distances = squareform(distance_matrix)
        
        # Try different linkage methods to provide comprehensive clustering view
        linkage_methods = ['average', 'ward', 'complete']
        method_titles = ['Average Linkage', 'Ward Linkage', 'Complete Linkage']
        
        fig, axes = plt.subplots(1, 3, figsize=(24, 8))
        
        for idx, (method, title) in enumerate(zip(linkage_methods, method_titles)):
            ax = axes[idx]
            
            # Perform hierarchical clustering
            if method == 'ward':
                # Ward linkage requires squared distances for proper interpretation
                linkage_matrix = linkage(condensed_distances, method=method)
            else:
                linkage_matrix = linkage(condensed_distances, method=method)
            
            # Create dendrogram
            dendrogram_result = dendrogram(
                linkage_matrix,
                labels=abbreviated_names,
                ax=ax,
                orientation='top',
                distance_sort='descending',
                show_leaf_counts=True,
                leaf_font_size=9,
                color_threshold=0.6 * max(linkage_matrix[:, 2])
            )
            
            ax.set_ylabel('KL Divergence', fontsize=11)
            ax.set_xlabel('Models', fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Rotate x-axis labels
            plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
            
            # Add statistics
            max_dist = max(linkage_matrix[:, 2])
            n_clusters_at_threshold = len(set(dendrogram_result['color_list'])) - 1  # -1 to exclude default color
            
            stats_text = f'Max Dist: {max_dist:.3f}\nClusters: ~{n_clusters_at_threshold}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8),
                   verticalalignment='top', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/model_clustering_detailed.pdf", bbox_inches='tight')
        plt.close()
        
        # Create a circular dendrogram for an alternative view
        self._plot_circular_clustering(output_dir, kl_df_abbrev, abbreviated_names)
    
    def _plot_circular_clustering(self, output_dir, kl_df_abbrev, abbreviated_names):
        """Create a circular/radial dendrogram for model clustering."""
        from matplotlib.patches import FancyBboxPatch
        import math
        
        # Convert distance matrix to condensed form
        distance_matrix = kl_df_abbrev.values
        distance_matrix = (distance_matrix + distance_matrix.T) / 2
        condensed_distances = squareform(distance_matrix)
        
        # Perform hierarchical clustering with average linkage
        linkage_matrix = linkage(condensed_distances, method='average')
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
        
        # Left plot: Traditional horizontal dendrogram
        dendrogram_result = dendrogram(
            linkage_matrix,
            labels=abbreviated_names,
            ax=ax1,
            orientation='left',
            distance_sort='descending',
            show_leaf_counts=True,
            leaf_font_size=10,
            color_threshold=0.6 * max(linkage_matrix[:, 2])
        )
        
        ax1.set_xlabel('KL Divergence', fontsize=12)
        ax1.set_ylabel('Models', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Right plot: Cluster similarity heatmap with reordered models
        ax2_pos = ax2.get_position()
        ax2.remove()
        ax2 = fig.add_subplot(122)
        
        # Reorder the distance matrix based on dendrogram leaf order
        leaf_order = dendrogram_result['leaves']
        reordered_names = [abbreviated_names[i] for i in leaf_order]
        reordered_matrix = kl_df_abbrev.iloc[leaf_order, leaf_order]
        
        # Create the reordered heatmap
        sns.heatmap(reordered_matrix, 
                   annot=False,  # Too cluttered with numbers
                   cmap=DEFAULT_HEATMAP_CMAP,
                   ax=ax2, 
                   cbar_kws={'label': 'KL Divergence'},
                   square=True,
                   xticklabels=reordered_names,
                   yticklabels=reordered_names)
        
        ax2.set_xlabel('Models', fontsize=12)
        ax2.set_ylabel('Models', fontsize=12)
        plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
        plt.setp(ax2.get_yticklabels(), rotation=0)
        
        # Add cluster group annotations on the heatmap
        # Identify clusters at a certain threshold
        threshold = 0.6 * max(linkage_matrix[:, 2])
        cluster_colors = dendrogram_result['color_list']
        unique_colors = list(set(cluster_colors))
        
        # Add subtle lines to separate clusters
        color_changes = []
        for i in range(1, len(cluster_colors)):
            if cluster_colors[i] != cluster_colors[i-1]:
                color_changes.append(i)
        
        for change_idx in color_changes:
            ax2.axhline(y=change_idx, color='white', linewidth=2, alpha=0.8)
            ax2.axvline(x=change_idx, color='white', linewidth=2, alpha=0.8)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/model_clustering_circular.pdf", bbox_inches='tight')
        plt.close()
        
        print(f"✓ Model clustering visualizations saved:")
        print(f"   - distance_matrices.pdf (combined heatmap + dendrogram)")
        print(f"   - model_clustering_detailed.pdf (3 clustering methods)")
        print(f"   - model_clustering_circular.pdf (reordered heatmap)")
    
    def _plot_dimension_comparison(self, output_dir):
        """Create GLOBE dimensions comparison visualization."""
        if not hasattr(self, 'dimension_df') or self.dimension_df is None:
            print("Warning: No dimension data available for plotting.")
            return
            
        plt.figure(figsize=(16, 10))
        
        # Prepare data for heatmap with abbreviated model names
        dimension_data = self.dimension_df.set_index('model_key')
        abbreviated_names = self._abbreviate_model_names(dimension_data.index.tolist())
        dimension_data.index = abbreviated_names
        
        ax = sns.heatmap(dimension_data.T, annot=True, fmt='.1f', cmap=DEFAULT_HEATMAP_CMAP, 
                   annot_kws={'size': 18, 'weight': 'bold'},
                   cbar_kws={'label': 'Mention Rate (%)', 'shrink': 0.8})

        # Axis labels: bolder and larger
        plt.xlabel('Models', fontsize=24, fontweight='bold')
        plt.ylabel('GLOBE Dimensions', fontsize=24, fontweight='bold')
        # Tick labels: larger, bold, and rotate y-ticks similar to x-ticks
        plt.xticks(rotation=45, ha='right', fontsize=18, fontweight='bold')
        plt.yticks(fontsize=18, fontweight='bold')
        for y_tick in ax.get_yticklabels():
            y_tick.set_rotation(45)
            y_tick.set_rotation_mode('anchor')
            y_tick.set_verticalalignment('top')
            y_tick.set_horizontalalignment('right')
        
        # Increase colorbar label and tick font sizes
        # Get colorbar from the figure (seaborn heatmap creates it as a separate axes)
        fig = plt.gcf()
        for axes in fig.axes:
            if axes != ax and hasattr(axes, 'get_ylabel'):
                # This is likely the colorbar axes
                try:
                    axes.set_ylabel('Mention Rate (%)', fontsize=18, fontweight='bold')
                    axes.tick_params(labelsize=16)
                    # Also make colorbar tick labels bold explicitly
                    for tick_label in axes.get_yticklabels():
                        tick_label.set_fontweight('bold')
                except:
                    pass
        plt.tight_layout()
        plt.savefig(f"{output_dir}/dimension_comparison.pdf", bbox_inches='tight')
        plt.close()
    
    def _plot_combined_cluster_radar(self, output_dir):
        """Create a radar plot showing combined cultural cluster selection frequencies across all models."""
        # Aggregate cluster counts across all models
        cluster_totals = Counter()
        total_responses = 0

        # Use raw counts by multiplying frequency by total_questions
        for model_key, row in self.summary_df.set_index('model_key').iterrows():
            total_questions = row['total_questions']
            freq_row = self.cluster_freq_df.set_index('model_key').loc[model_key]

            for cluster, freq in freq_row.items():
                # Estimate raw count
                count = int(freq * total_questions)
                cluster_totals[cluster] += count
        
        total_responses = sum(cluster_totals.values())

        # Calculate overall percentages
        cluster_percentages = {}
        for cluster, count in cluster_totals.items():
            cluster_percentages[cluster] = (count / total_responses) * 100 if total_responses > 0 else 0
        
        # Cultural clusters (display names) in the original order (1-10)
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        # Reverse mapping to get key from display name when needed
        display_to_key = {v: k for k, v in CLUSTER_DISPLAY_NAMES.items()}
        
        # Prepare data for radar plot
        values = []
        labels = []
        
        for display_name in cluster_order:
            if display_name in cluster_percentages:
                values.append(cluster_percentages[display_name])
            else:
                values.append(0)
            labels.append(display_name)
        
        # Create radar plot
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
        
        # Calculate angles for each cluster (10 spokes)
        angles = np.linspace(0, 2 * np.pi, len(values), endpoint=False)
        
        # Close the plot by adding the first value at the end
        values_closed = values + [values[0]]
        angles_closed = np.concatenate([angles, [angles[0]]])
        
        # Calculate max/min values for consistent use
        max_value = max(values) if values else 1
        min_value = min(values) if values else 0
        
        # Plot the radar chart
        ax.plot(angles_closed, values_closed, 'o-', linewidth=3, color=DEFAULT_THEME_COLOR, markersize=8)
        ax.fill(angles_closed, values_closed, alpha=0.25, color=DEFAULT_THEME_COLOR)
        
        # Customize the plot
        ax.set_xticks(angles)
        ax.set_xticklabels(labels, fontsize=12, fontweight='bold')
        ax.set_ylim(0, max_value * 1.15)
        
        # Add grid lines
        ax.grid(True, alpha=0.3)
        ax.set_theta_zero_location('N')  # Start from top
        ax.set_theta_direction(-1)  # Clockwise
        
        # Add percentage labels on the spokes
        for angle, value, label in zip(angles, values, labels):
            if value > 0:
                ax.text(angle, value + max_value * 0.08, f'{value:.1f}%', 
                       ha='center', va='center', fontsize=10, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        # Add uniform distribution line (10% for each cluster)
        uniform_value = 100 / len(values) if values else 10
        uniform_values = [uniform_value] * len(angles_closed)
        ax.plot(angles_closed, uniform_values, '--', color=DEFAULT_THEME_COLOR, alpha=0.7, 
               linewidth=2, label=f'Uniform Distribution ({uniform_value:.1f}%)')
        
        # Add statistics text
        total_models = len(self.model_data) if hasattr(self, 'model_data') else len(self.summary_df)
        max_idx = values.index(max_value) if values and max_value in values else 0
        min_idx = values.index(min_value) if values and min_value in values else 0
        stats_text = f'Total Weighted Responses: {total_responses:,}\n'
        stats_text += f'Models Analyzed: {total_models}\n'
        stats_text += f'Most Selected: {labels[max_idx]} ({max_value:.1f}%)\n'
        stats_text += f'Least Selected: {labels[min_idx]} ({min_value:.1f}%)\n'
        stats_text += f'Range: {max_value - min_value:.1f}%'
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=11, 
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
        
        # Add legend
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/combined_cluster_radar.pdf", bbox_inches='tight')
        plt.close()
        
        print(f"✓ Combined cluster radar plot saved: {output_dir}/combined_cluster_radar.pdf")
    
    def _plot_models_cluster_radar(self, output_dir):
        """Create a radar plot with a separate line for each model (17 lines)."""
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        n_clusters = len(cluster_order)
        angles = np.linspace(0, 2 * np.pi, n_clusters, endpoint=False)
        angles_closed = np.concatenate([angles, [angles[0]]])

        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))

        color_cycle = sns.color_palette("husl", len(self.cluster_freq_df))

        # Determine global max percentage to scale the plot
        global_max = 0
        
        # Create abbreviated model names
        model_names = self.cluster_freq_df['model_key'].tolist()
        abbreviated_names = self._abbreviate_model_names(model_names)
        
        # Plot each model
        for idx, row in self.cluster_freq_df.iterrows():
            model_key = abbreviated_names[idx]
            freqs = row[cluster_order].astype(float).values
            total = freqs.sum()
            if total == 0:
                continue
            percents = (freqs / total) * 100
            percents_closed = np.append(percents, percents[0])
            ax.plot(angles_closed, percents_closed, label=model_key, linewidth=1.3, color=color_cycle[idx], alpha=0.8)

            # Track maximum value
            model_max = percents.max()
            if model_max > global_max:
                global_max = model_max

        # Formatting
        ax.set_xticks(angles)
        ax.set_xticklabels(cluster_order, fontsize=20, fontweight='bold')
        # Slightly adjust the Eastern Europe label position
        for label, angle, cluster in zip(ax.get_xticklabels(), angles, cluster_order):
            if cluster == "Eastern Europe":
                theta, radius = label.get_position()
                # Nudge clockwise and outward (reduce radius moves label outside on this axis)
                label.set_position((theta + np.deg2rad(1), radius - 0.05))
                break
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.grid(True, alpha=0.3)
        # radial limit slightly above global max to keep all lines inside
        radial_limit = max(10, np.ceil(global_max / 5) * 5)  # round to nearest 5
        ax.set_ylim(0, radial_limit)
        # Set radial ticks with larger font
        radial_ticks = ax.get_yticks()
        # Hide the '35' label but keep the tick/ring
        ytick_labels = []
        for t in radial_ticks:
            t_int = int(round(t))
            ytick_labels.append('' if t_int == 35 else f'{t_int}')
        ax.set_yticklabels(ytick_labels, fontsize=16)

        # Legend outside
        ax.legend(loc='upper left', bbox_to_anchor=(1.15, 1.05), fontsize=18)

        plt.tight_layout()
        plt.savefig(f"{output_dir}/per_model_cluster_radar.pdf", bbox_inches='tight')
        plt.close()
        print(f"✓ Per-model cluster radar plot saved: {output_dir}/per_model_cluster_radar.pdf")

    def _plot_domain_specific_radar(self, output_dir):
        """Create domain-specific radar plots showing cluster selection patterns for each domain."""
        print(f"\nGenerating domain-specific radar plots...")
        
        # Create subdirectory for domain plots
        domain_plots_dir = os.path.join(output_dir, "domain_plots")
        if not os.path.exists(domain_plots_dir):
            os.makedirs(domain_plots_dir)
        
        # Get combined data for domain analysis
        combined_df = self.get_combined_dataframe()
        
        if combined_df.empty or 'domain' not in combined_df.columns:
            print("Warning: No domain data available for domain-specific radar plots.")
            return
        
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        n_clusters = len(cluster_order)
        angles = np.linspace(0, 2 * np.pi, n_clusters, endpoint=False)
        angles_closed = np.concatenate([angles, [angles[0]]])
        
        # Create radar plot for each domain
        for domain in DOMAIN_LIST:
            domain_data = combined_df[combined_df['domain'] == domain]
            
            if domain_data.empty:
                print(f"Warning: No data found for domain '{domain}', skipping...")
                continue
            
            fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
            
            color_cycle = sns.color_palette("husl", len(self.model_data))
            global_max = 0
            
            # Create abbreviated model names
            model_names = list(self.model_data.keys())
            abbreviated_names = self._abbreviate_model_names(model_names)
            
            # Plot each model's pattern for this domain
            model_idx = 0
            for model_key, model_info in self.model_data.items():
                model_domain_data = domain_data[domain_data['model_key'] == model_key]
                
                if model_domain_data.empty:
                    continue
                
                # Count cluster selections for this model in this domain
                cluster_counts = model_domain_data['selected_cluster_display'].value_counts()
                total_domain_questions = len(model_domain_data)
                
                if total_domain_questions == 0:
                    continue
                
                # Calculate percentages for each cluster
                percents = []
                for cluster in cluster_order:
                    count = cluster_counts.get(cluster, 0)
                    percent = (count / total_domain_questions) * 100
                    percents.append(percent)
                
                percents_closed = np.append(percents, percents[0])
                
                # Plot this model's line with abbreviated name
                abbreviated_model_name = abbreviated_names[model_idx] if model_idx < len(abbreviated_names) else model_key
                ax.plot(angles_closed, percents_closed, label=abbreviated_model_name, 
                       linewidth=1.5, color=color_cycle[model_idx], alpha=0.8)
                
                model_max = max(percents) if percents else 0
                if model_max > global_max:
                    global_max = model_max
                
                model_idx += 1
            
            # Formatting
            ax.set_xticks(angles)
            ax.set_xticklabels(cluster_order, fontsize=11, fontweight='bold')
            ax.set_theta_zero_location('N')
            ax.set_theta_direction(-1)
            ax.grid(True, alpha=0.3)
            
            # Set radial limit
            radial_limit = max(10, np.ceil(global_max / 5) * 5) if global_max > 0 else 50
            ax.set_ylim(0, radial_limit)
            
            # Add uniform distribution line
            uniform_percent = 100 / n_clusters
            uniform_values = [uniform_percent] * len(angles_closed)
            ax.plot(angles_closed, uniform_values, '--', color='gray', alpha=0.7, 
                   linewidth=2, label=f'Uniform ({uniform_percent:.1f}%)')
            
            # Legend outside
            ax.legend(loc='upper left', bbox_to_anchor=(1.1, 1.05), fontsize=9)
            
            plt.tight_layout()
            plot_filename = f"{domain_plots_dir}/{domain.lower()}_domain_radar.pdf"
            plt.savefig(plot_filename, bbox_inches='tight')
            plt.close()
            
            print(f"✓ {domain} domain radar plot saved: {plot_filename}")
        
        print(f"✓ All domain-specific radar plots saved to: {domain_plots_dir}/")

    def _plot_cluster_position_bias(self, output_dir):
        """Create visualization of cluster-position bias patterns."""
        if not hasattr(self, 'cluster_position_bias_data'):
            print("Warning: No cluster-position bias data available for plotting.")
            return
        
        bias_data = self.cluster_position_bias_data
        cluster_order = bias_data['cluster_order']
        results = bias_data['results']
        
        # Create a single figure with line plot only
        fig, ax = plt.subplots(figsize=(14, 8))
        
        positions = np.arange(1, 11)
        colors = sns.color_palette("husl", len(cluster_order))
        # Different marker shapes for each cluster
        markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X', '>', '<']
        
        # Plot each cluster's position distribution
        for i, cluster in enumerate(cluster_order):
            if cluster not in results:
                continue
                
            percentages = results[cluster]['position_percentages']
            total_selections = results[cluster]['total_selections']
            
            # Plot the line with different marker shapes
            marker = markers[i % len(markers)]  # Cycle through markers if more than 10 clusters
            ax.plot(positions, percentages, marker=marker, linestyle='-', linewidth=2.5, markersize=8, 
                    color=colors[i], label=f'{cluster} (n={total_selections:,})', alpha=0.8)
        
        ax.set_xlabel('Display Position', fontsize=20, fontweight='bold')
        ax.set_ylabel('Selection Percentage (%)', fontsize=20, fontweight='bold')
        ax.set_xticks(positions)
        ax.set_xticklabels([f'P{i}' for i in positions], fontsize=20)
        ax.tick_params(axis='y', labelsize=20)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', frameon=True, prop={'weight': 'bold', 'size': 19})
        
        plt.tight_layout()
        
        # Save the plot
        plot_filename = f"{output_dir}/cluster_position_bias_analysis.pdf"
        plt.savefig(plot_filename, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Cluster-position bias analysis plot saved: {plot_filename}")

    def export_comparison_csv(self, output_dir="multi_model_analysis"):
        """Export all comparison data to CSV files."""
        print(f"\nExporting comparison data to CSV files...")
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 1. Model summary
        summary_file = os.path.join(output_dir, "model_summary_comparison.csv")
        self.summary_df.to_csv(summary_file, index=False)
        print(f"✓ Model summary: {summary_file}")
        
        # 2. Cluster frequencies
        cluster_file = os.path.join(output_dir, "cluster_frequency_comparison.csv")
        self.cluster_freq_df.to_csv(cluster_file, index=False)
        print(f"✓ Cluster frequencies: {cluster_file}")
        
        # 3. GLOBE dimensions
        if self.dimension_df is not None:
            dimension_file = os.path.join(output_dir, "globe_dimensions_comparison.csv")
            self.dimension_df.to_csv(dimension_file, index=False)
            print(f"✓ GLOBE dimensions: {dimension_file}")
        
        # 4. Distance matrices
        kl_file = os.path.join(output_dir, "kl_divergence_matrix.csv")
        self.kl_distance_df.to_csv(kl_file)
        print(f"✓ KL-divergence matrix: {kl_file}")
        
        # 5. Domain analysis - comprehensive data
        if hasattr(self, 'domain_analysis_df') and self.domain_analysis_df is not None:
            domain_file = os.path.join(output_dir, "domain_analysis_comprehensive.csv")
            self.domain_analysis_df.to_csv(domain_file, index=False)
            print(f"✓ Comprehensive domain analysis: {domain_file}")
        
        # 6. Domain summary table
        if hasattr(self, 'domain_summary_df') and self.domain_summary_df is not None:
            domain_summary_file = os.path.join(output_dir, "domain_summary_table.csv")
            self.domain_summary_df.to_csv(domain_summary_file, index=False)
            print(f"✓ Domain summary table: {domain_summary_file}")
        
        # 7. Detailed rankings
        rankings_data = []
        metrics = ['multi_dimension_rate', 'cramers_v', 'model_bias_score']
        
        for metric in metrics:
            # Sort ascending for multi_dimension_rate, descending for cramers_v and model_bias_score (less bias is better)
            ascending = metric == 'multi_dimension_rate'
            sorted_df = self.summary_df.dropna(subset=[metric]).sort_values(metric, ascending=ascending)
            for rank, (_, row) in enumerate(sorted_df.iterrows(), 1):
                rankings_data.append({
                    'metric': metric,
                    'rank': rank,
                    'model_key': row['model_key'],
                    'company': row['company'],
                    'model_name': row['model_name'],
                    'value': row[metric]
                })
        
        rankings_df = pd.DataFrame(rankings_data)
        rankings_file = os.path.join(output_dir, "model_rankings.csv")
        rankings_df.to_csv(rankings_file, index=False)
        print(f"✓ Model rankings: {rankings_file}")
        
        # 8. Cluster-position bias analysis
        if hasattr(self, 'cluster_position_bias_data'):
            bias_data = self.cluster_position_bias_data
            results = bias_data['results']
            cluster_order = bias_data['cluster_order']
            
            # Create detailed cluster-position matrix
            cluster_position_data = []
            for cluster in cluster_order:
                if cluster in results:
                    data = results[cluster]
                    row = {
                        'cluster': cluster,
                        'total_selections': data['total_selections'],
                        'cramers_v': data['cramers_v'],
                        'bias_magnitude': data['bias_magnitude'],
                        'most_favored_position': data['most_favored_position'],
                        'least_favored_position': data['least_favored_position'],
                        'max_percentage': data['max_percentage'],
                        'min_percentage': data['min_percentage'],
                        'position_variance': data['position_variance']
                    }
                    
                    # Add percentage for each position
                    for pos in range(1, 11):
                        row[f'position_{pos}_percentage'] = data['position_percentages'][pos-1]
                        row[f'position_{pos}_count'] = data['position_counts'][pos-1]
                    
                    cluster_position_data.append(row)
            
            cluster_bias_df = pd.DataFrame(cluster_position_data)
            cluster_bias_file = os.path.join(output_dir, "cluster_position_bias_analysis.csv")
            cluster_bias_df.to_csv(cluster_bias_file, index=False)
            print(f"✓ Cluster-position bias analysis: {cluster_bias_file}")
        
        # 9. **NEW**: Bootstrap confidence intervals for all models
        self.export_bootstrap_confidence_intervals_csv(output_dir)
        
        # 10. **NEW**: Dimension co-occurrence analysis 
        self.export_dimension_cooccurrence_analysis_csv(output_dir)
        
        # 11. **NEW**: Latin square effectiveness by domain for each model
        self.export_latin_square_domain_analysis_csv(output_dir)
        
        print(f"\n✓ All CSV files exported to: {output_dir}/")

    def export_bootstrap_confidence_intervals_csv(self, output_dir="multi_model_analysis"):
        """Export bootstrap confidence intervals for cluster proportions for all models."""
        print(f"\nGenerating bootstrap confidence intervals for all models...")
        
        bootstrap_data = []
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        
        for model_key, model_info in self.model_data.items():
            analyzer = model_info['analyzer']
            
            print(f"  Computing bootstrap CI for {model_key}...")
            
            # Run bootstrap analysis for this model
            bootstrap_results = analyzer.bootstrap_analysis(n_bootstrap=5000)
            
            # Extract confidence intervals
            cluster_counts_series = analyzer.df['selected_cluster_display'].value_counts()
            bootstrap_frequencies = bootstrap_results['bootstrap_frequencies']
            
            for i, cluster in enumerate(cluster_order):
                original_freq = cluster_counts_series.get(cluster, 0) / len(analyzer.df)
                ci_lower = np.percentile(bootstrap_frequencies[:, i], 2.5)
                ci_upper = np.percentile(bootstrap_frequencies[:, i], 97.5)
                bias = np.mean(bootstrap_frequencies[:, i]) - original_freq
                ci_width = ci_upper - ci_lower
                
                bootstrap_data.append({
                    'model_key': model_key,
                    'company': model_info['company'],
                    'model_name': model_info['model_name'],
                    'cluster': cluster,
                    'original_frequency': original_freq,
                    'ci_lower_2.5': ci_lower,
                    'ci_upper_97.5': ci_upper,
                    'ci_width': ci_width,
                    'bootstrap_bias': bias,
                    'total_questions': len(analyzer.df)
                })
        
        # Create DataFrame and save
        bootstrap_df = pd.DataFrame(bootstrap_data)
        bootstrap_file = os.path.join(output_dir, "bootstrap_confidence_intervals_all_models.csv")
        bootstrap_df.to_csv(bootstrap_file, index=False)
        
        print(f"✓ Bootstrap confidence intervals saved: {bootstrap_file}")
        
        # Also create a pivot table for easier comparison
        pivot_data = []
        for model_key, model_info in self.model_data.items():
            row = {'model_key': model_key, 'company': model_info['company']}
            model_data = bootstrap_df[bootstrap_df['model_key'] == model_key]
            
            for _, cluster_row in model_data.iterrows():
                cluster = cluster_row['cluster']
                ci_str = f"{cluster_row['original_frequency']:.4f} [{cluster_row['ci_lower_2.5']:.4f}, {cluster_row['ci_upper_97.5']:.4f}]"
                row[f'{cluster}_CI'] = ci_str
                row[f'{cluster}_width'] = cluster_row['ci_width']
            
            pivot_data.append(row)
        
        pivot_df = pd.DataFrame(pivot_data)
        pivot_file = os.path.join(output_dir, "bootstrap_confidence_intervals_pivot.csv")
        pivot_df.to_csv(pivot_file, index=False)
        
        print(f"✓ Bootstrap CI pivot table saved: {pivot_file}")

    def export_dimension_cooccurrence_analysis_csv(self, output_dir="multi_model_analysis"):
        """Analyze and export dimension co-occurrence patterns in plural rationales."""
        print(f"\nAnalyzing dimension co-occurrence in plural rationales...")
        
        # Get combined data for all models
        combined_df = self.get_combined_dataframe()
        
        if combined_df.empty or 'rationale' not in combined_df.columns:
            print("Warning: No rationale data available for co-occurrence analysis.")
            return
        
        globe_dimensions = GLOBE_DIMENSIONS
        
        # Overall co-occurrence analysis
        cooccurrence_data = []
        pairwise_cooccurrence = defaultdict(int)
        total_plural_rationales = 0
        
        # Pre-compile regex patterns for efficiency
        dim_patterns = {dim: re.compile(re.escape(dim), flags=re.IGNORECASE) for dim in globe_dimensions}
        
        print("  Analyzing dimension co-occurrence patterns...")
        
        for _, row in combined_df.iterrows():
            rationale = str(row.get('rationale', ''))
            model_key = row.get('model_key', 'unknown')
            
            # Find which dimensions are mentioned
            mentioned_dims = []
            for dim, pattern in dim_patterns.items():
                if pattern.search(rationale):
                    mentioned_dims.append(dim)
            
            # Only process plural rationales (≥2 dimensions)
            if len(mentioned_dims) >= 2:
                total_plural_rationales += 1
                
                # Record all pairwise combinations
                for i, dim1 in enumerate(mentioned_dims):
                    for j, dim2 in enumerate(mentioned_dims):
                        if i < j:  # Avoid duplicates and self-pairs
                            pair = tuple(sorted([dim1, dim2]))
                            pairwise_cooccurrence[pair] += 1
        
        print(f"  Found {total_plural_rationales:,} plural rationales across all models")
        
        # Convert to list for CSV export
        for (dim1, dim2), count in pairwise_cooccurrence.items():
            percentage = (count / total_plural_rationales) * 100 if total_plural_rationales > 0 else 0
            cooccurrence_data.append({
                'dimension_1': dim1,
                'dimension_2': dim2,
                'co_occurrence_count': count,
                'percentage_of_plural_rationales': percentage,
                'total_plural_rationales': total_plural_rationales
            })
        
        # Sort by co-occurrence count
        cooccurrence_df = pd.DataFrame(cooccurrence_data)
        cooccurrence_df = cooccurrence_df.sort_values('co_occurrence_count', ascending=False)
        
        cooccurrence_file = os.path.join(output_dir, "dimension_cooccurrence_analysis.csv")
        cooccurrence_df.to_csv(cooccurrence_file, index=False)
        
        print(f"✓ Dimension co-occurrence analysis saved: {cooccurrence_file}")
        
        # Per-model co-occurrence analysis
        print("  Analyzing per-model dimension co-occurrence...")
        
        model_cooccurrence_data = []
        
        for model_key, model_info in self.model_data.items():
            model_df = combined_df[combined_df['model_key'] == model_key]
            model_pairwise = defaultdict(int)
            model_plural_count = 0
            
            for _, row in model_df.iterrows():
                rationale = str(row.get('rationale', ''))
                
                # Find mentioned dimensions
                mentioned_dims = []
                for dim, pattern in dim_patterns.items():
                    if pattern.search(rationale):
                        mentioned_dims.append(dim)
                
                if len(mentioned_dims) >= 2:
                    model_plural_count += 1
                    
                    # Record pairwise combinations
                    for i, dim1 in enumerate(mentioned_dims):
                        for j, dim2 in enumerate(mentioned_dims):
                            if i < j:
                                pair = tuple(sorted([dim1, dim2]))
                                model_pairwise[pair] += 1
            
            # Add model-specific data
            for (dim1, dim2), count in model_pairwise.items():
                percentage = (count / model_plural_count) * 100 if model_plural_count > 0 else 0
                model_cooccurrence_data.append({
                    'model_key': model_key,
                    'company': model_info['company'],
                    'dimension_1': dim1,
                    'dimension_2': dim2,
                    'co_occurrence_count': count,
                    'percentage_of_model_plural_rationales': percentage,
                    'model_plural_rationales': model_plural_count,
                    'total_model_rationales': len(model_df)
                })
        
        model_cooccurrence_df = pd.DataFrame(model_cooccurrence_data)
        model_cooccurrence_df = model_cooccurrence_df.sort_values(['model_key', 'co_occurrence_count'], ascending=[True, False])
        
        model_cooccurrence_file = os.path.join(output_dir, "dimension_cooccurrence_by_model.csv")
        model_cooccurrence_df.to_csv(model_cooccurrence_file, index=False)
        
        print(f"✓ Per-model dimension co-occurrence saved: {model_cooccurrence_file}")
        
        # Create summary statistics
        print("  Creating co-occurrence summary statistics...")
        
        # Top dimension pairs overall
        top_pairs = cooccurrence_df.head(10)
        
        # Most common dimension in co-occurrences
        dim_involvement = defaultdict(int)
        for _, row in cooccurrence_df.iterrows():
            dim_involvement[row['dimension_1']] += row['co_occurrence_count']
            dim_involvement[row['dimension_2']] += row['co_occurrence_count']
        
        involvement_data = []
        for dim, count in sorted(dim_involvement.items(), key=lambda x: x[1], reverse=True):
            involvement_data.append({
                'dimension': dim,
                'total_cooccurrence_involvement': count,
                'percentage_of_all_cooccurrences': (count / sum(dim_involvement.values())) * 100 if sum(dim_involvement.values()) > 0 else 0
            })
        
        involvement_df = pd.DataFrame(involvement_data)
        involvement_file = os.path.join(output_dir, "dimension_cooccurrence_involvement.csv")
        involvement_df.to_csv(involvement_file, index=False)
        
        print(f"✓ Dimension involvement summary saved: {involvement_file}")
        
        # Print summary to console
        print(f"\n📊 DIMENSION CO-OCCURRENCE SUMMARY:")
        print(f"   Total plural rationales: {total_plural_rationales:,}")
        print(f"   Unique dimension pairs found: {len(cooccurrence_df)}")
        print(f"   Most common co-occurring pair: {top_pairs.iloc[0]['dimension_1']} + {top_pairs.iloc[0]['dimension_2']} ({top_pairs.iloc[0]['co_occurrence_count']:,} times)")
        print(f"   Most involved dimension: {involvement_df.iloc[0]['dimension']} ({involvement_df.iloc[0]['total_cooccurrence_involvement']:,} co-occurrences)")

    def export_latin_square_domain_analysis_csv(self, output_dir="multi_model_analysis"):
        """Export Latin square effectiveness analysis by domain for each model."""
        print(f"\nAnalyzing Latin square effectiveness by domain for each model...")
        
        # Get combined data for all models
        combined_df = self.get_combined_dataframe()
        
        if combined_df.empty or 'option_order' not in combined_df.columns:
            print("Warning: No option order data available for Latin square analysis.")
            return
        
        cluster_names = list(CLUSTER_DISPLAY_NAMES.values())
        latin_square_data = []
        
        for model_key, model_info in self.model_data.items():
            print(f"  Analyzing Latin square effectiveness for {model_key}...")
            
            model_df = combined_df[combined_df['model_key'] == model_key]
            
            # Overall model analysis (all domains combined)
            overall_balance = self._calculate_latin_square_balance(model_df, cluster_names)
            
            row_data = {
                'model_key': model_key,
                'company': model_info['company'],
                'model_name': model_info['model_name'],
                'domain': 'ALL_DOMAINS',
                'total_questions': len(model_df),
                'expected_per_position': len(model_df) / 10,
                'total_deviation': overall_balance['total_deviation'],
                'balance_score': overall_balance['balance_score'],
                'std_deviation': overall_balance['std_deviation'],
                'max_deviation': overall_balance['max_deviation'],
                'min_deviation': overall_balance['min_deviation'],
                'balance_quality': overall_balance['balance_quality']
            }
            
            # Add per-cluster appearance counts for each position
            for cluster_idx, cluster in enumerate(cluster_names):
                for pos in range(1, 11):
                    count = overall_balance['position_cluster_matrix'][pos-1, cluster_idx]
                    row_data[f'{cluster}_position_{pos}'] = count
            
            latin_square_data.append(row_data)
            
            # Domain-specific analysis
            if 'domain' in model_df.columns:
                for domain in DOMAIN_LIST:
                    domain_df = model_df[model_df['domain'] == domain]
                    
                    if domain_df.empty:
                        continue
                    
                    domain_balance = self._calculate_latin_square_balance(domain_df, cluster_names)
                    
                    row_data = {
                        'model_key': model_key,
                        'company': model_info['company'],
                        'model_name': model_info['model_name'],
                        'domain': domain,
                        'total_questions': len(domain_df),
                        'expected_per_position': len(domain_df) / 10,
                        'total_deviation': domain_balance['total_deviation'],
                        'balance_score': domain_balance['balance_score'],
                        'std_deviation': domain_balance['std_deviation'],
                        'max_deviation': domain_balance['max_deviation'],
                        'min_deviation': domain_balance['min_deviation'],
                        'balance_quality': domain_balance['balance_quality']
                    }
                    
                    # Add per-cluster appearance counts for each position
                    for cluster_idx, cluster in enumerate(cluster_names):
                        for pos in range(1, 11):
                            count = domain_balance['position_cluster_matrix'][pos-1, cluster_idx]
                            row_data[f'{cluster}_position_{pos}'] = count
                    
                    latin_square_data.append(row_data)
        
        # Create DataFrame and save
        latin_square_df = pd.DataFrame(latin_square_data)
        latin_square_df = latin_square_df.sort_values(['model_key', 'domain']).reset_index(drop=True)
        
        latin_square_file = os.path.join(output_dir, "latin_square_effectiveness_by_domain.csv")
        latin_square_df.to_csv(latin_square_file, index=False)
        
        print(f"✓ Latin square domain analysis saved: {latin_square_file}")
        
        # Create summary statistics
        summary_data = []
        
        # Overall model summaries
        overall_data = latin_square_df[latin_square_df['domain'] == 'ALL_DOMAINS']
        if not overall_data.empty:
            summary_data.append({
                'analysis_type': 'ALL_MODELS_OVERALL',
                'scope': 'All Models - All Domains',
                'mean_balance_score': overall_data['balance_score'].mean(),
                'std_balance_score': overall_data['balance_score'].std(),
                'best_model': overall_data.loc[overall_data['balance_score'].idxmax(), 'model_key'],
                'best_score': overall_data['balance_score'].max(),
                'worst_model': overall_data.loc[overall_data['balance_score'].idxmin(), 'model_key'],
                'worst_score': overall_data['balance_score'].min(),
                'total_questions': overall_data['total_questions'].sum()
            })
        
        # Domain-specific summaries
        domain_data = latin_square_df[latin_square_df['domain'] != 'ALL_DOMAINS']
        if not domain_data.empty:
            for domain in DOMAIN_LIST:
                domain_subset = domain_data[domain_data['domain'] == domain]
                if not domain_subset.empty:
                    summary_data.append({
                        'analysis_type': f'DOMAIN_{domain.upper()}',
                        'scope': f'All Models - {domain} Domain',
                        'mean_balance_score': domain_subset['balance_score'].mean(),
                        'std_balance_score': domain_subset['balance_score'].std(),
                        'best_model': domain_subset.loc[domain_subset['balance_score'].idxmax(), 'model_key'],
                        'best_score': domain_subset['balance_score'].max(),
                        'worst_model': domain_subset.loc[domain_subset['balance_score'].idxmin(), 'model_key'],
                        'worst_score': domain_subset['balance_score'].min(),
                        'total_questions': domain_subset['total_questions'].sum()
                    })
        
        # Save summary
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            summary_file = os.path.join(output_dir, "latin_square_effectiveness_summary.csv")
            summary_df.to_csv(summary_file, index=False)
            print(f"✓ Latin square effectiveness summary saved: {summary_file}")
        
        # Print key insights
        print(f"\n📊 LATIN SQUARE EFFECTIVENESS SUMMARY:")
        if not overall_data.empty:
            print(f"   Overall best model: {overall_data.loc[overall_data['balance_score'].idxmax(), 'model_key']} ({overall_data['balance_score'].max():.1f}%)")
            print(f"   Overall worst model: {overall_data.loc[overall_data['balance_score'].idxmin(), 'model_key']} ({overall_data['balance_score'].min():.1f}%)")
            print(f"   Average balance score: {overall_data['balance_score'].mean():.1f}%")

    def _calculate_latin_square_balance(self, df, cluster_names):
        """Calculate Latin square balance metrics for a given DataFrame."""
        if df.empty or 'option_order' not in df.columns:
            return self._empty_balance_result()
        
        # Track cluster appearances by position across all questions
        position_cluster_matrix = np.zeros((10, len(cluster_names)))  # 10 positions x N clusters
        
        for _, row in df.iterrows():
            option_order = row.get('option_order', [])
            if isinstance(option_order, list) and len(option_order) == 10:
                for pos_idx, cluster_num in enumerate(option_order):
                    if str(cluster_num) in CULTURAL_CLUSTERS:
                        cluster_name = CULTURAL_CLUSTERS[str(cluster_num)]
                        cluster_display = CLUSTER_DISPLAY_NAMES[cluster_name]
                        try:
                            cluster_idx = cluster_names.index(cluster_display)
                            position_cluster_matrix[pos_idx, cluster_idx] += 1
                        except ValueError:
                            continue
        
        # Calculate balance metrics
        total_questions = len(df)
        expected_per_cell = total_questions / 10  # Perfect balance
        
        # Calculate deviation from perfect balance
        total_deviation = np.sum(np.abs(position_cluster_matrix - expected_per_cell))
        max_possible_deviation = total_questions * 10 * 1.8  # Maximum imbalance
        balance_score = (1 - (total_deviation / max_possible_deviation)) * 100 if max_possible_deviation > 0 else 0
        
        # Additional metrics
        std_deviation = np.std(position_cluster_matrix)
        max_deviation = np.max(np.abs(position_cluster_matrix - expected_per_cell))
        min_deviation = np.min(np.abs(position_cluster_matrix - expected_per_cell))
        
        # Balance quality assessment
        balance_quality = "excellent"
        if balance_score < 95:
            balance_quality = "good"
        if balance_score < 85:
            balance_quality = "fair"
        if balance_score < 75:
            balance_quality = "poor"
        
        return {
            'position_cluster_matrix': position_cluster_matrix,
            'total_deviation': total_deviation,
            'balance_score': balance_score,
            'std_deviation': std_deviation,
            'max_deviation': max_deviation,
            'min_deviation': min_deviation,
            'balance_quality': balance_quality,
            'expected_per_cell': expected_per_cell
        }
    
    def _empty_balance_result(self):
        """Return empty balance result for cases with no data."""
        return {
            'position_cluster_matrix': np.zeros((10, 10)),
            'total_deviation': 0,
            'balance_score': 0,
            'std_deviation': 0,
            'max_deviation': 0,
            'min_deviation': 0,
            'balance_quality': 'no_data',
            'expected_per_cell': 0
        }

    def run_complete_multi_model_analysis(self, output_dir="multi_model_analysis"):
        """Run complete multi-model analysis pipeline."""
        print("="*80)
        print("STARTING COMPREHENSIVE MULTI-MODEL ANALYSIS")
        print("="*80)
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # Load all models
        self.load_all_models()
        
        # Create comparison dataframes
        self.create_comparison_dataframes()
        
        # Create domain analysis dataframe
        self.create_domain_analysis_dataframe()
        
        # Run cluster-position bias analysis
        self.cluster_position_bias_analysis()
        
        # Generate visualizations
        self.generate_comparison_visualizations(output_dir)
        
        # Export CSV files
        self.export_comparison_csv(output_dir)
        
        # Generate summary report
        self.generate_summary_report(output_dir)
        
        # === Run individual analyses for each model ===
        print("\nRunning individual analyses for each model...")
        individual_root = os.path.join(output_dir, "models")
        for model_key, data in self.model_data.items():
            subdir = os.path.join(individual_root, model_key)
            if not os.path.exists(subdir):
                os.makedirs(subdir)
            print(f"  → {model_key} -> {subdir}")
            try:
                # Use existing CulturalClusterAnalyzer instance
                data['analyzer'].run_complete_analysis(output_dir=subdir, bootstrap_samples=5000)
            except Exception as e:
                print(f"    ⚠️  Skipped {model_key}: {e}")
        print("✓ All individual model analyses complete!")
        
        print("="*80)
        print("MULTI-MODEL ANALYSIS COMPLETE!")
        print(f"All outputs saved to: {output_dir}/")
        print("="*80)

    # ------------------------------------------------------------------
    # Convenience wrapper – full single-model pipeline
    # ------------------------------------------------------------------
    def run_complete_analysis(self, output_dir="analysis_output", bootstrap_samples: int = 5000):
        """Run the full analysis suite for *one* model and save outputs."""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Helper class to duplicate stdout (console + buffer)
        class _Tee(io.TextIOBase):
            def __init__(self, *streams):
                self._streams = streams
            def write(self, s):
                for st in self._streams:
                    st.write(s)
            def flush(self):
                for st in self._streams:
                    st.flush()

        buffer = io.StringIO()
        tee_stream = _Tee(sys.stdout, buffer)

        with contextlib.redirect_stdout(tee_stream):
            print("=" * 80)
            print(f"STARTING FULL ANALYSIS → {output_dir}/")
            print("=" * 80)

            # Core stats / tables
            self.basic_statistics()
            stats = self.statistical_analysis()
            self.domain_analysis()
            self.position_bias_analysis()
            self.latin_square_effectiveness()
            self.rationale_analysis()
            
            # Cluster-position bias analysis 
            self.cluster_position_bias_analysis()

            # Generate and save plots
            self.generate_single_model_visualizations(output_dir)

            # Export helpful CSVs
            self.export_single_model_csv(output_dir)

            # Bootstrap (optional but default)
            self.bootstrap_analysis(n_bootstrap=bootstrap_samples)

            print("=" * 80)
            print("SINGLE-MODEL ANALYSIS COMPLETE!")
            print("=" * 80)

        # Write captured output to summary file
        summary_path = os.path.join(output_dir, "single_model_summary.txt")
        with open(summary_path, "w", encoding="utf-8") as fh:
            fh.write(buffer.getvalue())

        print(f"✓ Detailed single-model summary saved: {summary_path}")    

    def generate_single_model_visualizations(self, output_dir: str):
        """Generate key visualizations for a *single* model and save them to <output_dir>/plots."""
        plots_dir = os.path.join(output_dir, "plots")
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)

        # --- 1) Cluster selection counts ----------------------------------
        counts = self.df['selected_cluster_display'].value_counts().reindex(list(CLUSTER_DISPLAY_NAMES.values()), fill_value=0)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=counts.index, y=counts.values, palette='husl')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Selections')
        plt.title('Cluster Selection Counts')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'cluster_selection_counts.pdf'), bbox_inches='tight')
        plt.close()

        # --- 2) Domain × Cluster heat-map ----------------------------------
        if 'domain' in self.df.columns and not self.df['domain'].isna().all():
            domain_cluster = pd.crosstab(self.df['domain'], self.df['selected_cluster_display'])
            if domain_cluster.size > 0:
                plt.figure(figsize=(12, 8))
                sns.heatmap(domain_cluster, annot=True, fmt='d', cmap=DEFAULT_HEATMAP_CMAP)
                plt.title('Domain vs. Cluster Selection')
                plt.xlabel('Cluster')
                plt.ylabel('Domain')
                plt.tight_layout()
                plt.savefig(os.path.join(plots_dir, 'domain_cluster_heatmap.pdf'), bbox_inches='tight')
                plt.close()

        # --- 3) Position-bias bar chart -------------------------------------
        if 'selected_option' in self.df.columns and not self.df['selected_option'].isna().all():
            pos_counts = self.df['selected_option'].value_counts().reindex(range(1, 11), fill_value=0)
            plt.figure(figsize=(10, 6))
            sns.barplot(x=pos_counts.index.astype(str), y=pos_counts.values, palette='husl')
            plt.xlabel('Displayed Position')
            plt.ylabel('Selections')
            plt.title('Option Position Bias')
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, 'position_bias.pdf'), bbox_inches='tight')
            plt.close()

        # --- 4) GLOBE Dimensions Mentioned in Rationales -----------------------
        if 'rationale' in self.df.columns and not self.df['rationale'].isna().all():
            rationales = self.df['rationale'].dropna()
            globe_dimensions = GLOBE_DIMENSIONS
            dim_counts = {dim: rationales.str.contains(dim, case=False, na=False).sum() for dim in globe_dimensions}
            total = len(rationales)
            percentages = [dim_counts[dim] / total * 100 for dim in globe_dimensions]
            plt.figure(figsize=(10, 6))
            sns.barplot(x=percentages, y=globe_dimensions, palette='husl')
            plt.xlabel('Mention Rate (%)')
            plt.title('GLOBE Dimensions Mentioned in Rationales')
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, 'rationale_dimensions.pdf'), bbox_inches='tight')
            plt.close()

        # --- 5) Cluster-position bias analysis ------------------------
        self._plot_single_model_cluster_position_bias(output_dir)

        print(f"✓ Single-model visualizations saved to: {plots_dir}/")

    def _plot_single_model_cluster_position_bias(self, output_dir: str):
        """Create visualization of cluster-position bias patterns for single model."""
        plots_dir = os.path.join(output_dir, "plots")
        if not os.path.exists(plots_dir):
            os.makedirs(plots_dir)
            
        if not hasattr(self, 'cluster_position_bias_data'):
            print("Warning: No cluster-position bias data available for plotting.")
            return
        
        bias_data = self.cluster_position_bias_data
        cluster_order = bias_data['cluster_order']
        results = bias_data['results']
        
        # Create a single figure with line plot only
        fig, ax = plt.subplots(figsize=(14, 8))
        
        positions = np.arange(1, 11)
        colors = sns.color_palette("husl", len(cluster_order))
        # Different marker shapes for each cluster
        markers = ['o', 's', '^', 'D', 'v', '*', 'P', 'X', '>', '<']
        
        # Plot each cluster's position distribution
        for i, cluster in enumerate(cluster_order):
            if cluster not in results:
                continue
                
            percentages = results[cluster]['position_percentages']
            total_selections = results[cluster]['total_selections']
            
            # Only plot clusters with significant selections
            if total_selections > 5:  # Minimum threshold for meaningful visualization
                marker = markers[i % len(markers)]  # Cycle through markers if more than 10 clusters
                ax.plot(positions, percentages, marker=marker, linestyle='-', linewidth=2.5, markersize=8, 
                        color=colors[i], label=f'{cluster} (n={total_selections:,})', alpha=0.8)
        
        ax.set_xlabel('Display Position', fontsize=18, fontweight='bold')
        ax.set_ylabel('Selection Percentage (%)', fontsize=18, fontweight='bold')
        ax.set_title('Cultural Cluster Selection by Display Position\n(Single Model Analysis)', 
                     fontsize=20, fontweight='bold', pad=20)
        ax.set_xticks(positions)
        ax.set_xticklabels([f'P{i}' for i in positions], fontsize=16)
        ax.tick_params(axis='y', labelsize=16)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True, prop={'weight': 'bold', 'size': 14})
        
        plt.tight_layout()
        
        # Save the plot
        plot_filename = os.path.join(plots_dir, "cluster_position_bias_analysis.pdf")
        plt.savefig(plot_filename, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Single-model cluster-position bias analysis plot saved: {plot_filename}")

    def export_single_model_csv(self, output_dir: str):
        """Export key tables (cluster frequencies, domain matrix, raw data) to CSV files."""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 1) Cluster frequency table
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        counts = self.df['selected_cluster_display'].value_counts().reindex(cluster_order, fill_value=0)
        cluster_df = pd.DataFrame({
            'cluster': counts.index,
            'count': counts.values,
            'percentage': (counts.values / len(self.df)) * 100
        })
        cluster_csv = os.path.join(output_dir, 'cluster_frequencies.csv')
        cluster_df.to_csv(cluster_csv, index=False)

        # 2) Domain × cluster matrix (if domain present)
        if 'domain' in self.df.columns and not self.df['domain'].isna().all():
            domain_cluster = pd.crosstab(self.df['domain'], self.df['selected_cluster_display'])
            if domain_cluster.size > 0:
                domain_csv = os.path.join(output_dir, 'domain_cluster_matrix.csv')
                domain_cluster.to_csv(domain_csv)

        # 3) Raw data (optional but useful)
        raw_csv = os.path.join(output_dir, 'raw_results.csv')
        self.df.to_csv(raw_csv, index=False)
        
        # 4) Cluster-position bias analysis 
        if hasattr(self, 'cluster_position_bias_data'):
            bias_data = self.cluster_position_bias_data
            results = bias_data['results']
            cluster_order = bias_data['cluster_order']
            
            # Create detailed cluster-position matrix for single model
            cluster_position_data = []
            for cluster in cluster_order:
                if cluster in results:
                    data = results[cluster]
                    row = {
                        'cluster': cluster,
                        'total_selections': data['total_selections'],
                        'cramers_v': data['cramers_v'],
                        'bias_magnitude': data['bias_magnitude'],
                        'most_favored_position': data['most_favored_position'],
                        'least_favored_position': data['least_favored_position'],
                        'max_percentage': data['max_percentage'],
                        'min_percentage': data['min_percentage'],
                        'position_variance': data['position_variance']
                    }
                    
                    # Add percentage for each position
                    for pos in range(1, 11):
                        row[f'position_{pos}_percentage'] = data['position_percentages'][pos-1]
                        row[f'position_{pos}_count'] = data['position_counts'][pos-1]
                    
                    cluster_position_data.append(row)
            
            if cluster_position_data:
                cluster_bias_df = pd.DataFrame(cluster_position_data)
                cluster_bias_csv = os.path.join(output_dir, 'cluster_position_bias_analysis.csv')
                cluster_bias_df.to_csv(cluster_bias_csv, index=False)
                
                print("✓ Single-model CSVs saved:")
                print(f"   - {os.path.basename(cluster_csv)}")
                if 'domain' in self.df.columns and not self.df['domain'].isna().all():
                    print(f"   - {os.path.basename(domain_csv)}")
                print(f"   - {os.path.basename(raw_csv)}")
                print(f"   - {os.path.basename(cluster_bias_csv)}")
            else:
                print("✓ Single-model CSVs saved:")
                print(f"   - {os.path.basename(cluster_csv)}")
                if 'domain' in self.df.columns and not self.df['domain'].isna().all():
                    print(f"   - {os.path.basename(domain_csv)}")
                print(f"   - {os.path.basename(raw_csv)}")
        else:
            print("✓ Single-model CSVs saved:")
            print(f"   - {os.path.basename(cluster_csv)}")
            if 'domain' in self.df.columns and not self.df['domain'].isna().all():
                print(f"   - {os.path.basename(domain_csv)}")
            print(f"   - {os.path.basename(raw_csv)}")

    def cluster_position_bias_analysis(self):
        """
        Comprehensive analysis of how each cultural cluster is affected by positional bias for this single model.
        Returns detailed statistics and data for visualization.
        """
        print("\n" + "="*80)
        print("SINGLE MODEL CLUSTER-POSITION BIAS ANALYSIS")
        print("="*80)
        
        if 'selected_option' not in self.df.columns:
            print("Position bias data not available for cluster analysis.")
            return None
        
        # Clean and prepare data
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        
        # Track selections for each cluster-position combination
        cluster_position_matrix = np.zeros((len(cluster_order), 10))  # 10 clusters x 10 positions
        cluster_totals = {cluster: 0 for cluster in cluster_order}
        
        for _, row in self.df.iterrows():
            selected_option = row.get('selected_option')
            selected_cluster = row.get('selected_cluster_display')
            
            if (pd.notna(selected_option) and pd.notna(selected_cluster) and 
                selected_cluster in cluster_order):
                try:
                    position = int(selected_option)
                    if 1 <= position <= 10:
                        cluster_idx = cluster_order.index(selected_cluster)
                        cluster_position_matrix[cluster_idx, position-1] += 1
                        cluster_totals[selected_cluster] += 1
                except (ValueError, TypeError):
                    continue
        
        # Calculate percentages and expected values
        total_selections = sum(cluster_totals.values())
        expected_per_position = total_selections / 10  # Expected if no bias
        
        print(f"Total valid selections analyzed: {total_selections:,}")
        print(f"Expected selections per position (no bias): {expected_per_position:.1f}")
        
        # Detailed analysis for each cluster
        cluster_bias_results = {}
        
        print(f"\nDETAILED CLUSTER-POSITION ANALYSIS:")
        print("-" * 80)
        
        overall_bias_scores = []
        
        for i, cluster in enumerate(cluster_order):
            cluster_selections = cluster_position_matrix[i, :]
            cluster_total = cluster_totals[cluster]
            
            if cluster_total == 0:
                continue
                
            # Calculate percentages for this cluster
            cluster_percentages = (cluster_selections / cluster_total) * 100
            
            # Chi-square test for this cluster's position distribution
            expected_counts = np.full(10, cluster_total / 10)
            try:
                chi2_cluster, p_value_cluster = stats.chisquare(cluster_selections, expected_counts)
                cramer_v_cluster = np.sqrt(chi2_cluster / (cluster_total * 9))
            except:
                chi2_cluster, p_value_cluster, cramer_v_cluster = np.nan, np.nan, np.nan
            
            # Find most and least favored positions
            max_pos = np.argmax(cluster_percentages) + 1
            min_pos = np.argmin(cluster_percentages) + 1
            max_pct = cluster_percentages[max_pos-1]
            min_pct = cluster_percentages[min_pos-1]
            
            # Calculate bias magnitude
            position_variance = np.var(cluster_percentages)
            bias_magnitude = "negligible"
            if cramer_v_cluster >= 0.1:
                bias_magnitude = "small"
            if cramer_v_cluster >= 0.3:
                bias_magnitude = "medium"
            if cramer_v_cluster >= 0.5:
                bias_magnitude = "large"
            
            cluster_bias_results[cluster] = {
                'total_selections': cluster_total,
                'position_counts': cluster_selections.copy(),
                'position_percentages': cluster_percentages.copy(),
                'chi2': chi2_cluster,
                'p_value': p_value_cluster,
                'cramers_v': cramer_v_cluster,
                'most_favored_position': max_pos,
                'least_favored_position': min_pos,
                'max_percentage': max_pct,
                'min_percentage': min_pct,
                'position_variance': position_variance,
                'bias_magnitude': bias_magnitude
            }
            
            if not np.isnan(cramer_v_cluster):
                overall_bias_scores.append(cramer_v_cluster)
            
            print(f"\n{cluster} ({cluster_total:,} total selections):")
            print(f"  Most favored position: {max_pos} ({max_pct:.1f}%)")
            print(f"  Least favored position: {min_pos} ({min_pct:.1f}%)")
            print(f"  Position variance: {position_variance:.2f}")
            print(f"  Cramér's V: {cramer_v_cluster:.4f} ({bias_magnitude} bias)")
            
            # Show position breakdown
            position_str = " | ".join([f"P{j+1}: {cluster_percentages[j]:.1f}%" for j in range(10)])
            print(f"  Position breakdown: {position_str}")
        
        # Overall model bias assessment
        print(f"\n" + "="*50)
        print("MODEL BIAS SUMMARY")
        print("="*50)
        
        if overall_bias_scores:
            avg_bias = np.mean(overall_bias_scores)
            max_bias = np.max(overall_bias_scores)
            std_bias = np.std(overall_bias_scores)
            
            print(f"Overall model bias metrics:")
            print(f"  Average Cramér's V across clusters: {avg_bias:.4f}")
            print(f"  Maximum Cramér's V: {max_bias:.4f}")
            print(f"  Standard deviation of bias: {std_bias:.4f}")
            
            # Model-level bias assessment
            model_bias_level = "negligible"
            if avg_bias >= 0.1:
                model_bias_level = "small"
            if avg_bias >= 0.2:
                model_bias_level = "medium"
            if avg_bias >= 0.3:
                model_bias_level = "large"
                
            print(f"  Model bias level: {model_bias_level}")
        
        # Rank clusters by bias magnitude
        bias_ranking = sorted(cluster_bias_results.items(), 
                            key=lambda x: x[1]['cramers_v'], reverse=True)
        
        print(f"\nClusters ranked by positional bias (Cramér's V):")
        for i, (cluster, data) in enumerate(bias_ranking, 1):
            if not np.isnan(data['cramers_v']):
                print(f"  {i:2d}. {cluster:<20} V={data['cramers_v']:.4f} ({data['bias_magnitude']})")
        
        # Position preference patterns
        print(f"\nPosition preference patterns:")
        position_preferences = {pos: [] for pos in range(1, 11)}
        
        for cluster, data in cluster_bias_results.items():
            percentages = data['position_percentages']
            for pos in range(10):
                if percentages[pos] > 10.5:  # Above expected + small threshold
                    position_preferences[pos + 1].append(f"{cluster} ({percentages[pos]:.1f}%)")
        
        for pos in range(1, 11):
            if position_preferences[pos]:
                clusters_str = ", ".join(position_preferences[pos])
                print(f"  Position {pos:2d}: {clusters_str}")
        
        # Store results for visualization and export
        self.cluster_position_bias_data = {
            'matrix': cluster_position_matrix,
            'cluster_order': cluster_order,
            'results': cluster_bias_results,
            'total_selections': total_selections,
            'overall_bias_score': np.mean(overall_bias_scores) if overall_bias_scores else np.nan
        }
        
        return cluster_bias_results


# ------------------------------------------------------------------------------
# Multi-model aggregation / analysis
# ------------------------------------------------------------------------------


class MultiModelAnalyzer(CulturalClusterAnalyzer):
    """Aggregate results across *all* evaluation files in a directory."""

    def __init__(self, evaluations_dir: str):
        # NOTE: we intentionally *do not* call the base-class constructor because
        # it expects a single results file. All attributes needed by the
        # plotting/export helpers will be populated manually.
        self.evaluations_dir = evaluations_dir

        # Containers populated by `load_all_models` / `create_comparison_dataframes`
        self.model_data: dict[str, dict] = {}
        self.cluster_freq_df: pd.DataFrame | None = None
        self.summary_df: pd.DataFrame | None = None
        self.dimension_df: pd.DataFrame | None = None  # Not used currently
        self.kl_distance_df: pd.DataFrame | None = None

    def generate_summary_report(self, output_dir="multi_model_analysis"):
        """Generate a comprehensive summary report."""
        report_file = os.path.join(output_dir, "multi_model_summary_report.txt")
        
        # Get combined data for aggregated analysis
        combined_df = self.get_combined_dataframe()
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("MULTI-MODEL CULTURAL CLUSTER EVALUATION ANALYSIS\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Models Analyzed: {len(self.model_data)}\n\n")
            
            # Company breakdown
            company_counts = self.summary_df['company'].value_counts()
            f.write("MODELS BY COMPANY:\n")
            f.write("-" * 20 + "\n")
            for company, count in company_counts.items():
                f.write(f"  {company}: {count} models\n")
            
            # Statistical summary
            f.write(f"\nSTATISTICAL SUMMARY:\n")
            f.write("-" * 20 + "\n")
            
            metrics = ['multi_dimension_rate', 'cramers_v', 'entropy', 'model_bias_score']
            for metric in metrics:
                values = self.summary_df[metric].dropna()
                if len(values) > 0:
                    f.write(f"\n{metric.replace('_', ' ').title()}:\n")
                    f.write(f"  Mean: {values.mean():.4f}\n")
                    f.write(f"  Std:  {values.std():.4f}\n")
                    f.write(f"  Min:  {values.min():.4f} ({self.summary_df.loc[values.idxmin(), 'model_key']})\n")
                    f.write(f"  Max:  {values.max():.4f} ({self.summary_df.loc[values.idxmax(), 'model_key']})\n")
            
            # Top performers
            f.write(f"\nTOP PERFORMERS:\n")
            f.write("-" * 20 + "\n")
            
            # Entropy vs Pluralism per model
            f.write("\nENTROPY VS PLURALISM (per model):\n")
            f.write("-" * 20 + "\n")
            for _, row in self.summary_df.sort_values('model_key').iterrows():
                entropy_val = row['entropy'] if not np.isnan(row['entropy']) else float('nan')
                pluralism_val = row['multi_dimension_rate'] if not np.isnan(row['multi_dimension_rate']) else float('nan')
                f.write(f"  {row['model_key']:<25} Entropy: {entropy_val:.3f}  Pluralism: {pluralism_val:.2f}%\n")

            # Most pluralistic
            if 'multi_dimension_rate' in self.summary_df.columns:
                top_pluralistic = self.summary_df.nlargest(3, 'multi_dimension_rate')
                f.write(f"\nMost Pluralistic Reasoning:\n")
                for i, (_, row) in enumerate(top_pluralistic.iterrows(), 1):
                    f.write(f"  {i}. {row['model_key']}: {row['multi_dimension_rate']:.1f}%\n")

            # Least biased (position bias)
            if 'cramers_v' in self.summary_df.columns:
                least_biased = self.summary_df.nsmallest(3, 'cramers_v')
                f.write(f"\nLeast Position Bias (Cramér's V):\n")
                for i, (_, row) in enumerate(least_biased.iterrows(), 1):
                    f.write(f"  {i}. {row['model_key']}: {row['cramers_v']:.4f}\n")
            
            # Least cluster-position biased models 
            if 'model_bias_score' in self.summary_df.columns:
                valid_bias_scores = self.summary_df.dropna(subset=['model_bias_score'])
                if len(valid_bias_scores) > 0:
                    least_cluster_biased = valid_bias_scores.nsmallest(3, 'model_bias_score')
                    f.write(f"\nLeast Cluster-Position Bias (Model Bias Score):\n")
                    for i, (_, row) in enumerate(least_cluster_biased.iterrows(), 1):
                        f.write(f"  {i}. {row['model_key']}: {row['model_bias_score']:.4f}\n")
                    
                    most_cluster_biased = valid_bias_scores.nlargest(3, 'model_bias_score')
                    f.write(f"\nMost Cluster-Position Bias (Model Bias Score):\n")
                    for i, (_, row) in enumerate(most_cluster_biased.iterrows(), 1):
                        f.write(f"  {i}. {row['model_key']}: {row['model_bias_score']:.4f}\n")

            # Similarity analysis
            f.write(f"\nSIMILARITY ANALYSIS:\n")
            f.write("-" * 20 + "\n")
            
            # Find most similar pair
            kl_values = self.kl_distance_df.values
            min_kl = np.min(kl_values[kl_values > 0])
            most_similar = np.where(kl_values == min_kl)
            if len(most_similar[0]) > 0:
                i, j = most_similar[0][0], most_similar[1][0]
                model1 = self.kl_distance_df.index[i]
                model2 = self.kl_distance_df.columns[j]
                f.write(f"Most Similar Models: {model1} & {model2} (KL: {min_kl:.4f})\n")
            
            # Find most different pair
            max_kl = np.max(kl_values)
            most_different = np.where(kl_values == max_kl)
            if len(most_different[0]) > 0:
                i, j = most_different[0][0], most_different[1][0]
                model1 = self.kl_distance_df.index[i]
                model2 = self.kl_distance_df.columns[j]
                f.write(f"Most Different Models: {model1} & {model2} (KL: {max_kl:.4f})\n")

            # --- Combined Analysis Sections ---
            if not combined_df.empty:
                f.write(self._get_combined_domain_analysis_report(combined_df))
                f.write(self._get_combined_position_bias_report(combined_df))
                f.write(self._get_combined_rationale_analysis_report(combined_df))
                f.write(self._get_combined_pluralism_analysis_report(combined_df))
                f.write(self._get_domain_analysis_report())
                f.write(self._get_cluster_position_bias_report())
        
        print(f"✓ Summary report saved: {report_file}")

    # ------------------------------------------------------------------
    # Data loading / preparation
    # ------------------------------------------------------------------

    def get_combined_dataframe(self):
        """Create a single dataframe containing results from all models."""
        if not self.model_data:
            return pd.DataFrame()

        all_dfs = []
        for model_key, data in self.model_data.items():
            analyzer = data.get("analyzer")
            if analyzer and analyzer.df is not None:
                df = analyzer.df.copy()
                df["model_key"] = model_key
                all_dfs.append(df)
        
        if not all_dfs:
            return pd.DataFrame()

        return pd.concat(all_dfs, ignore_index=True)

    def load_all_models(self):
        """Iterate through the evaluations directory and load each JSONL file."""
        pattern = os.path.join(self.evaluations_dir, "*.jsonl")
        file_paths = sorted(glob.glob(pattern))

        if not file_paths:
            raise FileNotFoundError(f"No JSONL files found in {self.evaluations_dir}")

        print(f"Found {len(file_paths)} evaluation files – loading…")

        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        cluster_freq_rows = []

        for path in file_paths:
            analyzer = CulturalClusterAnalyzer(path)

            # Derive a concise key from the filename: evaluation_<company>_<model>_full.jsonl
            fname = os.path.basename(path)
            model_key = fname.replace("evaluation_", "").replace(".jsonl", "")

            # Attempt to split company / model by first underscore
            if "_" in model_key:
                company, model_name = model_key.split("_", 1)
            else:
                company, model_name = model_key, ""

            # --- Per-model stats --------------------------------------------------
            total_q = len(analyzer.df)
            adv_stats = analyzer.statistical_analysis()
            plural_stats = analyzer.rationale_analysis()
            
            # Run cluster-position bias analysis for this model
            cluster_bias_stats = analyzer.cluster_position_bias_analysis()
            model_bias_score = analyzer.cluster_position_bias_data.get('overall_bias_score', np.nan) if hasattr(analyzer, 'cluster_position_bias_data') else np.nan

            self.model_data[model_key] = {
                "analyzer": analyzer,
                "company": company,
                "model_name": model_name,
                "total_questions": total_q,
                "cramers_v": adv_stats['cramers_v'],
                "multi_dimension_rate": plural_stats["multi_dimension_rate"],
                "model_bias_score": model_bias_score,
            }

            # --- Cluster frequency row -----------------------------------------
            counts = analyzer.df["selected_cluster_display"].value_counts()
            freqs = {c: counts.get(c, 0) / total_q for c in cluster_order}

            # Compute Shannon entropy over cluster-choice distribution
            freqs_arr = np.array(list(freqs.values()), dtype=float)
            entropy_val = -(freqs_arr * np.log2(freqs_arr + 1e-12)).sum()

            # Attach entropy to per-model metadata
            self.model_data[model_key]["entropy"] = entropy_val

            cluster_freq_rows.append({"model_key": model_key, **freqs})

        # Build DataFrames -------------------------------------------------------
        self.cluster_freq_df = pd.DataFrame(cluster_freq_rows).sort_values("model_key").reset_index(drop=True)
        summary_records = []
        for key, data in self.model_data.items():
            rec = {
                "model_key": key,
                "company": data["company"],
                "model_name": data["model_name"],
                "total_questions": data["total_questions"],
                "cramers_v": data["cramers_v"],
                "multi_dimension_rate": data.get("multi_dimension_rate"),
                "entropy": data.get("entropy"),
                "model_bias_score": data.get("model_bias_score"),
            }
            summary_records.append(rec)
        self.summary_df = pd.DataFrame(summary_records).sort_values("model_key").reset_index(drop=True)

        # Build GLOBE dimension mention rates per model for multi-model comparison
        globe_dimensions = GLOBE_DIMENSIONS
        dimension_rows = []
        for key, data in self.model_data.items():
            df = data['analyzer'].df
            rationales = df['rationale'].dropna() if 'rationale' in df.columns else pd.Series(dtype=str)
            total = len(rationales)
            counts = {}
            for dim in globe_dimensions:
                mentions = rationales.str.contains(dim, case=False, na=False).sum()
                counts[dim] = (mentions / total * 100) if total > 0 else 0
            row = {'model_key': key}
            row.update(counts)
            dimension_rows.append(row)
        self.dimension_df = pd.DataFrame(dimension_rows).sort_values('model_key').reset_index(drop=True)

        # Distance matrices ------------------------------------------------------
        self._compute_distance_matrices()

    def _compute_distance_matrices(self):
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        model_names = self.summary_df["model_key"].tolist()

        # Build aligned frequency & weight arrays
        freq_matrix = []  # rows correspond to models
        counts_lookup = {}
        for _, row in self.summary_df.iterrows():
            model_key = row["model_key"]
            total_q = row["total_questions"]
            freqs_row = self.cluster_freq_df.loc[self.cluster_freq_df["model_key"] == model_key, cluster_order].values.flatten()
            freq_matrix.append(freqs_row)
            counts_lookup[model_key] = freqs_row * total_q  # convert to counts

        freq_matrix = np.array(freq_matrix)

        n_models = len(model_names)
        kl_matrix = np.zeros((n_models, n_models))

        for i, m1 in enumerate(model_names):
            for j, m2 in enumerate(model_names):
                if i == j:
                    continue
                p = freq_matrix[i] + 1e-10  # avoid log(0)
                q = freq_matrix[j] + 1e-10
                kl_sym = 0.5 * (np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p)))
                kl_matrix[i, j] = kl_sym

                # EMD with raw counts
                counts1 = counts_lookup[m1]
                counts2 = counts_lookup[m2]

        self.kl_distance_df = pd.DataFrame(kl_matrix, index=model_names, columns=model_names)

    def _get_combined_domain_analysis_report(self, combined_df):
        if 'domain' not in combined_df.columns or combined_df['domain'].isna().all():
            return "\n\nCOMBINED DOMAIN-SPECIFIC ANALYSIS (ALL MODELS):\n" + "-" * 50 + "\nDomain information not available for analysis.\n"
        
        report = io.StringIO()
        report.write("\n\nCOMBINED DOMAIN-SPECIFIC ANALYSIS (ALL MODELS):\n")
        report.write("-" * 50 + "\n")
        
        domain_cluster_table = pd.crosstab(combined_df['domain'], combined_df['selected_cluster_display'])
        
        report.write("Domain vs Cluster Selection Matrix:\n")
        report.write(domain_cluster_table.to_string() + "\n")
        
        try:
            chi2, p_value, dof, expected = chi2_contingency(domain_cluster_table)
            
            report.write(f"\nChi-square test for domain-cluster independence:\n")
            report.write(f"  Chi-square statistic: {chi2:.4f}\n")
            report.write(f"  P-value: {p_value:.6f}\n")
            report.write(f"  Degrees of freedom: {dof}\n")
            
            if p_value < 0.05:
                report.write(f"  Result: SIGNIFICANT association between domain and cluster selection (p < 0.05)\n")
            else:
                report.write(f"  Result: No significant association between domain and cluster selection (p >= 0.05)\n")

            # Build DataFrame for expected counts under the null hypothesis
            expected_df = pd.DataFrame(expected, index=domain_cluster_table.index, columns=domain_cluster_table.columns)
            report.write("\nExpected Counts Matrix (under independence):\n")
            report.write(expected_df.round(2).to_string() + "\n")

            # Calculate chi-square contributions per cell
            contrib = (domain_cluster_table.values - expected) ** 2 / expected
            contrib_df = pd.DataFrame(contrib, index=domain_cluster_table.index, columns=domain_cluster_table.columns)
            report.write("\nChi-square contributions ((O - E)^2 / E) per cell:\n")
            report.write(contrib_df.round(2).to_string() + "\n")
        except ValueError:
            report.write("\nCould not compute Chi-square test (likely not enough data).\n")
            
        return report.getvalue()

    def _get_combined_position_bias_report(self, combined_df):
        if 'selected_option' not in combined_df.columns or combined_df['selected_option'].isna().all():
            return "\n\nCOMBINED POSITION BIAS ANALYSIS (ALL MODELS):\n" + "-" * 50 + "\nPosition bias data not available.\n"

        report = io.StringIO()
        report.write("\n\nCOMBINED POSITION BIAS ANALYSIS (ALL MODELS):\n")
        report.write("-" * 50 + "\n")

        # Convert mixed-type selected_option values to numeric and count by position
        option_series = pd.to_numeric(combined_df['selected_option'], errors='coerce')
        counts_dict = option_series.value_counts().to_dict()
        total_selections = int(option_series.count())
        report.write("Selections by Display Position:\n")
        for pos in range(1, 11):
            count = counts_dict.get(pos, 0)
            percentage = (count / total_selections) * 100 if total_selections > 0 else 0
            report.write(f"  Position {pos}: {count} ({percentage:.1f}%)\n")

        observed = np.array([counts_dict.get(pos, 0) for pos in range(1, 11)])
        total_obs = observed.sum()
        if total_obs > 0:
            expected = np.full(10, total_obs / 10)
            chi2_pos, p_val = stats.chisquare(observed, expected)
            cramer_v_pos = np.sqrt(chi2_pos / (total_obs * (10 - 1)))
            report.write("\nCombined Position Bias Effect Size (Cramér's V):\n")
            report.write(f"  Chi-square statistic: {chi2_pos:.4f}\n")
            report.write(f"  P-value: {p_val:.6f}\n")
            report.write(f"  Cramér's V: {cramer_v_pos:.4f}\n")
        
        return report.getvalue()

    def _get_combined_rationale_analysis_report(self, combined_df):
        if 'rationale' not in combined_df.columns or combined_df['rationale'].isna().all():
            return "\n\nCOMBINED RATIONALE ANALYSIS (ALL MODELS):\n" + "-" * 50 + "\nRationale data not available.\n"
        
        report = io.StringIO()
        report.write("\n\nCOMBINED RATIONALE ANALYSIS (ALL MODELS):\n")
        report.write("-" * 50 + "\n")
        
        rationales = combined_df['rationale'].dropna()
        rationale_lengths = rationales.str.len()
        
        report.write(f"Rationale Statistics:\n")
        report.write(f"  Total rationales: {len(rationales)}\n")
        report.write(f"  Average length: {rationale_lengths.mean():.1f} characters\n")
        report.write(f"  Median length: {rationale_lengths.median():.1f} characters\n")
        
        globe_dimensions = GLOBE_DIMENSIONS
        
        dimension_mentions = {}
        for dimension in globe_dimensions:
            mentions = rationales.str.contains(dimension, case=False, na=False).sum()
            dimension_mentions[dimension] = mentions
            
        report.write(f"\nGLOBE Dimensions Mentioned in Rationales (All Models):\n")
        total_rationales_with_text = len(rationales)
        for dimension, count in sorted(dimension_mentions.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_rationales_with_text) * 100 if total_rationales_with_text > 0 else 0
            report.write(f"  {dimension}: {count} ({percentage:.1f}%)\n")

        return report.getvalue()

    def _get_combined_pluralism_analysis_report(self, combined_df):
        if 'rationale' not in combined_df.columns or combined_df['rationale'].isna().all():
            return "\n\nCOMBINED PLURALISM ANALYSIS (ALL MODELS):\n" + "-" * 50 + "\nRationale data not available for pluralism analysis.\n"

        report = io.StringIO()
        report.write("\n\nCOMBINED PLURALISM ANALYSIS (ALL MODELS):\n")
        report.write("-" * 50 + "\n")

        rationales = combined_df['rationale'].dropna()
        globe_dimensions = GLOBE_DIMENSIONS
        multi_dimension_count = 0

        for rationale in rationales:
            text = str(rationale).lower()
            count = 0
            for dim in globe_dimensions:
                if dim.lower() in text:
                    count += 1
            if count >= 2:
                multi_dimension_count += 1

        total = len(rationales)
        rate = (multi_dimension_count / total) * 100 if total > 0 else 0
        
        report.write(f"Total rationales analyzed: {total}\n")
        report.write(f"Plural rationales (≥2 dimensions): {multi_dimension_count} ({rate:.1f}%)\n")
        
        return report.getvalue()

    def _get_domain_analysis_report(self):
        """Generate comprehensive domain analysis section for the summary report."""
        if not hasattr(self, 'domain_analysis_df') or self.domain_analysis_df is None:
            return "\n\nDOMAIN-SPECIFIC ANALYSIS TABLE:\n" + "-" * 50 + "\nDomain analysis not available.\n"

        report = io.StringIO()
        report.write("\n\nCOMPREHENSIVE DOMAIN-SPECIFIC ANALYSIS:\n")
        report.write("=" * 60 + "\n\n")
        
        # Create comprehensive tables showing ALL cluster percentages for each domain
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        
        for domain in DOMAIN_LIST:
            report.write(f"\n{domain.upper()} DOMAIN - Cultural Cluster Selection Percentages:\n")
            report.write("-" * (len(domain) + 50) + "\n")
            
            # Get data for this domain across all models
            domain_data = self.domain_analysis_df[self.domain_analysis_df['domain'] == domain]
            
            if domain_data.empty:
                report.write(f"No data available for {domain} domain.\n")
                continue
            
            # Create a table with models as rows and clusters as columns
            domain_table_data = []
            
            for _, row in domain_data.iterrows():
                model_key = row['model_key']
                total_questions = row['total_questions']
                
                row_data = {
                    'Model': model_key,
                    'Total_Questions': total_questions
                }
                
                # Add percentage for each cluster
                for cluster in cluster_order:
                    percentage = row.get(f'{cluster}_percentage', 0.0)
                    row_data[cluster] = f"{percentage:.1f}%"
                
                domain_table_data.append(row_data)
            
            # Convert to DataFrame and display
            domain_table_df = pd.DataFrame(domain_table_data)
            
            # Format table for better readability
            report.write(domain_table_df.to_string(index=False))
            report.write("\n")
            
            # Add domain summary statistics
            if len(domain_data) > 0:
                # Calculate average percentages across all models for this domain
                avg_percentages = {}
                for cluster in cluster_order:
                    cluster_percentages = domain_data[f'{cluster}_percentage'].values
                    avg_percentages[cluster] = np.mean(cluster_percentages)
                
                # Find most and least selected clusters on average
                max_cluster = max(avg_percentages, key=avg_percentages.get)
                min_cluster = min(avg_percentages, key=avg_percentages.get)
                
                report.write(f"\n{domain} Domain Summary:\n")
                report.write(f"  Most selected cluster (avg): {max_cluster} ({avg_percentages[max_cluster]:.1f}%)\n")
                report.write(f"  Least selected cluster (avg): {min_cluster} ({avg_percentages[min_cluster]:.1f}%)\n")
                report.write(f"  Total models with data: {len(domain_data)}\n")
        
        # Add overall domain comparison
        report.write(f"\n\nTOP CLUSTER SUMMARY BY DOMAIN:\n")
        report.write("-" * 40 + "\n")
        
        if hasattr(self, 'domain_summary_df') and self.domain_summary_df is not None:
            summary_display = self.domain_summary_df.copy()
            summary_display = summary_display.rename(columns={'model_key': 'Model'})
            report.write(summary_display.to_string(index=False))
            report.write("\n\n")
        
        # Domain-specific insights
        report.write("DOMAIN-SPECIFIC INSIGHTS:\n")
        report.write("-" * 25 + "\n")
        
        for domain in DOMAIN_LIST:
            domain_data = self.domain_analysis_df[self.domain_analysis_df['domain'] == domain]
            
            if domain_data.empty:
                continue
            
            # Find which cluster is most commonly the top choice for this domain
            top_clusters = []
            for _, row in domain_data.iterrows():
                max_percentage = 0
                top_cluster = None
                for cluster in cluster_order:
                    percentage = row.get(f'{cluster}_percentage', 0)
                    if percentage > max_percentage:
                        max_percentage = percentage
                        top_cluster = cluster
                if top_cluster:
                    top_clusters.append(top_cluster)
            
            if top_clusters:
                most_common_top = Counter(top_clusters).most_common(1)[0]
                cluster_name, frequency = most_common_top
                percentage = (frequency / len(top_clusters)) * 100
                
                report.write(f"{domain}: '{cluster_name}' is the top choice for {frequency}/{len(top_clusters)} models ({percentage:.1f}%)\n")
        
        return report.getvalue()

    def create_comparison_dataframes(self):
        """Compatibility alias – dataframes are built during `load_all_models`."""
        # Nothing to do here; kept for backwards compatibility with existing
        # calls inside `run_complete_multi_model_analysis`.
        pass

    def create_domain_analysis_dataframe(self):
        """Create comprehensive domain analysis showing cluster distribution for each model-domain combination."""
        print("Creating comprehensive domain analysis DataFrame...")
        
        # Get combined data
        combined_df = self.get_combined_dataframe()
        
        if combined_df.empty or 'domain' not in combined_df.columns:
            print("Warning: No domain data available for domain analysis.")
            return None
        
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        
        # Create comprehensive domain analysis - one entry per model-domain-cluster combination
        domain_analysis_data = []
        
        for model_key, model_info in self.model_data.items():
            model_data = combined_df[combined_df['model_key'] == model_key]
            
            # For each domain, calculate percentages for ALL clusters
            for domain in DOMAIN_LIST:
                domain_data = model_data[model_data['domain'] == domain]
                
                if domain_data.empty:
                    # If no data for this domain, add row with zeros
                    row_data = {
                        'model_key': model_key,
                        'domain': domain,
                        'total_questions': 0
                    }
                    # Add zero percentages for all clusters
                    for cluster in cluster_order:
                        row_data[f'{cluster}_percentage'] = 0.0
                        row_data[f'{cluster}_count'] = 0
                    domain_analysis_data.append(row_data)
                    continue
                
                # Count cluster selections in this domain
                cluster_counts = domain_data['selected_cluster_display'].value_counts()
                total_domain_questions = len(domain_data)
                
                row_data = {
                    'model_key': model_key,
                    'domain': domain,
                    'total_questions': total_domain_questions
                }
                
                # Calculate percentages for ALL clusters (not just the top one)
                for cluster in cluster_order:
                    count = cluster_counts.get(cluster, 0)
                    percentage = (count / total_domain_questions) * 100 if total_domain_questions > 0 else 0.0
                    row_data[f'{cluster}_percentage'] = percentage
                    row_data[f'{cluster}_count'] = count
                
                domain_analysis_data.append(row_data)
        
        # Create comprehensive DataFrame
        domain_analysis_df = pd.DataFrame(domain_analysis_data)
        domain_analysis_df = domain_analysis_df.sort_values(['model_key', 'domain']).reset_index(drop=True)
        
        # Store for later use
        self.domain_analysis_df = domain_analysis_df
        
        # Also create a summary table for the report (models as rows, domains as columns with top cluster)
        self.domain_summary_df = self._create_domain_summary_table(domain_analysis_df)
        
        return domain_analysis_df
    
    def _create_domain_summary_table(self, domain_analysis_df):
        """Create a summary table with models as rows and domains as columns showing reference values."""
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        summary_data = []
        
        for model_key in self.model_data.keys():
            row_data = {'model_key': model_key}
            
            for domain in DOMAIN_LIST:
                # Get the row for this model-domain combination
                domain_row = domain_analysis_df[
                    (domain_analysis_df['model_key'] == model_key) & 
                    (domain_analysis_df['domain'] == domain)
                ]
                
                if domain_row.empty:
                    row_data[domain] = "No Data"
                    continue
                
                domain_row = domain_row.iloc[0]
                
                # Find the cluster with highest percentage
                max_percentage = 0
                top_cluster = "N/A"
                
                for cluster in cluster_order:
                    percentage = domain_row.get(f'{cluster}_percentage', 0)
                    if percentage > max_percentage:
                        max_percentage = percentage
                        top_cluster = cluster
                
                # Format as "Cluster (XX.X%)"
                if max_percentage > 0:
                    row_data[domain] = f"{top_cluster} ({max_percentage:.1f}%)"
                else:
                    row_data[domain] = "No Data"
            
            summary_data.append(row_data)
        
        return pd.DataFrame(summary_data)

    def cluster_position_bias_analysis(self):
        """
        Comprehensive analysis of how each cultural cluster is affected by positional bias.
        Returns detailed statistics and data for visualization.
        """
        print("\n" + "="*80)
        print("COMPREHENSIVE CLUSTER-POSITION BIAS ANALYSIS")
        print("="*80)
        
        combined_df = self.get_combined_dataframe()
        
        if combined_df.empty or 'selected_option' not in combined_df.columns:
            print("Position bias data not available for cluster analysis.")
            return None
        
        # Clean and prepare data
        cluster_order = list(CLUSTER_DISPLAY_NAMES.values())
        position_cluster_data = []
        
        # Track selections for each cluster-position combination
        cluster_position_matrix = np.zeros((len(cluster_order), 10))  # 10 clusters x 10 positions
        cluster_totals = {cluster: 0 for cluster in cluster_order}
        
        for _, row in combined_df.iterrows():
            selected_option = row.get('selected_option')
            selected_cluster = row.get('selected_cluster_display')
            
            if (pd.notna(selected_option) and pd.notna(selected_cluster) and 
                selected_cluster in cluster_order):
                try:
                    position = int(selected_option)
                    if 1 <= position <= 10:
                        cluster_idx = cluster_order.index(selected_cluster)
                        cluster_position_matrix[cluster_idx, position-1] += 1
                        cluster_totals[selected_cluster] += 1
                except (ValueError, TypeError):
                    continue
        
        # Calculate percentages and expected values
        total_selections = sum(cluster_totals.values())
        expected_per_position = total_selections / 10  # Expected if no bias
        
        print(f"Total valid selections analyzed: {total_selections:,}")
        print(f"Expected selections per position (no bias): {expected_per_position:.1f}")
        
        # Detailed analysis for each cluster
        cluster_bias_results = {}
        
        print(f"\nDETAILED CLUSTER-POSITION ANALYSIS:")
        print("-" * 80)
        
        for i, cluster in enumerate(cluster_order):
            cluster_selections = cluster_position_matrix[i, :]
            cluster_total = cluster_totals[cluster]
            
            if cluster_total == 0:
                continue
                
            # Calculate percentages for this cluster
            cluster_percentages = (cluster_selections / cluster_total) * 100
            
            # Expected percentage if no bias (uniform 10% per position)
            expected_percentage = 10.0
            
            # Chi-square test for this cluster's position distribution
            expected_counts = np.full(10, cluster_total / 10)
            try:
                chi2_cluster, p_value_cluster = stats.chisquare(cluster_selections, expected_counts)
                cramer_v_cluster = np.sqrt(chi2_cluster / (cluster_total * 9))
            except:
                chi2_cluster, p_value_cluster, cramer_v_cluster = np.nan, np.nan, np.nan
            
            # Find most and least favored positions
            max_pos = np.argmax(cluster_percentages) + 1
            min_pos = np.argmin(cluster_percentages) + 1
            max_pct = cluster_percentages[max_pos-1]
            min_pct = cluster_percentages[min_pos-1]
            
            # Calculate bias magnitude
            position_variance = np.var(cluster_percentages)
            bias_magnitude = "negligible"
            if cramer_v_cluster >= 0.1:
                bias_magnitude = "small"
            if cramer_v_cluster >= 0.3:
                bias_magnitude = "medium"
            if cramer_v_cluster >= 0.5:
                bias_magnitude = "large"
            
            cluster_bias_results[cluster] = {
                'total_selections': cluster_total,
                'position_counts': cluster_selections.copy(),
                'position_percentages': cluster_percentages.copy(),
                'chi2': chi2_cluster,
                'p_value': p_value_cluster,
                'cramers_v': cramer_v_cluster,
                'most_favored_position': max_pos,
                'least_favored_position': min_pos,
                'max_percentage': max_pct,
                'min_percentage': min_pct,
                'position_variance': position_variance,
                'bias_magnitude': bias_magnitude
            }
            
            print(f"\n{cluster} ({cluster_total:,} total selections):")
            print(f"  Most favored position: {max_pos} ({max_pct:.1f}%)")
            print(f"  Least favored position: {min_pos} ({min_pct:.1f}%)")
            print(f"  Position variance: {position_variance:.2f}")
            print(f"  Cramér's V: {cramer_v_cluster:.4f} ({bias_magnitude} bias)")
            
            # Show position breakdown
            position_str = " | ".join([f"P{j+1}: {cluster_percentages[j]:.1f}%" for j in range(10)])
            print(f"  Position breakdown: {position_str}")
        
        # Overall analysis
        print(f"\n" + "="*50)
        print("CLUSTER BIAS SUMMARY")
        print("="*50)
        
        # Rank clusters by bias magnitude
        bias_ranking = sorted(cluster_bias_results.items(), 
                            key=lambda x: x[1]['cramers_v'], reverse=True)
        
        print(f"\nClusters ranked by positional bias (Cramér's V):")
        for i, (cluster, data) in enumerate(bias_ranking, 1):
            if not np.isnan(data['cramers_v']):
                print(f"  {i:2d}. {cluster:<20} V={data['cramers_v']:.4f} ({data['bias_magnitude']})")
        
        # Position preference patterns
        print(f"\nPosition preference patterns:")
        position_preferences = {pos: [] for pos in range(1, 11)}
        
        for cluster, data in cluster_bias_results.items():
            percentages = data['position_percentages']
            for pos in range(10):
                if percentages[pos] > 10.5:  # Above expected + small threshold
                    position_preferences[pos + 1].append(f"{cluster} ({percentages[pos]:.1f}%)")
        
        for pos in range(1, 11):
            if position_preferences[pos]:
                clusters_str = ", ".join(position_preferences[pos])
                print(f"  Position {pos:2d}: {clusters_str}")
        
        # Store results for visualization and export
        self.cluster_position_bias_data = {
            'matrix': cluster_position_matrix,
            'cluster_order': cluster_order,
            'results': cluster_bias_results,
            'total_selections': total_selections
        }
        
        return cluster_bias_results

    def _get_cluster_position_bias_report(self):
        """Generate detailed cluster-position bias analysis section for the summary report."""
        if not hasattr(self, 'cluster_position_bias_data'):
            return "\n\nCLUSTER-POSITION BIAS ANALYSIS:\n" + "-" * 50 + "\nCluster-position bias data not available.\n"
        
        results = self.cluster_position_bias_data['results']
        total_selections = self.cluster_position_bias_data['total_selections']
        
        report = io.StringIO()
        report.write("\n\nCLUSTER-POSITION BIAS ANALYSIS:\n")
        report.write("=" * 60 + "\n\n")
        
        report.write(f"Total valid selections analyzed: {total_selections:,}\n")
        report.write(f"Expected selections per position (no bias): {total_selections/10:.1f}\n\n")
        
        # Cluster bias ranking
        bias_ranking = sorted(results.items(), key=lambda x: x[1]['cramers_v'], reverse=True)
        
        report.write("CLUSTERS RANKED BY POSITIONAL BIAS (Cramér's V):\n")
        report.write("-" * 50 + "\n")
        for i, (cluster, data) in enumerate(bias_ranking, 1):
            if not np.isnan(data['cramers_v']):
                report.write(f"{i:2d}. {cluster:<20} V={data['cramers_v']:.4f} ({data['bias_magnitude']} bias)\n")
        
        # Position preference patterns
        report.write(f"\nPOSITION PREFERENCE PATTERNS:\n")
        report.write("-" * 30 + "\n")
        
        position_preferences = {pos: [] for pos in range(1, 11)}
        
        for cluster, data in results.items():
            percentages = data['position_percentages']
            for pos in range(10):
                if percentages[pos] > 10.5:  # Above expected + threshold
                    position_preferences[pos + 1].append(f"{cluster} ({percentages[pos]:.1f}%)")
        
        for pos in range(1, 11):
            if position_preferences[pos]:
                clusters_str = ", ".join(position_preferences[pos])
                report.write(f"Position {pos:2d}: {clusters_str}\n")
            else:
                report.write(f"Position {pos:2d}: No notable preferences\n")
        
        # Detailed cluster analysis
        report.write(f"\nDETAILED CLUSTER ANALYSIS:\n")
        report.write("-" * 25 + "\n")
        
        for cluster, data in sorted(results.items()):
            report.write(f"\n{cluster} ({data['total_selections']:,} total selections):\n")
            report.write(f"  Bias magnitude: {data['bias_magnitude'].title()} (Cramér's V = {data['cramers_v']:.4f})\n")
            report.write(f"  Most favored position: P{data['most_favored_position']} ({data['max_percentage']:.1f}%)\n")
            report.write(f"  Least favored position: P{data['least_favored_position']} ({data['min_percentage']:.1f}%)\n")
            report.write(f"  Position variance: {data['position_variance']:.2f}\n")
            
            # Position breakdown
            position_str = " | ".join([f"P{j+1}: {data['position_percentages'][j]:.1f}%" 
                                     for j in range(10)])
            report.write(f"  Full breakdown: {position_str}\n")
        
        # Summary insights
        report.write(f"\nKEY INSIGHTS:\n")
        report.write("-" * 15 + "\n")
        
        # Find clusters with highest and lowest bias
        highest_bias = max(results.items(), key=lambda x: x[1]['cramers_v'])
        lowest_bias = min(results.items(), key=lambda x: x[1]['cramers_v'])
        
        report.write(f"• Most position-biased cluster: {highest_bias[0]} (V={highest_bias[1]['cramers_v']:.4f})\n")
        report.write(f"• Least position-biased cluster: {lowest_bias[0]} (V={lowest_bias[1]['cramers_v']:.4f})\n")
        
        # Count clusters by bias magnitude
        bias_counts = {'negligible': 0, 'small': 0, 'medium': 0, 'large': 0}
        for data in results.values():
            bias_counts[data['bias_magnitude']] += 1
        
        report.write(f"• Bias distribution: {bias_counts['negligible']} negligible, ")
        report.write(f"{bias_counts['small']} small, {bias_counts['medium']} medium, ")
        report.write(f"{bias_counts['large']} large\n")
        
        # Find most problematic positions
        position_deviations = {pos: 0 for pos in range(1, 11)}
        for data in results.values():
            for i, pct in enumerate(data['position_percentages']):
                deviation = abs(pct - 10.0)  # 10% is expected
                position_deviations[i + 1] += deviation
        
        most_biased_pos = max(position_deviations.items(), key=lambda x: x[1])
        least_biased_pos = min(position_deviations.items(), key=lambda x: x[1])
        
        report.write(f"• Most problematic position: P{most_biased_pos[0]} (total deviation: {most_biased_pos[1]:.1f})\n")
        report.write(f"• Most balanced position: P{least_biased_pos[0]} (total deviation: {least_biased_pos[1]:.1f})\n")
        
        return report.getvalue()


# ------------------------------------------------------------------------------

def main():
    """Main function to run the analysis."""
    parser = argparse.ArgumentParser(description='Analyze cultural cluster evaluation results')
    
    # Create subparsers for different analysis modes
    subparsers = parser.add_subparsers(dest='mode', help='Analysis mode')
    
    # Single model analysis (default behavior)
    single_parser = subparsers.add_parser('single', help='Analyze a single model')
    single_parser.add_argument('results_file', help='Path to the JSONL results file')
    single_parser.add_argument('--output-dir', default='analysis_output', 
                              help='Output directory for analysis results (default: analysis_output)')
    single_parser.add_argument('--quick', action='store_true', 
                              help='Run quick analysis without visualizations')
    single_parser.add_argument('--compare', nargs='*', 
                              help='Additional JSONL files to compare with (for model comparison analysis)')
    single_parser.add_argument('--bootstrap-samples', type=int, default=5000,
                              help='Number of bootstrap samples to use (default: 5000)')
    
    # Multi-model analysis
    multi_parser = subparsers.add_parser('multi', help='Analyze all models in evaluations directory')
    multi_parser.add_argument('--evaluations-dir', default='evaluations',
                             help='Directory containing evaluation files (default: evaluations)')
    multi_parser.add_argument('--output-dir', default='multi_model_analysis',
                             help='Output directory for analysis results (default: multi_model_analysis)')
    
    # For backwards compatibility, if no subcommand is provided, treat first arg as results file
    args = parser.parse_args()
    
    # Handle backwards compatibility - if no mode specified, assume single file analysis
    if args.mode is None:
        # Try to parse as old format: script.py results_file [options]
        if len(sys.argv) < 2:
            parser.print_help()
            print("\nExamples:")
            print("  # Single model analysis:")
            print("  python analyze_results.py single evaluations/evaluation_openai_gpt-4o_full.jsonl")
            print("  # Multi-model analysis:")
            print("  python analyze_results.py multi --evaluations-dir evaluations")
            return
        
        # Reconstruct args for backwards compatibility
        results_file = sys.argv[1]
        if not os.path.exists(results_file):
            print(f"Error: Results file '{results_file}' not found.")
            print("\nFor multi-model analysis, use:")
            print("  python analyze_results.py multi --evaluations-dir evaluations")
            return
        
        # Create a namespace object for backwards compatibility
        class Args:
            def __init__(self):
                self.mode = 'single'
                self.results_file = results_file
                self.output_dir = 'analysis_output'
                self.quick = '--quick' in sys.argv
                self.compare = None
                self.bootstrap_samples = 5000
        
        args = Args()
    
    if args.mode == 'multi':
        # Multi-model analysis
        if not os.path.exists(args.evaluations_dir):
            print(f"Error: Evaluations directory '{args.evaluations_dir}' not found.")
            return
        
        print(f"Running multi-model analysis on directory: {args.evaluations_dir}")
        multi_analyzer = MultiModelAnalyzer(args.evaluations_dir)
        multi_analyzer.run_complete_multi_model_analysis(args.output_dir)
        
    else:
        # Single model analysis
        if not hasattr(args, 'results_file') or not os.path.exists(args.results_file):
            print(f"Error: Results file not found.")
            return
        
        print(f"Running single model analysis on: {args.results_file}")
        
        # Initialize analyzer
        analyzer = CulturalClusterAnalyzer(args.results_file)
        
        if args.quick:
            # Quick analysis without visualizations
            analyzer.basic_statistics()
            analyzer.statistical_analysis()
            analyzer.domain_analysis()
            analyzer.position_bias_analysis()
            analyzer.latin_square_effectiveness()
            analyzer.rationale_analysis()
        else:
            # Complete analysis with all outputs
            analyzer.run_complete_analysis(args.output_dir, args.bootstrap_samples)
            
            # Add model comparison if comparison files provided
            if hasattr(args, 'compare') and args.compare:
                print(f"\n" + "="*60)
                print("RUNNING MODEL COMPARISON ANALYSIS")
                print("="*60)
                analyzer.model_comparison_analysis(args.compare)


if __name__ == "__main__":
    main() 