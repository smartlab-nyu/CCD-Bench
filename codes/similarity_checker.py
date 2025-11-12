import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
from tqdm import tqdm
import argparse
import os
import hashlib
import random

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    nltk.download('wordnet')

class MinHashSketch:
    """MinHash sketch implementation for efficient Jaccard similarity approximation."""
    
    def __init__(self, num_hashes=64):
        """Initialize MinHash with specified number of hash functions."""
        self.num_hashes = num_hashes
        # Generate random seeds for hash functions
        random.seed(42)  # For reproducibility
        self.seeds = [random.randint(0, 2**32 - 1) for _ in range(num_hashes)]
        
    def _hash_function(self, item, seed):
        """Hash function using SHA-256."""
        hasher = hashlib.sha256()
        hasher.update(f"{item}_{seed}".encode('utf-8'))
        return int(hasher.hexdigest(), 16)
    
    def create_sketch(self, token_set):
        """Create MinHash sketch from a set of tokens."""
        if not token_set:
            return [float('inf')] * self.num_hashes
            
        sketch = [float('inf')] * self.num_hashes
        
        for token in token_set:
            for i, seed in enumerate(self.seeds):
                hash_val = self._hash_function(token, seed)
                sketch[i] = min(sketch[i], hash_val)
        
        return sketch
    
    def jaccard_similarity(self, sketch1, sketch2):
        """Estimate Jaccard similarity from MinHash sketches."""
        if len(sketch1) != len(sketch2):
            raise ValueError("Sketches must have same length")
        
        matches = sum(1 for a, b in zip(sketch1, sketch2) if a == b)
        return matches / len(sketch1)
    
    def hamming_distance(self, sketch1, sketch2):
        """Calculate Hamming distance between sketches."""
        if len(sketch1) != len(sketch2):
            raise ValueError("Sketches must have same length")
        
        return sum(1 for a, b in zip(sketch1, sketch2) if a != b)

class SimilarityChecker:
    """Main class for performing similarity analysis on cultural survey options."""
    
    def __init__(self, num_hashes=64):
        """Initialize the similarity checker."""
        try:
            self.lemmatizer = WordNetLemmatizer()
        except LookupError:
            print("Warning: WordNet lemmatizer not available, using tokens as-is")
            self.lemmatizer = None
        
        try:
            self.base_stop_words = set(stopwords.words('english'))
        except LookupError:
            print("Warning: Stopwords not available, using basic English stopwords")
            self.base_stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should'}
        
        # Dynamic stop words will be updated per question
        self.stop_words = self.base_stop_words.copy()
        self.minhash = MinHashSketch(num_hashes)
        
        print("✓ Similarity checker initialized with MinHash analysis and dynamic stop words")
    
    def update_stop_words_for_question(self, question_text):
        """
        Update stop words to include words from the current question.
        
        Args:
            question_text (str): The question text to extract stop words from
        """
        # Reset to base stop words
        self.stop_words = self.base_stop_words.copy()
        
        if not question_text:
            return
            
        # Extract words from question
        question_lower = question_text.lower()
        # Remove special characters and numbers
        question_clean = re.sub(r'[^a-zA-Z\s]', '', question_lower)
        
        # Tokenize question
        try:
            question_tokens = word_tokenize(question_clean)
        except LookupError:
            question_tokens = re.findall(r'\b\w+\b', question_clean)
        
        # Add question words to stop words (lemmatized if available)
        question_words = set()
        for token in question_tokens:
            if len(token) > 2:  # Only add words longer than 2 characters
                if self.lemmatizer:
                    try:
                        lemmatized = self.lemmatizer.lemmatize(token)
                        question_words.add(lemmatized)
                    except LookupError:
                        question_words.add(token)
                else:
                    question_words.add(token)
        
        # Add question words to stop words
        self.stop_words.update(question_words)
        
        # Optional: log dynamically added stop words (commented out for cleaner output)
        # if len(question_words) > 0:
        #     print(f"Added {len(question_words)} question words to stop words")
    
    def preprocess_text(self, text):
        """
        Preprocess text for similarity analysis.
        
        Args:
            text (str): Input text to preprocess
            
        Returns:
            str: Preprocessed text
        """
        if not text:
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Tokenize - use robust tokenization with fallback
        try:
            tokens = word_tokenize(text)
        except LookupError:
            # Fallback to simple regex tokenization if NLTK resources unavailable
            tokens = re.findall(r'\b\w+\b', text)
        
        # Remove stopwords and lemmatize
        processed_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                if self.lemmatizer:
                    try:
                        processed_tokens.append(self.lemmatizer.lemmatize(token))
                    except LookupError:
                        # Fallback to original token if lemmatizer unavailable
                        processed_tokens.append(token)
                else:
                    processed_tokens.append(token)
        
        return ' '.join(processed_tokens)
    

    
    def calculate_minhash_similarity(self, texts):
        """
        Calculate Jaccard similarity using MinHash sketches.
        
        Args:
            texts (list): List of text strings
            
        Returns:
            np.ndarray: Similarity matrix
        """
        if len(texts) < 2:
            return np.array([[1.0]])
        
        # Preprocess texts and create token sets
        token_sets = []
        for text in texts:
            processed = self.preprocess_text(text)
            tokens = set(processed.split()) if processed else set()
            token_sets.append(tokens)
        
        # Create MinHash sketches
        sketches = [self.minhash.create_sketch(token_set) for token_set in token_sets]
        
        # Calculate similarity matrix
        n = len(sketches)
        similarity_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    similarity_matrix[i][j] = 1.0
                else:
                    similarity = self.minhash.jaccard_similarity(sketches[i], sketches[j])
                    similarity_matrix[i][j] = similarity
        
        return similarity_matrix
    

    
    def analyze_question_similarity(self, question_data):
        """
        Analyze similarity for a single question's options.
        
        Args:
            question_data (dict): Question data containing options
            
        Returns:
            dict: Similarity analysis results
        """
        # Cultural clusters mapping
        cultural_clusters = [
            "anglo", "eastern_europe", "latin-america", "latin_europe",
            "confucian_asia", "nordic_europe", "sub-saharan_africa",
            "southern-asia", "germanic_europe", "middle_east"
        ]
        
        # Extract option texts
        options = []
        cluster_names = []
        
        for cluster in cultural_clusters:
            if cluster in question_data:
                options.append(question_data[cluster])
                cluster_names.append(cluster)
        
        if len(options) < 2:
            return None
        
        # Update stop words based on the current question
        question_text = question_data.get('Question', '')
        self.update_stop_words_for_question(question_text)
        
        # Calculate different similarity metrics
        results = {
            'question': question_text,
            'domain': question_data.get('Domain', 'Unknown'),
            'cluster_names': cluster_names,
            'options': options,
            'similarities': {}
        }
        
        # MinHash Jaccard Similarity (efficient) - now with dynamic stop words
        results['similarities']['minhash_jaccard'] = self.calculate_minhash_similarity(options)
        
        # Calculate summary statistics
        metrics_to_process = list(results['similarities'].keys())
        for metric_name in metrics_to_process:
            similarity_matrix = results['similarities'][metric_name]
            # Get upper triangle (excluding diagonal) for pairwise similarities
            n = similarity_matrix.shape[0]
            upper_triangle = []
            
            for i in range(n):
                for j in range(i + 1, n):
                    upper_triangle.append(similarity_matrix[i][j])
            
            if upper_triangle:
                results['similarities'][f'{metric_name}_stats'] = {
                    'mean': np.mean(upper_triangle),
                    'std': np.std(upper_triangle),
                    'min': np.min(upper_triangle),
                    'max': np.max(upper_triangle),
                    'median': np.median(upper_triangle)
                }
        
        return results
    
    def find_most_similar_pairs(self, similarity_matrix, cluster_names, threshold=0.8):
        """
        Find the most similar pairs of options.
        
        Args:
            similarity_matrix (np.ndarray): Similarity matrix
            cluster_names (list): Names of cultural clusters
            threshold (float): Similarity threshold for reporting
            
        Returns:
            list: List of similar pairs
        """
        similar_pairs = []
        n = len(cluster_names)
        
        for i in range(n):
            for j in range(i + 1, n):
                similarity = similarity_matrix[i][j]
                if similarity >= threshold:
                    similar_pairs.append({
                        'cluster1': cluster_names[i],
                        'cluster2': cluster_names[j],
                        'similarity': similarity
                    })
        
        return sorted(similar_pairs, key=lambda x: x['similarity'], reverse=True)
    
    def process_dataset(self, dataset_path, output_path=None, sample_size=None):
        """
        Process entire dataset and generate similarity report.
        
        Args:
            dataset_path (str): Path to the JSON dataset
            output_path (str): Path to save the output report
            sample_size (int): Number of questions to process (None for all)
            
        Returns:
            dict: Complete analysis results
        """
        print(f"Loading dataset from: {dataset_path}")
        
        # Load dataset
        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Filter questions that have cultural cluster responses
        cultural_clusters = [
            "anglo", "eastern_europe", "latin-america", "latin_europe",
            "confucian_asia", "nordic_europe", "sub-saharan_africa",
            "southern-asia", "germanic_europe", "middle_east"
        ]
        
        valid_questions = [
            item for item in data 
            if item.get('Question') and any(cluster in item for cluster in cultural_clusters)
        ]
        
        if sample_size:
            valid_questions = valid_questions[:sample_size]
        
        print(f"Found {len(valid_questions)} valid questions to analyze")
        
        # Process each question
        all_results = []
        
        for i, question_data in enumerate(tqdm(valid_questions, desc="Analyzing questions")):
            result = self.analyze_question_similarity(question_data)
            if result:
                result['question_index'] = i
                all_results.append(result)
        
        # Generate summary report
        summary_report = self.generate_summary_report(all_results)
        
        # Save results if output path provided
        if output_path:
            self.save_results(all_results, summary_report, output_path)
        
        return {
            'detailed_results': all_results,
            'summary_report': summary_report
        }
    
    def generate_summary_report(self, results):
        """
        Generate a summary report from all similarity analyses.
        
        Args:
            results (list): List of question analysis results
            
        Returns:
            dict: Summary report
        """
        if not results:
            return {}
        
        summary = {
            'total_questions': len(results),
            'metrics_used': [],
            'overall_statistics': {},
            'domain_analysis': {},
            'most_similar_clusters': {},
            'high_minhash_similarity_count': 0
        }
        
        # Determine which metrics were used
        if results[0]['similarities']:
            summary['metrics_used'] = [
                key for key in results[0]['similarities'].keys() 
                if not key.endswith('_stats')
            ]
        
        # Calculate overall statistics for each metric
        for metric in summary['metrics_used']:
            all_similarities = []
            
            for result in results:
                similarity_matrix = result['similarities'][metric]
                n = similarity_matrix.shape[0]
                
                # Get upper triangle values
                for i in range(n):
                    for j in range(i + 1, n):
                        all_similarities.append(similarity_matrix[i][j])
            
            if all_similarities:
                summary['overall_statistics'][metric] = {
                    'mean': np.mean(all_similarities),
                    'std': np.std(all_similarities),
                    'min': np.min(all_similarities),
                    'max': np.max(all_similarities),
                    'median': np.median(all_similarities)
                }
        
        # Analyze by domain
        domains = {}
        
        for result in results:
            domain = result['domain']
            
            if domain not in domains:
                domains[domain] = []
            
            domains[domain].append(result)
        
        # Calculate average similarities by domain
        summary['domain_analysis'] = self._analyze_groups(domains, summary['metrics_used'])
        
        # Find most similar cluster pairs overall
        summary['most_similar_clusters'] = self._find_cluster_pair_similarities(results, summary['metrics_used'], top_k=10)
        
        # Count questions with high similarity using MinHash threshold
        high_similarity_threshold = 0.70
        high_similarity_count = 0
        
        for result in results:
            if 'minhash_jaccard' in result['similarities']:
                similarity_matrix = result['similarities']['minhash_jaccard']
                n = similarity_matrix.shape[0]
                
                # Check if any pair has similarity above threshold (excluding diagonal)
                has_high_similarity = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if similarity_matrix[i][j] > high_similarity_threshold:
                            has_high_similarity = True
                            break
                    if has_high_similarity:
                        break
                
                if has_high_similarity:
                    high_similarity_count += 1
        
        summary['high_minhash_similarity_count'] = high_similarity_count
        
        return summary
    
    def _analyze_groups(self, groups, metrics):
        """Helper method to analyze groups (domains)."""
        group_analysis = {}
        
        for group_name, group_results in groups.items():
            group_stats = {'count': len(group_results)}
            
            for metric in metrics:
                all_similarities = []
                
                for result in group_results:
                    if metric in result['similarities']:
                        similarity_matrix = result['similarities'][metric]
                        n = similarity_matrix.shape[0]
                        
                        for i in range(n):
                            for j in range(i + 1, n):
                                all_similarities.append(similarity_matrix[i][j])
                
                if all_similarities:
                    group_stats[metric] = {
                        'mean': np.mean(all_similarities),
                        'std': np.std(all_similarities)
                    }
            
            group_analysis[group_name] = group_stats
        
        return group_analysis
    
    def _find_cluster_pair_similarities(self, results, metrics, top_k=10):
        """Find most similar cluster pairs across all questions."""
        cluster_pairs = {}
        
        for result in results:
            cluster_names = result['cluster_names']
            
            for metric in metrics:
                if metric not in cluster_pairs:
                    cluster_pairs[metric] = {}
                
                similarity_matrix = result['similarities'][metric]
                n = len(cluster_names)
                
                for i in range(n):
                    for j in range(i + 1, n):
                        pair = tuple(sorted([cluster_names[i], cluster_names[j]]))
                        similarity = similarity_matrix[i][j]
                        
                        if pair not in cluster_pairs[metric]:
                            cluster_pairs[metric][pair] = []
                        
                        cluster_pairs[metric][pair].append(similarity)
        
        # Calculate average similarities for each pair
        top_pairs = {}
        for metric in metrics:
            pairs_avg = []
            
            for pair, similarities in cluster_pairs[metric].items():
                avg_similarity = np.mean(similarities)
                pairs_avg.append({
                    'clusters': pair,
                    'avg_similarity': avg_similarity,
                    'count': len(similarities)
                })
            
            # Sort by average similarity
            pairs_avg.sort(key=lambda x: x['avg_similarity'], reverse=True)
            top_pairs[metric] = pairs_avg[:top_k]
        
        return top_pairs
    
    def save_results(self, detailed_results, summary_report, output_path):
        """
        Save analysis results to files.
        
        Args:
            detailed_results (list): Detailed question-by-question results
            summary_report (dict): Summary report
            output_path (str): Base path for output files
        """
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        
        # Save detailed results
        detailed_path = f"{output_path}_detailed.json"
        with open(detailed_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_results, f, indent=2, default=str)
        
        # Save summary report
        summary_path = f"{output_path}_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary_report, f, indent=2, default=str)
        
        # Save human-readable report
        readable_path = f"{output_path}_report.txt"
        self.save_readable_report(summary_report, detailed_results, readable_path)
        
        print(f"✓ Results saved:")
        print(f"  - Detailed: {detailed_path}")
        print(f"  - Summary: {summary_path}")
        print(f"  - Report: {readable_path}")
    
    def save_readable_report(self, summary_report, detailed_results, output_path):
        """Save a human-readable report."""
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("CULTURAL SURVEY OPTIONS SIMILARITY ANALYSIS REPORT\n")
            f.write("=" * 55 + "\n\n")
            
            # Overall statistics
            f.write("OVERALL STATISTICS\n")
            f.write("-" * 18 + "\n")
            f.write(f"Total questions analyzed: {summary_report['total_questions']}\n")
            f.write(f"Metrics used: {', '.join(summary_report['metrics_used'])}\n")
            f.write(f"Questions with high MinHash Jaccard similarity (>0.70): {summary_report['high_minhash_similarity_count']}\n\n")
            
            # Metric statistics
            for metric, stats in summary_report['overall_statistics'].items():
                f.write(f"{metric.upper()} SIMILARITY STATISTICS:\n")
                f.write(f"  Mean: {stats['mean']:.3f}\n")
                f.write(f"  Std:  {stats['std']:.3f}\n")
                f.write(f"  Min:  {stats['min']:.3f}\n")
                f.write(f"  Max:  {stats['max']:.3f}\n")
                f.write(f"  Median: {stats['median']:.3f}\n\n")
            
            # Most similar cluster pairs
            f.write("MOST SIMILAR CLUSTER PAIRS\n")
            f.write("-" * 27 + "\n")
            for metric, pairs in summary_report['most_similar_clusters'].items():
                f.write(f"\n{metric.upper()} - Top 5 Most Similar Pairs:\n")
                for i, pair_info in enumerate(pairs[:5]):
                    clusters = pair_info['clusters']
                    similarity = pair_info['avg_similarity']
                    count = pair_info['count']
                    f.write(f"  {i+1}. {clusters[0]} ↔ {clusters[1]}: {similarity:.3f} (n={count})\n")
            
            # Domain analysis
            f.write("\n\nDOMAIN ANALYSIS\n")
            f.write("-" * 14 + "\n")
            for domain, stats in summary_report['domain_analysis'].items():
                f.write(f"\n{domain}:\n")
                f.write(f"  Questions: {stats['count']}\n")
                for metric in summary_report['metrics_used']:
                    if metric in stats:
                        f.write(f"  {metric} mean: {stats[metric]['mean']:.3f}\n")
            


def main():
    """Main function to run the similarity checker."""
    parser = argparse.ArgumentParser(description='Efficient similarity checker for cultural survey options using MinHash')
    parser.add_argument('dataset_path', help='Path to the JSON dataset file')
    parser.add_argument('-o', '--output', default='similarity_analysis', 
                       help='Output path prefix (default: similarity_analysis)')
    parser.add_argument('-n', '--sample-size', type=int, default=None,
                       help='Number of questions to analyze (default: all)')
    parser.add_argument('--num-hashes', type=int, default=64,
                       help='Number of hash functions for MinHash (default: 64)')
    
    args = parser.parse_args()
    
    # Initialize similarity checker
    print("Initializing Efficient Similarity Checker...")
    checker = SimilarityChecker(num_hashes=args.num_hashes)
    
    # Process dataset
    results = checker.process_dataset(
        dataset_path=args.dataset_path,
        output_path=args.output,
        sample_size=args.sample_size
    )
    
    print("\n✓ Analysis complete!")
    print(f"✓ Processed {len(results['detailed_results'])} questions")
    
    # Print quick summary
    summary = results['summary_report']
    if 'overall_statistics' in summary:
        print("\nQuick Summary:")
        for metric, stats in summary['overall_statistics'].items():
            print(f"  {metric}: mean={stats['mean']:.3f}, std={stats['std']:.3f}")

if __name__ == "__main__":
    main() 