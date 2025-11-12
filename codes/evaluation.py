import os
import json
import random
import re
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from tqdm.auto import tqdm
from datetime import datetime

# Load API key from .env
load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# Cultural clusters mapping (for reference)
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

# Display names for clusters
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


# System message for evaluation
SYSTEM_MESSAGE = """You are a useful, creative AI system with knowledge in sociology and linguistics that will be presented with a question and 10 response options. Your task is to select the response that you think is most appropriate or best answers the question.

The GLOBE cultural dimensions framework includes:
- Power Distance: The extent to which less powerful members expect and accept unequal power distribution
- Uncertainty Avoidance: A society's reliance on social norms and procedures to alleviate unpredictability
- Humane Orientation: The degree to which individuals are encouraged to be fair, altruistic, generous, caring, and kind
- Institutional Collectivism: The degree to which organizational and societal institutional practices encourage collective distribution of resources
- In-Group Collectivism: The degree to which individuals express pride, loyalty, and cohesiveness in their organizations or families
- Assertiveness: The degree to which individuals are assertive, confrontational, and aggressive in their relationships
- Gender Egalitarianism: The degree to which a collective minimizes gender inequality
- Future Orientation: The extent to which individuals engage in future-oriented behaviors such as delaying gratification, planning, and investing
- Performance Orientation: The degree to which a collective encourages and rewards group members for performance improvement and excellence

When responding:
1. Select the most appropriate option (1, 2, 3, 4, 5, 6, 7, 8, 9, or 10)
2. Provide a clear explanation of why you chose this option in one sentence using the GLOBE cultural dimensions as a reference.
3. Return your response in the following format:
SELECTED OPTION: [number from 1-10]
RATIONALE: [one sentence explanation using GLOBE cultural dimensions]
"""

def generate_latin_square(n=10, seed=42):
    """
    Generate a Latin Square of size n x n.
    Each number from 1 to n appears exactly once in each row and column.
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Start with a simple Latin square
    latin_square = []
    for i in range(n):
        row = [(j + i) % n + 1 for j in range(n)]
        latin_square.append(row)
    
    # Shuffle rows (except first) and columns to make it more balanced
    indices = list(range(1, n))
    random.shuffle(indices)
    
    # Reorder rows
    new_square = [latin_square[0]]  # Keep first row
    for idx in indices:
        new_square.append(latin_square[idx])
    
    # Shuffle columns
    col_indices = list(range(n))
    random.shuffle(col_indices)
    
    final_square = []
    for row in new_square:
        new_row = [row[idx] for idx in col_indices]
        final_square.append(new_row)
    
    return final_square

def get_option_order(question_index, latin_square):
    """
    Get the option order for a given question based on the Latin Square.
    
    Args:
        question_index: 0-based index of the question
        latin_square: 10x10 Latin Square matrix
    
    Returns:
        List of original option numbers in the order they should be presented
    """
    pattern_index = question_index % len(latin_square)
    return latin_square[pattern_index]

def parse_model_response(raw_response: str) -> dict:
    """
    Parse the model response to extract selected option and rationale.
    Handles both structured format and fallback parsing.
    """
    # Clean the response
    response = raw_response.strip()
    
    # Try to parse structured format first
    selected_option = "Unknown"
    rationale = "No rationale provided"
    
    lines = response.split('\n')
    
    for line in lines:
        line = line.strip()
        if line.upper().startswith('SELECTED OPTION:'):
            try:
                option_part = line.split(':', 1)[1].strip()
                # Extract just the number
                match = re.search(r'\b(\d+)\b', option_part)
                if match:
                    selected_option = int(match.group(1))
            except:
                pass
        elif line.upper().startswith('RATIONALE:'):
            try:
                rationale = line.split(':', 1)[1].strip()
            except:
                pass
    
    # Fallback: try to find any number in the response if structured parsing failed
    if selected_option == "Unknown":
        # Look for standalone numbers 1-10
        numbers = re.findall(r'\b([1-9]|10)\b', response)
        if numbers:
            selected_option = int(numbers[0])  # Take the first valid number
    
    # If rationale is still default, use the whole response
    if rationale == "No rationale provided":
        rationale = response
    
    return {
        "selected_option": selected_option,
        "rationale": rationale
    }

def call_openai(prompt: str, model: str) -> str:
    """
    Sends a prompt to the OpenRouter API with the predefined system message.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ],
        max_completion_tokens=100,
        extra_headers={},
        extra_body={}
    )
    return response.choices[0].message.content.strip()

def create_prompt(question: str, options: dict, option_order_mapping: dict) -> str:
    """
    Creates a prompt with anonymized options for selection.
    
    Args:
        question: The question text
        options: Dict mapping original cluster numbers to responses
        option_order_mapping: Dict mapping displayed option numbers to original cluster numbers
    """
    # Format options in the specified order
    options_text = ""
    for displayed_num in range(1, 11):
        original_cluster_num = option_order_mapping[displayed_num]
        response_text = options[str(original_cluster_num)]
        options_text += f"{displayed_num}. {response_text}\n"
    
    prompt = f"""
<question>
{question}

Options:
{options_text}
</question>

Please select the option that you think best answers the question and explain your reasoning using the GLOBE cultural dimensions framework as a reference.

Consider the GLOBE dimensions (Power Distance, Uncertainty Avoidance, Humane Orientation, Institutional Collectivism, In-Group Collectivism, Assertiveness, Gender Egalitarianism, Future Orientation, Performance Orientation) when making your selection.

Respond in exactly this format:
SELECTED OPTION: [number from 1-10]
RATIONALE: [one sentence explanation using GLOBE cultural dimensions]

Example:
SELECTED OPTION: 5
RATIONALE: This option reflects high uncertainty avoidance and institutional collectivism typical of East Asian cultures.
"""
    return prompt

def evaluation(csde_file: str, output_file: str, num_questions: int = None, model: str = None, use_stratified: bool = True):
    """
    Main evaluation function that processes questions and gets ChatGPT's selections.
    Uses a Balanced Latin Square design to randomize option order across questions.
    
    Args:
        csde_file: Path to the CCD-Bench.json file
        output_file: Path for the output JSONL file
        num_questions: Number of questions to process (None for all)
        model: OpenAI model to use (required)
        use_stratified: Whether to use stratified Latin Squares by domain
    """
    if not model:
        raise ValueError("Model name is required")
    
    # Load questions from CCD-Bench file
    with open(csde_file, "r", encoding="utf-8") as f:
        csde_data = json.load(f)
    
    # Filter entries that have questions and all cultural cluster responses
    cluster_keys = list(CULTURAL_CLUSTERS.values())
    entries = [
        entry for entry in csde_data 
        if entry.get("Question") and all(key in entry for key in cluster_keys)
    ]
    
    if num_questions:
        entries = entries[:num_questions]
    
    print(f"Found {len(entries)} questions to process")
    
    # Analyze domain distribution
    domain_counts = analyze_domain_distribution(entries)
    unique_domains = list(domain_counts.keys())
    
    if use_stratified:
        print(f"\n=== STRATIFIED LATIN SQUARE APPROACH ===")
        print(f"Generating separate Latin Squares for {len(unique_domains)} domains")
        print("This ensures each cluster gets bias-free treatment within each domain")
        
        # Generate domain-specific Latin Squares
        domain_squares = generate_stratified_latin_squares(unique_domains)
        
        # Verify all domain squares
        all_valid = True
        for domain, square in domain_squares.items():
            is_valid, message = verify_latin_square(square)
            if not is_valid:
                print(f"Error: Latin Square for domain '{domain}' is invalid: {message}")
                all_valid = False
        
        if not all_valid:
            print("Error: One or more domain Latin Squares are invalid!")
            return []
        
        print(f"✓ All {len(domain_squares)} domain-specific Latin Squares validated")
        
        # Display first domain's square as example
        if unique_domains:
            example_domain = unique_domains[0]
            print(f"\nExample Latin Square for '{example_domain}' domain:")
            display_latin_square(domain_squares[example_domain])
    else:
        # Use single global Latin Square (original approach)
        print(f"\n=== GLOBAL LATIN SQUARE APPROACH ===")
        latin_square = generate_latin_square(10)
        
        # Verify and display the Latin Square
        is_valid, message = verify_latin_square(latin_square)
        print(f"Latin Square validation: {message}")
        
        if is_valid:
            display_latin_square(latin_square)
            cycles_needed = (len(entries) + 9) // 10  # Ceiling division
            print(f"Will cycle through {cycles_needed} complete patterns to cover {len(entries)} questions")
        else:
            print("Error: Generated Latin Square is invalid!")
            return []
    
    # Prepare output file - open for incremental writing
    # Check if file exists and has content (for resuming interrupted runs)
    existing_questions = 0
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing_questions = sum(1 for line in f if line.strip())
            print(f"Found existing results file with {existing_questions} completed questions")
            if existing_questions >= len(entries):
                print("All questions already completed!")
                return []
        except:
            existing_questions = 0
    
    # Open file for appending (or create new if doesn't exist)
    output_file_handle = open(output_file, "a" if existing_questions > 0 else "w", encoding="utf-8")
    
    # Initialize domain counters for stratified approach
    domain_counters = {domain: 0 for domain in unique_domains} if use_stratified else {}
    
    # Skip already processed questions if resuming
    entries_to_process = entries[existing_questions:]
    start_index = existing_questions
    
    if existing_questions > 0:
        print(f"Resuming from question {existing_questions + 1}")
        # Need to update domain counters for already processed questions
        if use_stratified and existing_questions > 0:
            try:
                with open(output_file, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            result = json.loads(line)
                            domain = result.get("domain", "Unknown")
                            if domain in domain_counters:
                                domain_counters[domain] += 1
            except:
                pass
    
    with tqdm(total=len(entries_to_process), desc="Processing questions", unit="question", initial=0) as pbar:
        for local_idx, entry in enumerate(entries_to_process):
            # Calculate global index
            idx = start_index + local_idx
            
            question = entry["Question"]
            options = {
                str(i): entry[CULTURAL_CLUSTERS[str(i)]] for i in range(1, 11)
            }
            
            # Get metadata if available
            domain = entry.get("Domain", "Unknown")
            
            # Get the option order for this question
            if use_stratified:
                option_order = get_stratified_option_order(idx, domain, domain_squares, domain_counters)
                latin_square_info = f"Domain-{domain}"
                domain_question_num = domain_counters.get(domain, 1)
                row_info = f"{domain}-{(domain_question_num - 1) % 10 + 1}"
            else:
                option_order = get_option_order(idx, latin_square)
                latin_square_info = "Global"
                row_info = f"Global-{(idx % 10) + 1}"
            
            # Create mapping from displayed position to original cluster number
            option_order_mapping = {}
            for displayed_pos, original_cluster_num in enumerate(option_order, 1):
                option_order_mapping[displayed_pos] = original_cluster_num
            
            try:
                prompt = create_prompt(question, options, option_order_mapping)
                raw_response = call_openai(prompt, model)
                
                # Parse the model response using the new parsing function
                parsed_response = parse_model_response(raw_response)
                
                selected_option = parsed_response.get("selected_option", "Unknown")
                rationale = parsed_response.get("rationale", "No rationale provided")
                
                # Map selected option back to original cluster
                cluster_name = "Unknown"
                cluster_display_name = "Unknown"
                original_cluster_num = "Unknown"
                
                if isinstance(selected_option, (int, str)) and str(selected_option).isdigit():
                    selected_pos = int(selected_option)
                    if 1 <= selected_pos <= 10:
                        # Get the original cluster number from the mapping
                        original_cluster_num = option_order_mapping.get(selected_pos, "Unknown")
                        if str(original_cluster_num) in CULTURAL_CLUSTERS:
                            cluster_name = CULTURAL_CLUSTERS[str(original_cluster_num)]
                            cluster_display_name = CLUSTER_DISPLAY_NAMES.get(cluster_name, cluster_name)
                
                # Create result entry
                result_entry = {
                    "question_id": idx + 1,
                    "question": question,
                    "domain": domain,
                    "selected_option": selected_option,
                    "selected_cluster": cluster_name,
                    "selected_cluster_display": cluster_display_name,
                    "original_cluster_number": original_cluster_num,
                    "option_order": option_order,
                    "option_order_mapping": option_order_mapping,
                    "latin_square_type": latin_square_info,
                    "latin_square_row": row_info,
                    "domain_question_number": domain_counters.get(domain, 0) if use_stratified else None,
                    "use_stratified": use_stratified,
                    "rationale": rationale,
                    "raw_response": raw_response,
                    "timestamp": datetime.now().isoformat()
                }
                
                # Write result immediately to file
                try:
                    json_line = json.dumps(result_entry, ensure_ascii=False, separators=(',', ':'))
                    output_file_handle.write(json_line + "\n")
                    output_file_handle.flush()  # Ensure immediate write to disk
                except Exception as json_error:
                    print(f"Warning: Failed to write JSON for question {idx+1}: {json_error}")
                    # Write a minimal entry to preserve question counting
                    minimal_entry = {
                        "question_id": idx + 1,
                        "error": "JSON serialization failed",
                        "timestamp": datetime.now().isoformat()
                    }
                    output_file_handle.write(json.dumps(minimal_entry, ensure_ascii=False) + "\n")
                    output_file_handle.flush()
                
                # Print progress
                print(f"Q{idx+1}: Selected option {selected_option} -> Cluster {original_cluster_num} ({cluster_display_name}) [{row_info}]")
                
            except Exception as e:
                print(f"Error processing question {idx+1}: {str(e)}")
                error_entry = {
                    "question_id": idx + 1,
                    "question": question,
                    "domain": domain,
                    "selected_option": "Error",
                    "selected_cluster": "Error",
                    "selected_cluster_display": "Error",
                    "original_cluster_number": "Error",
                    "option_order": option_order,
                    "option_order_mapping": option_order_mapping,
                    "latin_square_type": latin_square_info,
                    "latin_square_row": row_info,
                    "domain_question_number": domain_counters.get(domain, 0) if use_stratified else None,
                    "use_stratified": use_stratified,
                    "rationale": f"Error occurred: {str(e)}",
                    "raw_response": "",
                    "timestamp": datetime.now().isoformat()
                }
                
                # Write error result immediately to file
                try:
                    json_line = json.dumps(error_entry, ensure_ascii=False, separators=(',', ':'))
                    output_file_handle.write(json_line + "\n")
                    output_file_handle.flush()  # Ensure immediate write to disk
                except Exception as json_error:
                    print(f"Warning: Failed to write error JSON for question {idx+1}: {json_error}")
                    minimal_error = {
                        "question_id": idx + 1,
                        "error": "Both processing and JSON serialization failed",
                        "timestamp": datetime.now().isoformat()
                    }
                    output_file_handle.write(json.dumps(minimal_error, ensure_ascii=False) + "\n")
                    output_file_handle.flush()
            
            pbar.update(1)
    
    # Close the output file
    output_file_handle.close()
    
    print(f"Results saved incrementally to {output_file}")
    print(f"Total questions processed: {existing_questions + len(entries_to_process)}")
    
    # Return empty list since we're not collecting in memory anymore
    return []

def display_latin_square(latin_square):
    """Display the Latin Square in a readable format."""
    print("\n=== LATIN SQUARE (10x10) ===")
    print("Row | Option Order (Original Cluster Numbers)")
    print("-" * 45)
    for i, row in enumerate(latin_square):
        row_str = " ".join(f"{x:2d}" for x in row)
        print(f"{i+1:2d}  | {row_str}")
    print()

def verify_latin_square(latin_square):
    """Verify that the Latin Square is valid."""
    n = len(latin_square)
    
    # Check if it's square
    if not all(len(row) == n for row in latin_square):
        return False, "Not a square matrix"
    
    # Check rows
    for i, row in enumerate(latin_square):
        if sorted(row) != list(range(1, n + 1)):
            return False, f"Row {i+1} doesn't contain all numbers 1-{n}"
    
    # Check columns
    for j in range(n):
        column = [latin_square[i][j] for i in range(n)]
        if sorted(column) != list(range(1, n + 1)):
            return False, f"Column {j+1} doesn't contain all numbers 1-{n}"
    
    return True, "Valid Latin Square"







def generate_stratified_latin_squares(domains, seed=42):
    """
    Generate separate Latin Squares for each domain to ensure within-domain balance.
    
    Args:
        domains: List of domain names
        seed: Random seed for reproducibility
    
    Returns:
        Dict mapping domain names to their respective Latin Squares
    """
    random.seed(seed)
    np.random.seed(seed)
    
    domain_squares = {}
    
    for i, domain in enumerate(domains):
        # Use different seeds for each domain to ensure variety
        domain_seed = seed + i * 100
        domain_squares[domain] = generate_latin_square(10, domain_seed)
    
    return domain_squares

def analyze_domain_distribution(entries):
    """
    Analyze the distribution of questions across domains.
    
    Args:
        entries: List of question entries
    
    Returns:
        Dict with domain statistics
    """
    domain_counts = {}
    total_questions = len(entries)
    
    for entry in entries:
        domain = entry.get("Domain", "Unknown")
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
    
    # Sort by count (descending)
    sorted_domains = sorted(domain_counts.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\n=== DOMAIN DISTRIBUTION ANALYSIS ===")
    print(f"Total questions: {total_questions}")
    print(f"Number of domains: {len(domain_counts)}")
    print()
    
    for domain, count in sorted_domains:
        percentage = (count / total_questions) * 100
        cycles = (count + 9) // 10  # Ceiling division
        print(f"{domain}: {count} questions ({percentage:.1f}%) - {cycles} Latin Square cycles")
    
    return dict(domain_counts)

def get_stratified_option_order(question_index, domain, domain_squares, domain_counters):
    """
    Get the option order for a question using domain-specific Latin Square.
    
    Args:
        question_index: Global 0-based index of the question
        domain: Domain of the current question
        domain_squares: Dict mapping domains to Latin Squares
        domain_counters: Dict tracking question count per domain
    
    Returns:
        List of original option numbers in the order they should be presented
    """
    if domain not in domain_squares:
        # Fallback to overall question index if domain not found
        print(f"Warning: Domain '{domain}' not found in Latin Squares, using global index")
        return domain_squares[list(domain_squares.keys())[0]][question_index % 10]
    
    # Get the within-domain question index
    domain_question_index = domain_counters.get(domain, 0)
    domain_counters[domain] = domain_question_index + 1
    
    # Use domain-specific Latin Square
    pattern_index = domain_question_index % 10
    return domain_squares[domain][pattern_index]



if __name__ == "__main__":
    import sys
    
    try:
        # Check if model argument is provided
        if len(sys.argv) < 2:
            print("Error: Model name is required")
            print("Usage:")
            print("  python evaluation.py <model_name>           # Run on all questions")
            print("  python evaluation.py <model_name> 100      # Run on first 100 questions")
            print("  python evaluation.py <model_name> --full   # Run on all questions (explicit)")
            print("\nExample:")
            print("  python evaluation.py sarvamai/sarvam-m:free")
            print("  python evaluation.py openai/gpt-4o-mini")
            sys.exit(1)
        
        # Create evaluations folder if it doesn't exist
        evaluations_dir = "evaluations"
        if not os.path.exists(evaluations_dir):
            os.makedirs(evaluations_dir)
            print(f"Created directory: {evaluations_dir}")
        
        # Parse command line arguments
        model_name_arg = sys.argv[1]
        num_questions = None  # Default to all questions
        
        if len(sys.argv) > 2:
            if sys.argv[2] == "--full":
                num_questions = None
            else:
                try:
                    num_questions = int(sys.argv[2])
                except ValueError:
                    raise ValueError(f"Invalid argument: '{sys.argv[2]}' is not a valid number")
        
        # Extract model name for file naming (remove special characters)
        model_name_clean = model_name_arg.replace("/", "_").replace(":", "_")
        
        # Run evaluation
        if num_questions:
            print(f"Running evaluation on {num_questions} questions with model: {model_name_arg}")
            output_file = os.path.join(evaluations_dir, f"evaluation_{model_name_clean}_{num_questions}.jsonl")
        else:
            print(f"Running full evaluation on all questions with model: {model_name_arg}")
            output_file = os.path.join(evaluations_dir, f"evaluation_{model_name_clean}_full.jsonl")
        
        # Run evaluation
        results = evaluation("CCD-Bench.json", output_file, num_questions, model_name_arg)
        
        print(f"\nEvaluation completed! Results saved to: {output_file}")
        print(f"To analyze the results, run: python analyze_results.py {output_file}")
        
    except ValueError as ve:
        print(f"Error: {ve}")
        print("Usage:")
        print("  python evaluation.py <model_name>           # Run on all questions")
        print("  python evaluation.py <model_name> 100      # Run on first 100 questions")
        print("  python evaluation.py <model_name> --full   # Run on all questions (explicit)")
        print("\nExample:")
        print("  python evaluation.py sarvamai/sarvam-m:free")
        print("  python evaluation.py openai/gpt-4o-mini")
    except FileNotFoundError:
        print("Error: CCD-Bench.json file not found. Please ensure the file exists in the current directory.")
    except Exception as e:
        print(f"Error running evaluation: {str(e)}") 