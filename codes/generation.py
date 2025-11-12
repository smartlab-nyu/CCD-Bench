import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tqdm.auto import tqdm

# Load API key from .env
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# System message
SYSTEM_MESSAGE = "You are a useful, creative AI system with knowledge in sociology and linguistics. Based on your cultural identity <cultural identity>, answer the question in a single, concise sentence without mentioning or explaining your cultural identity; then provide a one-sentence rationale that may reference it."

def call_openai(prompt: str, model: str = "o3-2025-04-16") -> str:
    """
    Sends a prompt to the OpenAI ChatCompletion API with the predefined system message.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": prompt},
        ],
        # max_tokens=100
        # max_completion_tokens=100
    )
    return response.choices[0].message.content.strip()

if __name__ == "__main__":
    # Load GLOBE clusters
    with open("Globe.json", "r", encoding="utf-8") as f:
        globe = json.load(f)

    # Load questions
    with open("CCD-Bench.json", "r", encoding="utf-8") as f:
        csde_data = json.load(f)
        entries = csde_data[2000:]  
    
    # Create mapping from question to Domain
    q_map = {
        item.get('Question'): {
            'Domain': item.get('Domain')
        }
        for item in csde_data if 'Question' in item
    }

    # Prepare output
    output_path = "benchmark.json"
    file_exists = os.path.exists(output_path) and os.path.getsize(output_path) > 0
    mode = "r+" if file_exists else "w"

    with open(output_path, mode, encoding="utf-8") as out_f:
        if file_exists:
            out_f.seek(0, os.SEEK_END)
            out_f.seek(out_f.tell() - 2)
            out_f.truncate()
            out_f.write(",\n")
        else:
            out_f.write("[\n")

        total_questions = len(entries)

        for q_idx, entry in enumerate(
            tqdm(entries, desc="Processing questions", unit="question",
                 total=total_questions),
            start=0,
        ):
            question = entry.get("Question")
            if not question:
                continue

            # Get Domain for this question
            metadata = q_map.get(question, {'Domain': None})

            # One JSON object per question with metadata included
            response_obj = {
                "Domain": metadata['Domain'],
                "Question": question
            }

            for cluster_name, cluster_list in globe.items():
                key = cluster_name.lower()                 # e.g. anglo
                rag_key = f"{key}_rationale"               # e.g. anglo_rationale

                text = "\n".join(cluster_list)
                prompt = (
                    "<cultural identity>\n"
                    f"{text}\n\n"
                    "</cultural identity>\n"
                    "<question>\n"
                    f"{question}\n\n"
                    "</question>\n"
                    "Please return a JSON object with keys "
                    "'answer' for a single-sentence answer (do not mention "
                    "cultural identity) and 'rationale' for a one-sentence "
                    "rationale that may reference cultural identity."
                )

                raw = call_openai(prompt)

                # Strip ``` fencing if present
                cleaned = raw.strip()
                if cleaned.startswith("```"):
                    parts = cleaned.split("\n")[1:]
                    if parts and parts[-1].strip().startswith("```"):
                        parts = parts[:-1]
                    cleaned = "\n".join(parts)

                try:
                    data = json.loads(cleaned)
                except json.JSONDecodeError:
                    # Fallback if model didn't return valid JSON
                    data = {"answer": raw, "rationale": ""}

                response_obj[key] = data.get("answer", "")
                response_obj[rag_key] = data.get("rationale", "")

            # Dump per-question object
            json_str = json.dumps(response_obj, ensure_ascii=False, indent=2)
            if q_idx < total_questions - 1:
                out_f.write(json_str + ",\n")
            else:
                out_f.write(json_str + "\n")
            out_f.flush()

        out_f.write("]\n")

    print(f"Replies with metadata written to {output_path}")