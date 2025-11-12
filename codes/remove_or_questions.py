import json
import re
import argparse

def main():
    parser = argparse.ArgumentParser(description="Filter out questions containing standalone 'or'.")
    parser.add_argument('input', help='Path to input JSON file')
    parser.add_argument('output', nargs='?', help='Path to output JSON file (default: overwrite input)')
    args = parser.parse_args()

    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)

    pattern = re.compile(r"\bor\b", flags=re.IGNORECASE)
    filtered = []
    for item in data:
        question = item.get('Question', '')
        if not pattern.search(question):
            filtered.append(item)

    outpath = args.output or args.input
    with open(outpath, 'w', encoding='utf-8') as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)

    print(f"Filtered {len(data) - len(filtered)} items; wrote {len(filtered)} items to {outpath}.")

if __name__ == '__main__':
    main()
