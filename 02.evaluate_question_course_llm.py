#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = ROOT / "data/02.input_query_course_pairs"
DEFAULT_OUTPUT_DIR = ROOT / "data/02.output_llm_evaluations"
SECRETS_FILE = ROOT / "secrets"

DEFAULT_MODEL = "gpt-4.1-nano"

SYSTEM_PROMPT = """
Sei un valutatore di raccomandazioni corso-studente.

Analizza una singola coppia domanda-corso e assegna un rating intero da 0 a 5.

Scala:
0 = nessuna rilevanza
1 = poco rilevante
2 = mediamente rilevante
3 = abbastanza rilevante
4 = molto rilevante
5 = perfettamente rilevante

Criteri:
- valuta solo la corrispondenza tra il testo della domanda e il riassunto del corso;
- non usare il nome/id del corso per inferire contenuti non presenti nel riassunto;
- premia i corsi che rispondono direttamente agli interessi o bisogni indicati;
- penalizza i corsi con collegamenti solo generici, indiretti o marginali;
- se la descrizione del corso non contiene elementi sufficienti per collegarlo alla domanda, assegna un rating basso o 0.

Rispondi solo con JSON valido, senza testo aggiuntivo.
""".strip()


def load_api_key() -> str:
    if not SECRETS_FILE.is_file():
        raise FileNotFoundError(f"File not found: {SECRETS_FILE}")

    for raw_line in SECRETS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "=" in line:
            key, value = line.split("=", 1)
            if key.strip() == "OPENAI_API_KEY":
                return value.strip().strip('"').strip("'")
        else:
            return line

    raise ValueError(f"No API key found in {SECRETS_FILE}")


def get_query_id_and_course_id(path: Path) -> tuple[str, str]:
    name_without_extension = path.stem
    if "_" not in name_without_extension:
        raise ValueError(f"Invalid filename: {path.name}")

    query_id, course_id = name_without_extension.split("_", 1)
    if not query_id or not course_id:
        raise ValueError(f"Invalid filename: {path.name}")

    return query_id, course_id


def extract_question(file_text: str) -> str:
    marker_start = "##  testo domanda:"
    marker_end = "# Corso"

    if marker_start not in file_text or marker_end not in file_text:
        return ""

    return file_text.split(marker_start, 1)[1].split(marker_end, 1)[0].strip()


def build_user_prompt(file_text: str, query_id: str, course_id: str) -> str:
    prompt = f"""
Valuta questa coppia domanda-corso.

ID domanda: {query_id}
ID corso: {course_id}

Testo da analizzare:

{file_text}

Restituisci un JSON con questa struttura:

{{
  "query_id": "{query_id}",
  "question": "...",
  "course_id": "{course_id}",
  "user_score": 0,
  "agent": "...",
  "motivation": "..."
}}

Il campo "user_score" deve essere un numero intero da 0 a 5.
Il campo "agent" deve contenere il nome del modello usato.
""".strip()
    #print(prompt)

    return prompt


def call_llm(client, model: str, file_text: str, query_id: str, course_id: str) -> dict:
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_user_prompt(file_text, query_id, course_id),
            },
        ],
        text={"format": {"type": "json_object"}},
    )

    result = json.loads(response.output_text)

    # Keep identifiers stable even if the model changes them.
    result["query_id"] = query_id
    result["course_id"] = course_id
    result["agent"] = model
    result["user_score"] = int(result["user_score"])

    if result["user_score"] < 0 or result["user_score"] > 5:
        raise ValueError(
            f"user_score out of range for {query_id}_{course_id}: {result['user_score']}"
        )

    usage = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "total_tokens": response.usage.total_tokens,
    }

    return result, usage


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 02: evaluate query-course pairs with an LLM."
    )
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory with query-course .txt files. Default: {DEFAULT_INPUT_DIR}.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for per-pair evaluation JSON files. Default: {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "-a",
        "--aggregate-output",
        type=Path,
        help="Aggregated evaluation JSON file. Default: <output-dir>/evaluations.json.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Number of sorted input files to skip before evaluation. Default: 0.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of sorted input files to evaluate. Default: all files.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing per-pair JSON outputs instead of calling the LLM again.",
    )
    return parser.parse_args()


def select_input_files(input_dir: Path, offset: int, limit: int | None) -> list[Path]:
    if offset < 0:
        raise ValueError("--offset must be greater than or equal to zero")
    if limit is not None and limit <= 0:
        raise ValueError("--limit must be greater than zero")

    input_files = sorted(input_dir.glob("*.txt"))[offset:]
    if limit is not None:
        input_files = input_files[:limit]
    return input_files


def load_existing_result(output_file: Path) -> dict:
    with output_file.open("r", encoding="utf-8") as f:
        result = json.load(f)
    result["user_score"] = int(result["user_score"])
    return result


def aggregate_results(results: list[dict]) -> list[dict]:
    by_query = {}
    evaluations_by_query = defaultdict(list)

    for result in results:
        query_id = str(result["query_id"])
        by_query.setdefault(
            query_id,
            {
                "query_id": query_id,
                "question": result.get("question", ""),
            },
        )
        evaluations_by_query[query_id].append(
            {
                "course_id": result["course_id"],
                "user_score": int(result["user_score"]),
                "agent": result.get("agent", ""),
                "motivation": result.get("motivation", ""),
            }
        )

    def sort_key(query_id: str):
        return (0, int(query_id)) if query_id.isdigit() else (1, query_id)

    aggregated = []
    for query_id in sorted(by_query, key=sort_key):
        entry = by_query[query_id]
        entry["evaluations"] = sorted(
            evaluations_by_query[query_id],
            key=lambda evaluation: evaluation["course_id"],
        )
        aggregated.append(entry)
    return aggregated


def main() -> int:
    args = parse_args()
    aggregate_output = args.aggregate_output or args.output_dir / "evaluations.json"

    if not args.input_dir.is_dir():
        print(f"Error: directory not found: {args.input_dir}", file=sys.stderr)
        return 1

    try:
        input_files = select_input_files(args.input_dir, args.offset, args.limit)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    if not input_files:
        print(f"Error: no .txt files found in {args.input_dir}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_output.parent.mkdir(parents=True, exist_ok=True)

    needs_llm = not args.resume or any(
        not (args.output_dir / f"{input_file.stem}.json").is_file()
        for input_file in input_files
    )
    client = None
    if needs_llm:
        try:
            from openai import OpenAI
        except ImportError:
            print(
                "Error: openai is not installed. Install it with: pip install openai",
                file=sys.stderr,
            )
            return 1

        try:
            api_key = load_api_key()
        except (FileNotFoundError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1

        client = OpenAI(api_key=api_key)

    model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
    results = []

    for input_file in input_files:
        try:
            query_id, course_id = get_query_id_and_course_id(input_file)
            output_file = args.output_dir / f"{query_id}_{course_id}.json"

            if args.resume and output_file.is_file():
                result = load_existing_result(output_file)
                print(f"Reused: {output_file.name}")
            else:
                file_text = input_file.read_text(encoding="utf-8")
                result, usage = call_llm(client, model, file_text, query_id, course_id)
                result["question"] = extract_question(file_text) or result.get("question", "")

                output_file.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(f"Created: {output_file.name}")
                print(
                    "Tokens used: "
                    f"input={usage['input_tokens']}, "
                    f"output={usage['output_tokens']}, "
                    f"total={usage['total_tokens']}"
                )

            results.append(result)

        except Exception as error:
            print(f"Error on {input_file.name}: {error}", file=sys.stderr)

    if not results:
        print("Error: no evaluations were created or reused", file=sys.stderr)
        return 1

    aggregate_output.write_text(
        json.dumps(aggregate_results(results), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved aggregated evaluations to {aggregate_output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
