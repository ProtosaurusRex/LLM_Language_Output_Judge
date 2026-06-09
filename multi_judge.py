## multi_judge.py
## Multi-agent consensus evaluation pipeline for medical dialogue linguistic quality
## 
## This module orchestrates a two-stage evaluation process:
##   Stage 1: Two independent judges (llama3 and mistral) evaluate each dialogue
##   Stage 2: If scores disagree significantly, a third judge (meta-judge) arbitrates
## 
## Output: aggregate scores, individual judge scores, resolution method, and flags
## 
## Usage: python multi_judge.py
## Input files: data/inputs/*.json
## Output file: data/outputs/eval_report.json

import json
from pathlib import Path
from judge_agent import judge_case, call_ollama, load_input_cases

## Threshold for disagreement detection: if any score differs by > this, meta-judge is called
DISAGREEMENT_THRESHOLD = 1.5
## Linguistic evaluation dimensions (excludes medical_accuracy, soap_adherence)
SCORE_KEYS = [
    "naturalness",
    "code_switching_quality",
    "register_consistency",
    "spoken_fluency",
    "lexical_appropriateness",
]


def average_scores(scores_a: dict, scores_b: dict) -> dict:
    ## Compute arithmetic mean of scores from two judges, key by key.
    ## Handles missing/null values gracefully.
    ## Merges flags from both judges (union).
    averaged = {}
    for key in SCORE_KEYS:
        a = scores_a.get(key)
        b = scores_b.get(key)

        numeric_values = [v for v in (a, b) if isinstance(v, (int, float))]
        averaged[key] = round(sum(numeric_values) / len(numeric_values), 2) if numeric_values else None

    flags_a = set(scores_a.get("flags", []))
    flags_b = set(scores_b.get("flags", []))
    averaged["flags"] = list(flags_a | flags_b)
    return averaged


def has_disagreement(scores_a: dict, scores_b: dict) -> bool:
    ## Check if two score dicts differ significantly on any criterion.
    ## Returns True if any score difference exceeds DISAGREEMENT_THRESHOLD.
    ## Treats null/missing values as 0.
    for key in SCORE_KEYS:
        a = scores_a.get(key)
        b = scores_b.get(key)
        if not isinstance(a, (int, float)):
            a = 0
        if not isinstance(b, (int, float)):
            b = 0
        if abs(a - b) > DISAGREEMENT_THRESHOLD:
            return True
    return False


def meta_judge(case: dict, scores_a: dict, scores_b: dict) -> dict:
    ## Use mistral as an arbitrator to resolve score disagreements between llama3 and mistral.
    ## Provides both score sets to the meta-judge for informed decision-making.
    ## Returns final arbitrated scores.
    meta_prompt = f"""Two judges evaluated this medical dialogue and disagreed significantly.

Judge A (llama3) scores: {json.dumps(scores_a)}
Judge B (mistral) scores: {json.dumps(scores_b)}

Dialogue: {case['dialogue']}
SOAP Note: {case['soap_note']}
Language: {case['language']}

Review the disagreement and return your final arbitrated scores as JSON only,
using the same schema as the judge scores. No preamble."""

    raw = call_ollama(meta_prompt, model="mistral")
    from judge_agent import extract_json
    return extract_json(raw)


def normalize_case(case):
    ## Convert input case formats to standard judge-expected structure.
    ## Handles dict cases (pass-through) and dialogue turn arrays (converts to case dict).
    if isinstance(case, dict):
        return case

    if isinstance(case, list) and all(
        isinstance(turn, dict) and "speaker" in turn and "text" in turn
        for turn in case
    ):
        dialogue = "\n".join(
            f"{turn['speaker'].capitalize()}: {turn['text']}" for turn in case
        )
        return {
            "case_id": "<unknown>",
            "language": "vi",
            "dialogue": dialogue,
            "soap_note": "",
        }

    raise ValueError("Unsupported case structure: expected dict or list of dialogue turns.")


def evaluate_case(case: dict, source: str = "<unknown>") -> dict:
    ## Execute full two-judge evaluation pipeline for a single case.
    ## 
    ## Process:
    ##   1. Normalize case structure
    ##   2. Judge with llama3 → scores_a
    ##   3. Judge with mistral → scores_b
    ##   4. If disagreement: call meta-judge → final_scores (resolution="meta_judge")
    ##      Else: average scores → final_scores (resolution="averaged")
    ## 
    ## Args: case (dict), source (str) - input filename for logging
    ## Returns: enriched case with final_scores, judge_a_scores, judge_b_scores, resolution
    case = normalize_case(case)
    case_id = case.get("case_id", "<unknown>")

    print(f"  → Judging file {source} with llama3...")
    result_a = judge_case(case, model="llama3")

    print(f"  → Judging file {source} with mistral...")
    result_b = judge_case(case, model="mistral")

    scores_a = result_a["scores"]
    scores_b = result_b["scores"]

    if has_disagreement(scores_a, scores_b):
        print(f"  ⚠ Disagreement detected — running meta-judge...")
        final_scores = meta_judge(case, scores_a, scores_b)
        resolution = "meta_judge"
    else:
        final_scores = average_scores(scores_a, scores_b)
        resolution = "averaged"

    return {
        **case,
        "final_scores": final_scores,
        "judge_a_scores": scores_a,
        "judge_b_scores": scores_b,
        "resolution": resolution,
    }


def run_all(input_dir: str = "data/inputs", output_path: str = "data/outputs/eval_report.json"):
    ## Main entry point: evaluate all cases in input directory and write results.
    ## 
    ## Process:
    ##   1. Scan input_dir for *.json files
    ##   2. Load all cases using load_input_cases()
    ##   3. Evaluate each case using evaluate_case()
    ##   4. Collect results into array
    ##   5. Write JSON report to output_path
    ## 
    ## Args: input_dir (default: "data/inputs"), output_path (default: "data/outputs/eval_report.json")
    ## Output file includes all cases with scores, flags, and resolution method.
    cases = []
    for f in Path(input_dir).glob("*.json"):
        loaded_cases = load_input_cases(f)
        for case in loaded_cases:
            cases.append((case, f.name))

    print(f"Found {len(cases)} cases to evaluate.\n")
    results = [evaluate_case(case, source=source) for case, source in cases]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    print(f"\n✓ Report written to {output_path}")
    return results


if __name__ == "__main__":
    run_all()