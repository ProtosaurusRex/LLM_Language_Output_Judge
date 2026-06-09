## judge_agent.py
## Linguistic quality evaluation agent for medical dialogues
## 
## This module handles communication with local LLM models (via Ollama) to evaluate
## the linguistic quality (naturalness, register consistency, fluency, etc.) of medical
## dialogues in multiple languages (Vietnamese, Malay, Burmese, Khmer, English).
## 
## Key responsibilities:
## - Load and manage judge rubric/prompt template
## - Build evaluation prompts from dialogue cases
## - Call local Ollama endpoints (llama3, mistral)
## - Parse and validate JSON responses from LLMs
## - Load input cases in various JSON formats

import requests
import json
import re
import ast
from pathlib import Path

## Ollama API endpoint (expects ollama to be running locally on port 11434)
OLLAMA_URL = "http://localhost:11434/api/generate"
PROMPT_PATH = Path("prompts/judge_prompt.txt")

## Map language codes to human-readable names for the judge prompt
LANGUAGE_NAMES = {
    "vi": "Vietnamese",
    "ms": "Malay / Singlish",
    "my": "Burmese (Myanmar)",
    "km": "Khmer (Cambodian)",  
    "en": "English",
}


def load_prompt_template() -> str:
    ## Load the judge rubric (prompt template) from prompts/judge_prompt.txt.
    ## Supports hot-reload: changes to the prompt file will take effect on next call.
    return PROMPT_PATH.read_text(encoding="utf-8")


def build_prompt(case: dict, template: str) -> str:
    ## Substitute case-specific data (language, dialogue, SOAP note) into the prompt template.
    ## Returns a fully-formed prompt ready to send to an LLM.
    lang_code = case.get("language", "en")
    lang_name = LANGUAGE_NAMES.get(lang_code, lang_code)
    return (
        template
        .replace("{language}", lang_name)
        .replace("{dialogue}", case.get("dialogue", ""))
        .replace("{soap_note}", case.get("soap_note", ""))
    )


def call_ollama(prompt: str, model: str = "llama3") -> str:
    ## Send a prompt to a local Ollama instance and get the model's response.
    ## Args: prompt (str), model name (default: "llama3", can also be "mistral")
    ## Returns: raw text response from the model
    ## Note: temperature is set to 0.0 for deterministic evaluation.
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 2048,
        },
    }
    response = requests.post(
        "http://localhost:11434/api/chat",  # changed from /api/generate
        json=payload,
        timeout=300
    )
    response.raise_for_status()
    return response.json()["message"]["content"]  # different response structure



def extract_json(raw: str) -> dict:
    ## Parse JSON from LLM output with multiple fallback strategies.
    ## Priority 1: Look for explicit START JSON ... END JSON delimiters
    ## Priority 2: Extract JSON after </reasoning> tag
    ## Priority 3: Find the last balanced JSON object {...}
    ## Handles malformed JSON, missing colons, N/A values, etc.
    ## Raises ValueError if no valid JSON can be found.
    # First priority: look for START JSON ... END JSON delimiters
    if "START JSON" in raw and "END JSON" in raw:
        start_idx = raw.find("START JSON")
        end_idx = raw.find("END JSON")
        if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
            json_text = raw[start_idx + len("START JSON"):end_idx].strip()
            try:
                return json.loads(json_text)
            except json.JSONDecodeError:
                pass

    # Fallback: try to find JSON after </reasoning>
    if "</reasoning>" in raw:
        raw = raw.split("</reasoning>", 1)[1].strip()

    # Strip markdown fences
    raw = re.sub(r"```(?:json)?|```", "", raw).strip()

    # Fix N/A → null
    raw = re.sub(r':\s*N/A', ': null', raw)
    raw = re.sub(r":\s*,", ": null,", raw)
    raw = re.sub(r":\s*}", ": null}", raw)
    raw = re.sub(r':\s*["\']?[Nn]/[Aa]["\']?', ': null', raw)

    def try_parse(text: str):
        text = text.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None

    parsed = try_parse(raw)
    if parsed is not None:
        return parsed

    # Fall back to finding the last balanced JSON object
    stack = []
    candidate = None
    start = None
    for idx, ch in enumerate(raw):
        if ch in "[{":
            if not stack:
                start = idx
            stack.append(ch)
        elif ch in "]}":
            if stack:
                opener = stack[-1]
                if (opener == "{" and ch == "}") or (opener == "[" and ch == "]"):
                    stack.pop()
                    if not stack and start is not None:
                        candidate = raw[start:idx+1]
                else:
                    stack = []
                    start = None
            else:
                start = None

    if candidate:
        parsed = try_parse(candidate)
        if parsed is not None:
            return parsed

    raise ValueError(f"Could not extract JSON from model output:\n{raw[:500]}")

def judge_case(case: dict, model: str = "llama3") -> dict:
    ## Evaluate a single medical dialogue case using a specified LLM model.
    ## 
    ## Input case dict must contain: "dialogue", "language", "soap_note"
    ## Output includes: original case fields + "scores" + "judge_model" + "raw_response"
    ## 
    ## Scoring dimensions:
    ##   - naturalness (1-5): sounds like real conversation
    ##   - code_switching_quality (1-5 or null): English term integration
    ##   - register_consistency (1-5): doctor/patient register stability
    ##   - spoken_fluency (1-5): sounds natural when read aloud
    ##   - lexical_appropriateness (1-5): vocabulary matches speaker role
    ##   - flags: list of detected linguistic issues
    ##   - brief_rationale: one-sentence summary
    template = load_prompt_template()
    prompt   = build_prompt(case, template)
    raw      = call_ollama(prompt, model=model)
    scores   = extract_json(raw)

    return {
        **case,
        "scores": scores,
        "judge_model": model,
        "raw_response": raw,
    }


def load_input_cases(input_file: Path) -> list[dict]:
    ## Load medical dialogue cases from a JSON file.
    ## Supports three formats:
    ##   1. Single case dict with keys: case_id, language, dialogue, soap_note
    ##   2. Array of case dicts (each with same keys as format 1)
    ##   3. Array of dialogue turns [{"speaker": "", "text": ""}, ...]
    ##      (auto-converted to case dict with case_id=filename, language=vi)
    data = json.loads(input_file.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return [data]

    if isinstance(data, list):
        if not data:
            return []

        if all(isinstance(item, dict) for item in data):
            if any(key in data[0] for key in ("dialogue", "soap_note", "language", "case_id")):
                return data

            if all("speaker" in item and "text" in item for item in data):
                dialogue = "\n".join(
                    f"{item['speaker'].capitalize()}: {item['text']}" for item in data
                )
                return [{
                    "case_id": input_file.stem,
                    "language": "vi",
                    "dialogue": dialogue,
                    "soap_note": "",
                }]

    raise ValueError(f"Unsupported JSON structure in {input_file}")


# ── Run judge on all JSON inputs in app/data/inputs ─────────────────────────────────
if __name__ == "__main__":
    script_root = Path(__file__).resolve().parent
    inputs_dir = script_root / "data" / "inputs"

    if not inputs_dir.exists():
        raise SystemExit(f"Input directory not found: {inputs_dir}")

    json_files = sorted(
        [path for path in inputs_dir.iterdir() if path.is_file() and path.suffix.lower() == ".json"]
    )
    if not json_files:
        raise SystemExit(f"No JSON input files found in: {inputs_dir}")


    for input_file in json_files:
        cases = load_input_cases(input_file)
        print(f"──── {input_file.name} ({len(cases)} case{'s' if len(cases) != 1 else ''}) ────")

        for case in cases:
            result = judge_case(case)
            case_id = case.get("case_id", "<unknown>")
            language = case.get("language", "<unknown>")
            judge_model = result.get("judge_model", "<unknown>")

            print(f"Case ID : {case_id}")
            print(f"Language: {language}")
            print(f"Model   : {judge_model}")
            print("Scores:")
            print(json.dumps(result["scores"], indent=2, ensure_ascii=False))
            print()
