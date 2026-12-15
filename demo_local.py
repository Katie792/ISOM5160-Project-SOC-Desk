"""V6 demo and shared inference for app.py. No automatic fallback to results/."""
# Start here for the app. One alert goes to two independent tasks.
# P1 names the incident and asset. P2 suggests response categories.
import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
from p1_pipeline import build, selected
from p2_pipeline import build_pipeline, THRESHOLD
from encoder import CHOICE, prefix
from asset_review import POLICY, decide

ROOT = Path(__file__).resolve().parent
# Read the P1 run made on this computer. The older demo uses results/ instead.
LOCAL = ROOT / "local_results"
EXAMPLE = "A compromised account was used to access a database server without authorization."
LIMIT = 128

def plan():
    """Use the V6 validation rule, including epoch 0 when it wins."""
    # 1. Look up the best validation round for each P1 task.
    picked = {}
    for task, model in CHOICE.items():
        if not (LOCAL / f"{task}_epochs.csv").is_file():
            raise FileNotFoundError(f"Missing {task} log. Complete python run.py train first.")
        epoch = selected(task, LOCAL)
        # Epoch 0 uses the frozen encoder. Later rounds update its last layer.
        stage = "tuned" if epoch else "base"
        path = LOCAL / f"{task}_{stage}.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name} in local_results.")
        # Check the saved task and round before loading any weights.
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        if (meta.get("task"), meta.get("epoch"), meta.get("model")) != (task, str(epoch), model):
            raise ValueError(f"{task} weights do not match the selected epoch. Check training.")
        picked[task] = (epoch, path)
    return picked

def version():
    """A short file identifier makes the demo and app easy to compare."""
    # 2. Print short file IDs so we can compare the terminal and the app.
    # The order is incident, asset, then response.
    files = [p for _, p in plan().values()] + [ROOT / "p2" / "best.safetensors"]
    return tuple(hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in files)

def models():
    plan()
    # Same models as V6. Only the P1 checkpoint directory changes.
    # 3. Load two P1 classifiers and the fixed P2 model. No training happens here.
    classifiers = {task: build(task, folder=LOCAL) for task in CHOICE}
    return classifiers, build_pipeline()

def clean(text):
    # Reject blank or very long input before running a model.
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a short English description.")
    if len(text.strip()) > 2000:
        raise ValueError("Please shorten the description to 2,000 characters or less.")
    return text.strip()

def analyze(text, pipes):
    # 4. Pass one English alert to all three models.
    text = clean(text)
    classifiers, response = pipes
    output = {}
    clipped = []
    # Each P1 classifier picks one label. Keep the model name and round too.
    for task, pipe in classifiers.items():
        # Count tokens before cutting the text. A token can be part of a word.
        tokens = pipe.tokenizer(prefix(pipe.key, text), truncation=False, verbose=False)
        if len(tokens["input_ids"]) > LIMIT:
            clipped.append(task)
        result = pipe(text)
        output[task] = dict(result, model=pipe.key, epoch=pipe.epoch)
    # Keep MiniLM's original label and scores. Only the asset decision can change.
    asset = output["asset_type"]
    raw = asset["label"]
    final, reason = decide(text, raw, "asset_type" in clipped)
    asset.update(label=final, raw_label=raw, decision=reason, policy=POLICY)
    # P2 reads the same text. It never receives the P1 predictions.
    if len(response.tokenizer(text, truncation=False, verbose=False)["input_ids"]) > LIMIT:
        clipped.append("response")
    # Several responses can apply. Keep the full scores for the analyst.
    output["response"] = response(text)
    output["truncated"] = clipped
    return output

# 5. Only the terminal runs this block. The web app calls analyze() above.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Use local P1 and fixed V5.1 P2.")
    parser.add_argument("description", nargs="?", default=EXAMPLE)
    args = parser.parse_args()
    try:
        text = clean(args.description)
        print("Input:", text)
        print("P1 local_results | P2 p2/best.safetensors | IDs:", *version(), flush=True)
        result = analyze(text, models())
        # Print one record with both tasks. A score does not measure test accuracy.
        print(json.dumps(result, indent=2))
        if result["truncated"]:
            print("128-token limit reached. Shorten this report and review again.")
        print("Scores are uncalibrated. Analyst review required. No automatic action.")
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Could not analyze: {exc}\n")
