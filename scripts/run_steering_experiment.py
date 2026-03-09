"""Extract steering vectors and evaluate on test datasets."""

from pathlib import Path
import json
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from arcadia_interview_steering.steering import extract_steering_vector, get_activations, load_dataset


def load_texts(path: str) -> list[str]:
    with open(path) as f:
        return [json.loads(line)["text"] for line in f]


def main():
    model_name = "Qwen/Qwen3-0.6B"
    layer = 12

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).cuda()
    model.eval()

    print("Extracting steering vectors from train data...")
    train_data = load_dataset("datasets/caps_dataset.jsonl")

    sv1 = extract_steering_vector(model, tokenizer, train_data, layer)
    sv2 = extract_steering_vector(model, tokenizer, train_data, layer, existing_vectors=[sv1])

    print("Evaluating on test datasets...")
    test_dir = Path("datasets/test")
    test_groups = sorted([d for d in test_dir.iterdir() if d.is_dir()])

    results = {}
    for group_dir in test_groups:
        lower_texts = load_texts(group_dir / "lowercase.jsonl")
        upper_texts = load_texts(group_dir / "uppercase.jsonl")

        lower_act = get_activations(model, tokenizer, lower_texts, layer).float()
        upper_act = get_activations(model, tokenizer, upper_texts, layer).float()

        proj1_diff = (upper_act @ sv1).mean().item() - (lower_act @ sv1).mean().item()
        proj2_diff = (upper_act @ sv2).mean().item() - (lower_act @ sv2).mean().item()
        results[group_dir.name] = [proj1_diff, proj2_diff]

    print("Plotting results...")
    names = list(results.keys())
    x = range(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([i - w/2 for i in x], [results[n][0] for n in names], w, label="SV1", color="steelblue")
    ax.bar([i + w/2 for i in x], [results[n][1] for n in names], w, label="SV2", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Projection Difference (uppercase - lowercase)")
    ax.set_title("Steering Vector Response by Test Group")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.legend()
    plt.tight_layout()

    Path("scratch").mkdir(exist_ok=True)
    plt.savefig("scratch/steering_evaluation.png", dpi=150)
    print("Saved to scratch/steering_evaluation.png")


if __name__ == "__main__":
    main()
