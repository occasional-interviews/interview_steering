"""Core logic for extracting steering vectors from model activations."""

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_dataset(path: str) -> list[dict]:
    """Load a JSONL dataset with text and label fields."""
    samples = []
    with open(path) as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def get_activations(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts: list[str],
    layer: int,
) -> torch.Tensor:
    """Extract mean-pooled activations at a specific layer for a list of texts."""
    activations = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.cuda() for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)

        hidden = outputs.hidden_states[layer]
        mean_activation = hidden.mean(dim=1).squeeze(0)
        activations.append(mean_activation)

    return torch.stack(activations)


def project_to_orthogonal_subspace(
    activations: torch.Tensor,
    existing_vectors: list[torch.Tensor],
) -> torch.Tensor:
    """Project activations to the subspace orthogonal to existing steering vectors."""
    activations = activations.float()
    for v in existing_vectors:
        v = v.to(activations.device).float()
        v = v / v.norm()
        dots = activations @ v
        activations = activations - dots.unsqueeze(1) * v.unsqueeze(0)
    return activations


def extract_steering_vector(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    dataset: list[dict],
    layer: int,
    existing_vectors: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Extract a steering vector for a binary classification task."""
    if existing_vectors is None:
        existing_vectors = []

    texts_0 = [s["text"] for s in dataset if s["label"] == 0]
    texts_1 = [s["text"] for s in dataset if s["label"] == 1]

    print(f"  Processing {len(texts_0)} negative samples...")
    activations_0 = get_activations(model, tokenizer, texts_0, layer).float()

    print(f"  Processing {len(texts_1)} positive samples...")
    activations_1 = get_activations(model, tokenizer, texts_1, layer).float()

    if existing_vectors:
        print(f"  Projecting to subspace orthogonal to {len(existing_vectors)} existing vectors...")
        activations_0 = project_to_orthogonal_subspace(activations_0, existing_vectors)
        activations_1 = project_to_orthogonal_subspace(activations_1, existing_vectors)

    mean_0 = activations_0.mean(dim=0)
    mean_1 = activations_1.mean(dim=0)
    steering_vector = mean_1 - mean_0

    steering_vector = steering_vector / steering_vector.norm()
    return steering_vector
