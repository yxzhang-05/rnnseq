"""Numerical analyses of reconstruction models and their representations."""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from train import training


# Probes and additive fits

def linear_probes(
    train_states, test_states, train_labels, test_labels, alpha, observed_only,
    epochs=400, lr=0.01, seed=42,
):
    """Fit one probe per position and report train and held-out scores."""
    shape = (len(train_states), train_labels.shape[1])
    train_scores, test_scores = np.full(shape, np.nan), np.full(shape, np.nan)
    for t, (train, test) in enumerate(zip(train_states, test_states)):
        positions = t + 1 if observed_only else train_labels.shape[1]
        for k in range(positions):
            torch.manual_seed(seed + 1000 + t * train_labels.shape[1] + k)
            probe = torch.nn.Linear(train.shape[-1], alpha).to(train.device)
            optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
            for _ in range(epochs):
                optimizer.zero_grad()
                F.cross_entropy(probe(train), train_labels[:, k]).backward()
                optimizer.step()
            with torch.no_grad():
                train_scores[t, k] = (probe(train).argmax(-1) == train_labels[:, k]).float().mean().item()
                test_scores[t, k] = (probe(test).argmax(-1) == test_labels[:, k]).float().mean().item()
    return train_scores, test_scores


def fit_position_effects(labels, states, alpha):
    """Use a reference-letter fit and express effects with zero alphabet mean."""
    alphabet = np.eye(alpha)
    depth = labels.shape[1]
    design = np.column_stack([np.ones(len(labels)), alphabet[labels, :-1].reshape(len(labels), -1)])
    weights, _, rank, _ = np.linalg.lstsq(design, states, rcond=None)
    if rank != design.shape[1]:
        raise ValueError(f"Position-token effects are unidentifiable at depth {depth}.")
    effects = np.zeros((depth, alpha, states.shape[-1]))
    effects[:, :-1] = weights[1:].reshape(depth, alpha - 1, states.shape[-1])
    mean = effects.mean(axis=1, keepdims=True)
    return weights[0] + mean.sum(axis=0)[0], effects - mean


def predict_position_effects(labels, intercept, effects):
    positions = np.arange(effects.shape[0])
    return intercept + effects[positions, labels[:, :len(positions)]].sum(axis=1)


def additive_fit(train_states, test_states, train_labels, test_labels, alpha, observed_only):
    """Fit position-token main effects on train only, one state timestep at a time."""
    labels_train, labels_test = train_labels.numpy(), test_labels.numpy()
    scores = []
    predictions = []
    norms = np.full((len(train_states), train_labels.shape[1]), np.nan)

    for t, (train, test) in enumerate(zip(train_states, test_states)):
        depth = t + 1 if observed_only else train_labels.shape[1]
        intercept, effects = fit_position_effects(labels_train[:, :depth], train.numpy(), alpha)
        predicted = predict_position_effects(labels_test, intercept, effects)
        total = np.square(test.numpy() - test.numpy().mean(0)).sum()
        scores.append(float(1 - np.square(test.numpy() - predicted).sum() / total)
                      if total > 0 else None)
        norms[t, :depth] = np.sqrt(np.square(effects).sum(axis=-1).mean(axis=-1))
        predictions.append(torch.as_tensor(predicted, dtype=test.dtype))
    return torch.stack(predictions), scores, norms


@torch.no_grad()
def current_token_baseline(train_states, train_labels, test_labels, alpha):
    """Replace each test state with the train mean for its current token."""
    states = []
    for t, train in enumerate(train_states):
        means = torch.stack([
            train[train_labels[:, t] == token].mean(0) for token in range(alpha)
        ])
        states.append(means[test_labels[:, t]])
    return torch.stack(states)


@torch.no_grad()
def score_additive_readout(readout, states, targets):
    return training.metrics(readout(states), targets)


def direct_sequence_readout(train_state, test_state, train, test):
    """Fit an independent linear readout of all token positions from frozen states."""
    train_state, test_state = train_state.detach().double(), test_state.detach().double()
    mean = train_state.mean(0)
    scale = train_state.std(0).clamp_min(1e-6)
    train_state, test_state = (train_state - mean) / scale, (test_state - mean) / scale
    length, _, alphabet = train.shape
    head = torch.nn.Linear(train_state.shape[-1], length * alphabet, dtype=train_state.dtype,
                           device=train_state.device)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
    optimizer = torch.optim.LBFGS(head.parameters(), max_iter=200, line_search_fn="strong_wolfe")
    targets = train.argmax(-1).T.flatten()

    def objective():
        optimizer.zero_grad()
        loss = F.cross_entropy(head(train_state).reshape(-1, alphabet), targets)
        loss = loss + 1e-5 * head.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(objective)
    with torch.no_grad():
        return {split: training.metrics(head(state).reshape(-1, length, alphabet).transpose(0, 1), inputs)
                for split, state, inputs in (("train", train_state, train), ("test", test_state, test))}


@torch.no_grad()
def single_letter_response(model, inputs):
    """Compare native predictions for held-out pairs that differ at one input position."""
    targets = inputs.argmax(-1).T
    logits = model(inputs)[-1]
    left, right = torch.triu_indices(len(targets), len(targets), offset=1, device=targets.device)
    differs = targets[left] != targets[right]
    length = targets.shape[1]
    response = np.full((length, length), np.nan)
    pair_counts = []
    for position in range(length):
        selected = (differs.sum(1) == 1) & differs[:, position]
        pair_counts.append(int(selected.sum()))
        if not pair_counts[-1]:
            continue
        delta = logits[:, left[selected]] - logits[:, right[selected]]
        delta -= delta.mean(-1, keepdim=True)
        response[:, position] = delta.square().mean((1, 2)).sqrt().cpu().numpy()
    return response, pair_counts


# Representational geometry

def centered_cosine(states):
    centered = states - states.mean(axis=0)
    unit = centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
    return np.clip(unit @ unit.T, -1, 1)


def sequence_order(labels, timestep, order_by):
    """Sort by x_t or lexicographically by x_1,...,x_t; break ties by full sequence."""
    positions = [timestep] if order_by == "current_token" else list(range(timestep + 1))
    positions += [k for k in range(labels.shape[1]) if k not in positions]
    return np.lexsort(tuple(labels[:, k] for k in reversed(positions)))


def prefix_variance(states, labels, max_depth=2):
    """Fraction of pooled variance explained by prefixes within each timestep."""
    h = np.asarray(states)
    labels = np.asarray(labels)
    rows = []
    for t, state in enumerate(h):
        centered = state - state.mean(axis=0)
        total = np.square(centered).sum()
        row = {"step": t + 1, "state_energy": float(total)}
        for depth in range(1, min(t + 1, max_depth) + 1):
            _, groups = np.unique(labels[:, :depth], axis=0, return_inverse=True)
            effect = sum(
                mask.sum() * np.square(centered[mask].mean(axis=0)).sum()
                for mask in (groups == group for group in np.unique(groups))
            )
            row[f"prefix_{depth}"] = float(effect / total) if total > 0 else np.nan
        rows.append(row)
    return rows


def sequence_features(states):
    """One row per sequence, concatenating the time and state axes."""
    return np.asarray(states).transpose(1, 0, 2).reshape(states.shape[1], -1)


def radial_score(points, labels, types):
    """Use the first 3:1 class in generator order as the reference line."""
    labels = np.asarray(labels)
    split = [sorted(str(pattern).count(c) for c in set(str(pattern))) for pattern in types]
    center_index = next((i for i, counts in enumerate(split) if counts == [1, 3]), None)
    names = ("radial", "linearity", "planarity", "alignment")
    missing = dict.fromkeys(names, np.nan)
    if center_index is None:
        return missing
    center = points[labels == center_index]
    if len(center) < 3:
        return missing
    _, singular_values, axes = np.linalg.svd(center - center.mean(axis=0), full_matrices=False)
    variance = singular_values**2
    if variance.sum() <= np.finfo(float).eps:
        return missing
    linearity = variance[0] / variance.sum()
    line = axes[0]
    scale = np.std(points) + 1e-8
    planarity, alignment = [], []
    for label in np.unique(labels):
        if label == center_index:
            continue
        group = points[labels == label]
        if len(group) < 3:
            continue
        values = np.linalg.svd(group - group.mean(axis=0), compute_uv=False)**2
        if values.sum() <= np.finfo(float).eps:
            continue
        planarity.append(values[:2].sum() / values.sum())
        delta = group.mean(axis=0) - center.mean(axis=0)
        alignment.append(np.exp(-np.linalg.norm(delta - (delta @ line) * line) / scale))
    if not planarity:
        return missing
    components = (linearity, np.mean(planarity), np.mean(alignment))
    return dict(zip(names, map(float, (np.mean(components), *components))))


def parent_separation(states, labels):
    """Within each parent prefix, compare sibling and within-child distances."""
    tokens = labels.numpy()
    pair_distances = 1 - centered_cosine(states[-1].numpy())
    rows = []
    for depth in range(1, tokens.shape[1]):
        parents = np.unique(tokens[:, :depth-1], axis=0)
        for parent in parents:
            indices = np.flatnonzero(np.all(tokens[:, :depth-1] == parent, axis=1))
            left, right = np.triu_indices(len(indices), 1)
            left, right = indices[left], indices[right]
            same = tokens[left, depth-1] == tokens[right, depth-1]
            if same.any() and (~same).any():
                within = pair_distances[left[same], right[same]]
                between = pair_distances[left[~same], right[~same]]
                rows.append({"depth": depth, "prefix": "".join(chr(97 + x) for x in parent),
                             "between_minus_within": float(between.mean() - within.mean())})
    return rows


def prefix_similarity(actual, additive, test_labels):
    """Return the mean cosine per common-prefix length and Hamming distance."""
    labels = test_labels.numpy()
    left, right = np.triu_indices(len(labels), 1)
    differing = labels[left] != labels[right]
    hamming = differing.sum(axis=1)
    lcp = differing.argmax(axis=1)
    actual_cosine = centered_cosine(actual[-1].numpy())[left, right]
    additive_cosine = centered_cosine(additive[-1].numpy())[left, right]
    curves = {}
    for distance in np.unique(hamming[hamming > 0]):
        selected = hamming == distance
        depths = np.unique(lcp[selected])
        masks = [selected & (lcp == depth) for depth in depths]
        curves[distance] = (
            depths,
            [actual_cosine[mask].mean() for mask in masks],
            [additive_cosine[mask].mean() for mask in masks],
        )
    return curves


# Shared PCA calculations

def fit_pca(points, n_components=2):
    return PCA(n_components=min(n_components, *points.shape), svd_solver="full").fit(points)


def project_pca(pca, points):
    projected = pca.transform(points)
    if projected.shape[1] == 1:
        projected = np.column_stack([projected[:, 0], np.zeros(len(points))])
    return projected


# Recurrent ablation and position interventions

def recurrent_blocks(model):
    if not hasattr(model, "encoder"):
        return {"hidden": model}
    return {"encoder": model.encoder.rnn, "decoder": model.decoder.rnn}


def remove_recurrence(model, stage, *, freeze=False):
    """Zero recurrent weights and retain the learned bias."""
    layer = recurrent_blocks(model)[stage].h2h
    with torch.no_grad():
        layer.weight.zero_()
    if freeze:
        layer.weight.requires_grad_(False)


def ablation_scores(model, inputs):
    scores = {"Original weights": training.evaluate(model, inputs)}
    stages = list(recurrent_blocks(model))
    conditions = ({"Recurrent weights = 0": stages} if len(stages) == 1 else
                  {f"{stage.capitalize()} weights = 0": [stage] for stage in stages})
    if len(stages) > 1:
        conditions["All recurrent weights = 0"] = stages
    for name, disabled in conditions.items():
        ablated = deepcopy(model)
        for stage in disabled:
            remove_recurrence(ablated, stage)
        scores[name] = training.evaluate(ablated, inputs)
    return scores


def frozen_ablation_scores(name, config, alpha, length, train, test, seed, lr, weight_decay,
                           blocks="all"):
    """Retrain from matched initialization while keeping selected recurrent weights zero."""
    from train import input

    parameters = dict(config)
    epochs = parameters.pop("epochs")
    input.set_seed(seed)
    model = training.build_model(name, alpha, length, **parameters)
    disabled = list(recurrent_blocks(model)) if blocks == "all" else list(blocks)
    for stage in disabled:
        remove_recurrence(model, stage, freeze=True)
    training.fit_reconstruction(model, train, epochs, lr=lr, weight_decay=weight_decay)
    return {"blocks": ", ".join(disabled), "train": training.evaluate(model, train),
            "test": training.evaluate(model, test)}


@torch.no_grad()
def swap_position_effects(train_states, states, train_labels, test_labels, alpha,
                          observed_only, readout):
    """Swap one fitted effect at a time using pairs of observed test sequences."""
    train_tokens, test_tokens = train_labels.numpy(), test_labels.numpy()
    length = test_tokens.shape[1]
    effects = [
        fit_position_effects(train_tokens[:, :t+1] if observed_only else train_tokens,
                             state.numpy(), alpha)[1]
        for t, state in enumerate(train_states)
    ]
    differing = test_tokens[:, None, :] != test_tokens[None, :, :]
    one_change = differing.sum(axis=-1) == 1
    original = readout(states)
    change_rms = np.full((length, length), np.nan)
    edited_accuracy = np.full(length, np.nan)
    counts = []
    for k in range(length):
        source, target = np.where(one_change & differing[:, :, k])
        counts.append(len(source))
        if not len(source):
            continue
        swapped = states[:, source].clone()
        for t, vectors in enumerate(effects):
            if k < len(vectors):
                delta = vectors[k, test_tokens[target, k]] - vectors[k, test_tokens[source, k]]
                swapped[t] += torch.as_tensor(delta, dtype=swapped.dtype)
        logits = readout(swapped)
        delta = logits - original[:, source]
        delta -= delta.mean(dim=-1, keepdim=True)
        change_rms[:, k] = delta.square().mean(dim=(1, 2)).sqrt().numpy()
        edited_accuracy[k] = (logits[k].argmax(-1) == test_labels[target, k]).float().mean().item()
    return change_rms, edited_accuracy, counts
