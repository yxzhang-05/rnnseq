"""Shared training and architecture-specific access to reconstruction states."""

from functools import partial
from itertools import product

import torch
import torch.nn.functional as F

from models import RNN_seq, RNN_token
from train.input import set_seed


def build_model(name, alpha, length, *, d_hidden, nonlinearity, d_latent=None):
    models = {
        "tokenwise_single": partial(RNN_token.RNN, alpha, d_hidden, 1, alpha),
        "final_state_single": partial(RNN_seq.RNN, alpha, d_hidden, length, alpha),
        "tokenwise_ae": partial(
            RNN_token.RNNAutoencoder, alpha, d_hidden, length, d_latent, length,
        ),
        "final_state_autoencoder": partial(
            RNN_seq.RNNAutoencoder, alpha, d_hidden, length, d_latent, length,
        ),
    }
    return models[name](nonlinearity=nonlinearity)


def fit_reconstruction(model, inputs, epochs, lr=1e-3, weight_decay=1e-3):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    targets = inputs.argmax(-1).flatten()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(inputs)[-1]
        F.cross_entropy(logits.flatten(end_dim=1), targets).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    return model.eval()


def metrics(logits, inputs):
    targets = inputs.argmax(-1)
    correct = logits.argmax(-1) == targets
    return {
        "exact": correct.all(dim=0).float().mean().item(),
        "by_position": correct.float().mean(dim=1).tolist(),
        "cross_entropy": F.cross_entropy(logits.flatten(end_dim=1), targets.flatten()).item(),
    }


@torch.no_grad()
def evaluate(model, inputs):
    return metrics(model.eval()(inputs)[-1], inputs)


@torch.no_grad()
def radial_representation(model, inputs):
    """Return the representation used as input to trajectory analysis."""
    outputs = model.eval()(inputs)
    if isinstance(model, RNN_token.RNNAutoencoder):
        return outputs[1].unsqueeze(0)
    if isinstance(model, RNN_seq.RNNAutoencoder):
        return outputs[1][:1]
    return outputs[-2]


def scan_dimensions(configs, grid, seeds, alpha, length, train, test, csv_path,
                    epochs=None, measure=None, lr=1e-3, weight_decay=1e-3):
    """Fit each configuration and save its per-seed metrics as it finishes."""
    import pandas as pd

    dimensions = list(grid)
    combinations = list(product(*grid.values()))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, config in configs.items():
        for values in combinations:
            sizes = dict(zip(dimensions, values))
            for seed in seeds:
                parameters = dict(config, **sizes)
                model_epochs = parameters.pop("epochs")
                set_seed(seed)
                model = build_model(name, alpha, length, **parameters)
                fit_reconstruction(model, train, model_epochs if epochs is None else epochs,
                                   lr=lr, weight_decay=weight_decay)
                row = dict(model=name, seed=seed, **sizes,
                           train_exact=evaluate(model, train)["exact"],
                           test_exact=evaluate(model, test)["exact"])
                if measure is not None:
                    row.update(measure(model))
                rows.append(row)
                pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"{name} {sizes}: test exact = "
                  f"{sum(row['test_exact'] for row in rows[-len(seeds):]) / len(seeds):.1%}",
                  flush=True)
    return pd.DataFrame(rows)


@torch.no_grad()
def capture_states(model, inputs):
    """Capture representations and the remainder of the trained computation."""
    if isinstance(model, RNN_token.RNNAutoencoder):
        encoder, latent = model.encoder(inputs)
        decoder, _ = model.decoder.rnn(model.decoder.repeat_latent(latent))
        return {
            "encoder": (encoder, lambda h: model.decoder(model.encoder.rnn.h2o(h)[-1]), True),
            "latent": (latent.unsqueeze(0), lambda z: model.decoder(z[0]), False),
            "decoder": (decoder, model.decoder.rnn.h2o, False),
        }
    if isinstance(model, RNN_seq.RNNAutoencoder):
        encoder, repeated = model.encoder(inputs)
        decoder, _ = model.decoder(repeated)

        def from_latent(z):
            return model.decoder(z.expand(inputs.shape[0], -1, -1))[1]

        return {
            "encoder": (encoder, lambda h: from_latent(model.encoder.rnn.h2o(h[-1:])), True),
            "latent": (repeated[:1], from_latent, False),
            "decoder": (decoder, partial(final_readout, model.decoder.rnn), False),
        }
    readout = model.h2o if isinstance(model, RNN_token.RNN) else partial(final_readout, model)
    return {"hidden": (model(inputs)[0], readout, True)}


def final_readout(rnn, hidden):
    return rnn.h2o(hidden[-1]).view(-1, rnn.L, rnn.d_output).permute(1, 0, 2)
