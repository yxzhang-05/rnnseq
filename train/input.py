"""Shared structured-sequence generator and reproducible split helpers."""

import itertools
import random
import string

import numpy as np
import torch

from sequences import findStructures, replace_symbols as seq_replace_symbols


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def generate_instances(alpha, L, m, frac_train=0.8):
    alphabet = list(string.ascii_lowercase[:alpha])
    types = sum(findStructures(alphabet, L, m), [])  # flatten
    all_perms = list(itertools.permutations(alphabet, m))

    train_seqs, test_seqs = [], []
    train_labels, test_labels = [], []

    for type_idx in range(len(types)):
        t = types[type_idx]
        all_type_seqs = [seq_replace_symbols(t, perm) for perm in all_perms]

        n = len(all_type_seqs)
        split = int(frac_train * n)
        perm_idx = np.random.permutation(n)
        train_idx = perm_idx[:split]
        test_idx = perm_idx[split:]

        train_type_seqs = [all_type_seqs[i] for i in train_idx]
        test_type_seqs = [all_type_seqs[i] for i in test_idx]

        train_seqs.extend(train_type_seqs)
        test_seqs.extend(test_type_seqs)
        train_labels.extend([type_idx] * len(train_type_seqs))
        test_labels.extend([type_idx] * len(test_type_seqs))

    return (np.array(train_seqs), np.array(test_seqs), np.array(train_labels), np.array(test_labels), types)


def sequences_to_tensor(sequences, alpha):
    letter_to_idx = {l: i for i, l in enumerate(string.ascii_lowercase[:alpha])}
    one_hot = []
    for seq in sequences:
        seq_onehot = []
        for c in seq:
            vec = [0] * alpha
            vec[letter_to_idx[c]] = 1
            seq_onehot.append(vec)
        one_hot.append(seq_onehot)
    one_hot = torch.tensor(one_hot, dtype=torch.float)
    return one_hot.permute(1, 0, 2)
