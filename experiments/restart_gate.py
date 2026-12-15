"""Inputs available at the first-pass boundary, before seeing a restart or replay."""
import math


def features(cost, first, cem_best, adam_initial, best, center, neighborhood):
    def ratio(a, b):
        return math.log(max(a, 1e-12) / max(b, 1e-12))
    return (ratio(cost, first), ratio(cost, cem_best), ratio(cost, adam_initial),
            ratio(center, best), ratio(neighborhood, best))


def score(gate, values):
    return gate["intercept"] + sum(w * v for w, v in zip(gate["weights"], values))
