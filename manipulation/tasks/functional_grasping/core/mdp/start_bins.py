"""Physics cells of the held-up near starts (FR3 arm start table v8; user 12-18,
logs/analysis/start_choice_design_20261218/DESIGN.md).

A held-up near start (``lift_m`` > 0) stores one feed-forward ladder rung per physics cell (arm start table
``feedforward_rung``); an environment draws held-up starts only where its own cell has a rung. The cells:

- mass: the environment's object mass as its place u in its object's range, the quantile of the mass under the
  training's mass distribution (core/scene/object_density.place_of_mass: (m - m_lo) / (m_hi - m_lo) for the volume
  rule's uniform draw, ln(m / m_lo) / ln(m_hi / m_lo) for the prop-mass sets' log-uniform draw, 12-20) - the startup
  draw's own place - in MASS_BINS equal-probability bins. Under either draw u is uniform, so the equal-probability bins
  are equal in u: inner edges MASS_EDGES_U;
- friction: the environment's hand-object friction scalar g, the smallest factor by which its randomization scales the
  friction of a pair in G_PAIRS (each pair's factor is the pair-friction kernel's material-weighted mean
  (m_a f_a + m_b f_b) / (m_a + m_b) of the classes' factors, physics/newton/pair_friction.py), in FRICTION_BINS bins:
  inner edges FRICTION_EDGES_G (14.8 %, 29.6 % and 55.6 % of the training's environments). The table factor is not
  part of g;
- bin = mass_bin x FRICTION_BINS + friction_bin (mass-major); a value's bin is the number of inner edges at or below
  it (floor: every bin closed at its left end). An environment's cell is a constant of its startup draws.

The offline filter (newton_producers/near_start_filter.py) holds every held-up candidate at one point per cell, its
middle (user 12-18: no worst corners, rare and unrealistic extremes; ``test_points``): the median mass place of the
cell's mass bin (MASS_MEDIANS_U) and the median g of its friction bin under the training's randomization
(FRICTION_MEDIANS_G, ``friction_bin_medians``) - the pad, shell and object factors all at that g, so every pair of g is
at it - the table factor at the median of its range, the arm (a class without a randomized surface) 1. A cell's rung
is the smallest rung stable at its point.
"""

from __future__ import annotations

import numpy as np
import torch

from manipulation.physics.newton.contact_materials import SurfaceClass

MASS_EDGES_U: tuple[float, ...] = (1.0 / 3.0, 2.0 / 3.0)
FRICTION_EDGES_G: tuple[float, ...] = (0.75, 1.0)
MASS_BINS = len(MASS_EDGES_U) + 1
FRICTION_BINS = len(FRICTION_EDGES_G) + 1
START_BINS = MASS_BINS * FRICTION_BINS
# The cells' middles: the median mass place of each mass bin (u uniform: the bin's centre) and the median g of each
# friction bin under the training's randomization (friction_bin_medians for PairFrictionCfg's materials and
# TRAINING_FRICTION_RANGES, to 4 decimals; a Monte Carlo of 4e6 draws agrees within 1.2e-4).
MASS_MEDIANS_U: tuple[float, ...] = (1.0 / 6.0, 0.5, 5.0 / 6.0)
FRICTION_MEDIANS_G: tuple[float, ...] = (0.6724, 0.88, 1.2227)
# The hand-object pairs whose smallest randomization factor is g.
G_PAIRS: tuple[tuple[SurfaceClass, SurfaceClass], ...] = (
    (SurfaceClass.PAD, SurfaceClass.OBJECT), (SurfaceClass.SKIN, SurfaceClass.OBJECT),
    (SurfaceClass.METAL, SurfaceClass.OBJECT))
# A feed-forward rung of a cell where the start is not usable.
NO_RUNG = 255
# The held feed-forward scales a rung indexes (user 12-18: 0 to 3 in steps of 0.25, plus 0.125 and 0.375; float32 as
# held): the filter's default ladder, recorded in the table (``feedforward_ladder``).
FEEDFORWARD_LADDER: tuple[float, ...] = (0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75,
                                         3.0)


def _class_names(pairs) -> list[list[str]]:
    return [[SurfaceClass(a).name.lower(), SurfaceClass(b).name.lower()] for a, b in pairs]


def _g_surfaces(class_surface: dict) -> tuple[set, str]:
    """g's hand surfaces and its partner surface (every pair of G_PAIRS shares its second class's surface)."""
    used = {c for pair in G_PAIRS for c in pair}
    if any(class_surface[c] is None for c in used):
        raise ValueError("Every class of g's pairs needs a randomized surface.")
    partner = {class_surface[b] for _, b in G_PAIRS}
    if len(partner) != 1:
        raise ValueError("g's pairs must share their partner surface.")
    return {class_surface[a] for a, _ in G_PAIRS}, partner.pop()


def friction_bin_medians(class_mu: dict, friction_ranges: dict, class_surface: dict, points: int = 400001
                         ) -> tuple[float, ...]:
    """The median g of each friction bin under the randomization (every surface's factor uniform in its range,
    independently): g >= x exactly when, for each hand surface, its factor clears the largest threshold
    (x (m_a + m_b) - m_b f_b) / m_a of its pairs; given the partner factor f_b the hand surfaces are independent, so
    P(g >= x) is the mean over f_b (midpoint rule, ``points`` nodes) of the product of their uniform tails. Each bin's
    median by bisection on the CDF (the top bin up to the largest factor)."""
    hands, partner = _g_surfaces(class_surface)
    b_lo, b_hi = friction_ranges[partner]
    f_b = b_lo + (b_hi - b_lo) * (np.arange(points) + 0.5) / points
    m_b = float(class_mu[G_PAIRS[0][1]])

    def cdf(x):
        tail = np.ones(points)
        for surface in sorted(hands):
            lo, hi = friction_ranges[surface]
            threshold = np.max([(x * (float(class_mu[a]) + m_b) - m_b * f_b) / float(class_mu[a])
                                for a, _ in G_PAIRS if class_surface[a] == surface], axis=0)
            tail = tail * np.clip((hi - threshold) / (hi - lo), 0.0, 1.0)
        return 1.0 - float(tail.mean())

    top = max(friction_ranges[s][1] for s in hands | {partner})
    bottom = min(friction_ranges[s][0] for s in hands | {partner})
    edges = (bottom,) + tuple(FRICTION_EDGES_G) + (top,)
    medians = []
    for a, b in zip(edges[:-1], edges[1:]):
        target, lo, hi = 0.5 * (cdf(a) + cdf(b)), a, b
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if cdf(mid) < target else (lo, mid)
        medians.append(0.5 * (lo + hi))
    return tuple(medians)


def start_bins_metadata(class_mu: dict, mass_range: dict, friction_ranges: dict, class_surface: dict) -> dict:
    """The arm start table's ``start_bins`` record (module docstring) for the randomization it was filtered with:
    ``class_mu`` {SurfaceClass: material value} (PairFrictionCfg.class_mu), ``mass_range`` the object mass model
    (object_density_contract, or the record object_density.mass_model_record keeps of it: its distribution and the
    entries that fix its ranges), ``friction_ranges`` {surface: (low, high)} (TRAINING_FRICTION_RANGES) and
    ``class_surface`` {SurfaceClass: surface or None} (CLASS_SURFACE). The mass place is the distribution's
    (object_density.MASS_PLACE_RULES); refused for an unknown distribution."""
    from ..scene.object_density import MASS_PLACE_RULES, mass_model_record

    record = mass_model_record(mass_range)
    used = {c for pair in G_PAIRS for c in pair}
    u, factors = test_points(friction_ranges, class_surface)
    return {"count": START_BINS, "order": "mass_major", "mass_bins": MASS_BINS, "friction_bins": FRICTION_BINS,
            "mass_edges_u": [float(e) for e in MASS_EDGES_U], "friction_edges_g": [float(e) for e in FRICTION_EDGES_G],
            "rounding": "floor_left_closed",
            "mass_u": MASS_PLACE_RULES[record["distribution"]],
            "mass_range": record,
            "friction_ranges": {s: [float(v) for v in r] for s, r in sorted(friction_ranges.items())},
            "g": {"rule": "min_over_pairs_of_material_weighted_mean_factor", "pairs": _class_names(G_PAIRS),
                  "materials": {SurfaceClass(c).name.lower(): float(class_mu[SurfaceClass(c)]) for c in sorted(used)},
                  "class_surface": {SurfaceClass(c).name.lower(): class_surface[SurfaceClass(c)] for c in sorted(used)}},
            "test_points": {"rule": "one_per_cell_the_median_mass_place_of_its_mass_bin_and_the_median_g_of_its_"
                                    "friction_bin_the_g_surfaces_at_that_g_the_others_at_their_range_median",
                            "mass_u": [float(v) for v in u],
                            "surface_factors": [{s: float(f[s]) for s in sorted(f)} for f in factors],
                            "unrandomized_classes": 1.0}}


def start_bin_spec(metadata: dict, class_mu: dict, mass_range: dict, friction_ranges: dict,
                   class_surface: dict) -> dict:
    """The arm start table's ``start_bins`` record checked against the running randomization (the arguments as
    start_bins_metadata takes them, read from the environment's configuration by the caller; ``friction_ranges`` keyed
    by exactly core/scene/friction.SURFACES): refused unless every entry equals the record this code writes for it.
    Returns the bin edges and g's pairs (their factors' columns in SURFACES order) for native_start_bins."""
    from ..scene.friction import SURFACES

    if set(friction_ranges) != set(SURFACES):
        raise ValueError(f"The friction ranges must name exactly the surfaces {SURFACES}.")
    current = start_bins_metadata(class_mu, mass_range, friction_ranges, class_surface)
    record = metadata.get("start_bins")
    if record != current:
        differ = sorted(k for k in current if not isinstance(record, dict) or record.get(k) != current[k])
        raise ValueError(f"The arm start table's physics cells differ from the running randomization ({differ}): "
                         "regenerate the table for this randomization.")
    return {"mass_edges_u": tuple(record["mass_edges_u"]), "friction_edges_g": tuple(record["friction_edges_g"]),
            "pairs": [(float(class_mu[a]), SURFACES.index(class_surface[a]), float(class_mu[b]),
                       SURFACES.index(class_surface[b])) for a, b in G_PAIRS]}


def friction_scalar(surface_factors: torch.Tensor, spec: dict) -> torch.Tensor:
    """(N,) g of (N, surfaces) friction factors (columns in core/scene/friction.SURFACES order): the smallest
    material-weighted mean factor over g's pairs."""
    g = None
    for m_a, s_a, m_b, s_b in spec["pairs"]:  # the fixed pair list
        pair = (m_a * surface_factors[:, s_a] + m_b * surface_factors[:, s_b]) / (m_a + m_b)
        g = pair if g is None else torch.minimum(g, pair)
    return g


def native_start_bins(mass_u: torch.Tensor, surface_factors: torch.Tensor, spec: dict) -> torch.Tensor:
    """(N,) int64 each environment's physics cell from its mass place u (N,) and friction factors (N, surfaces)
    (module docstring; tensor operations only, no host read)."""
    mass_edges = torch.tensor(spec["mass_edges_u"], dtype=mass_u.dtype, device=mass_u.device)
    g = friction_scalar(surface_factors, spec)
    friction_edges = torch.tensor(spec["friction_edges_g"], dtype=g.dtype, device=g.device)
    mass_bin = (mass_u[:, None] >= mass_edges[None]).sum(-1)
    friction_bin = (g[:, None] >= friction_edges[None]).sum(-1)
    return (mass_bin * FRICTION_BINS + friction_bin).to(torch.int64)


def test_points(friction_ranges: dict, class_surface: dict) -> tuple[list[float], list[dict]]:
    """The cells' test points in bin order (module docstring): their mass places u and their surface factors
    {surface: factor}."""
    hands, partner = _g_surfaces(class_surface)
    u, factors = [], []
    for m in range(MASS_BINS):
        for f in range(FRICTION_BINS):
            u.append(MASS_MEDIANS_U[m])
            g = FRICTION_MEDIANS_G[f]
            factors.append({s: (g if s in hands | {partner} else 0.5 * (r[0] + r[1]))
                            for s, r in friction_ranges.items()})
    return u, factors


__all__ = ["FEEDFORWARD_LADDER", "FRICTION_BINS", "FRICTION_EDGES_G", "FRICTION_MEDIANS_G", "G_PAIRS", "MASS_BINS",
           "MASS_EDGES_U", "MASS_MEDIANS_U", "NO_RUNG", "START_BINS", "friction_bin_medians", "friction_scalar",
           "native_start_bins", "start_bin_spec", "start_bins_metadata", "test_points"]
