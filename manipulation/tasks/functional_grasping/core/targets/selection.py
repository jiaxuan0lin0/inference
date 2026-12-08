"""Explicit target arguments shared by simulation tools."""
from __future__ import annotations

from .target_set import load, normalize_labels


def parse_labels(text):
    try:
        return normalize_labels([int(piece.strip()) for piece in text.split(",")])
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("Targets must be unique positive int64 labels separated by commas") from error


def add_selection_arguments(parser, *, default):
    parser.add_argument("--target-set", default=default, help="Native TargetSet name or directory.")
    parser.add_argument("--targets", help="Ordered target labels separated by commas; default: all in the set.")


def resolve_selection(args):
    target_set = load(args.target_set)
    selection = target_set.select(target_set.target_ids if args.targets is None else parse_labels(args.targets))
    return target_set, selection
