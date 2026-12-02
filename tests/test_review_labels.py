"""Offline tests for review_labels.py (no model needed)."""

import pytest

import review_labels as rl


def test_iou():
    assert rl.iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert rl.iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    assert rl.iou((0, 0, 2, 1), (1, 0, 3, 1)) == pytest.approx(1 / 3)


def test_match_is_one_to_one_by_best_overlap():
    labels = [(0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)]
    preds = [((0, 0, 0.5, 0.5), 0.9), ((0.02, 0, 0.5, 0.5), 0.8), ((0.9, 0, 1, 0.1), 0.7)]
    pairs, missed, extra = rl.match(labels, preds)
    assert pairs == [(0, 0, 1.0)]
    assert missed == [1]
    assert extra == [1, 2]


def test_assess_flags_each_problem():
    # A perfect match is not flagged.
    assert rl.assess([(0.5, 0.5, 0.2, 0.6)], [((0.4, 0.2, 0.6, 0.8), 0.9)]) == (0, [])

    # Loose label vs. tight prediction -> box mismatch.
    _, issues = rl.assess([(0.5, 0.5, 0.6, 0.9)], [((0.45, 0.2, 0.55, 0.8), 0.9)])
    assert [kind for kind, *_ in issues] == ["box mismatch"]

    # Label with no prediction -> missed; confident unlabelled prediction -> unlabelled?
    _, issues = rl.assess([(0.2, 0.2, 0.1, 0.3)], [((0.7, 0.1, 0.8, 0.9), 0.8)])
    assert sorted(kind for kind, *_ in issues) == ["missed", "unlabelled?"]

    # Weak extra predictions are ignored; on negatives, strong ones are flagged.
    assert rl.assess([], [((0.1, 0.1, 0.2, 0.9), 0.3)]) == (0, [])
    score, issues = rl.assess([], [((0.1, 0.1, 0.2, 0.9), 0.8)], negative=True)
    assert issues[0][0] == "saber in negative?" and score == pytest.approx(1.3)

    # Label-only sanity checks.
    _, issues = rl.assess([(0.5, 0.5, 0.02, 0.05), (0.5, 0.5, 0.99, 0.99)],
                          [((0.49, 0.475, 0.51, 0.525), 0.9), ((0, 0, 1, 1), 0.9)])
    kinds = {kind for kind, *_ in issues}
    assert {"tiny box", "whole-image box"} <= kinds


def test_test_split_needs_explicit_permission(tmp_path, capsys):
    assert rl.main(["--model", "x.pt", "--splits", "val,test", "--custom", str(tmp_path)]) == 1
    assert "biases the test score" in capsys.readouterr().err
