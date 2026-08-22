"""
tests/test_guardrails.py — Unit tests for the two non-generative guardrails.

These tests mock the NLI model so they run without torch/GPU and without
the actual cross-encoder weights downloaded.
"""
from __future__ import annotations

import importlib
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ─────────────────────────────────────────────────────────────────────────────
# Guardrail 1: check_relevance (pure numeric — no mocking needed)
# ─────────────────────────────────────────────────────────────────────────────


from app.guardrails import check_relevance


class TestCheckRelevance:
    def test_above_threshold_passes(self):
        assert check_relevance(0.75, threshold=0.45) is True

    def test_exactly_at_threshold_passes(self):
        assert check_relevance(0.45, threshold=0.45) is True

    def test_below_threshold_fails(self):
        assert check_relevance(0.30, threshold=0.45) is False

    def test_zero_score_fails(self):
        assert check_relevance(0.0, threshold=0.45) is False

    def test_perfect_score_passes(self):
        assert check_relevance(1.0, threshold=0.45) is True

    def test_default_threshold_used_when_none(self, monkeypatch):
        """Uses settings.relevance_threshold when threshold arg is None."""
        from app import config

        monkeypatch.setattr(config.settings, "relevance_threshold", 0.60)
        assert check_relevance(0.55, threshold=None) is False
        assert check_relevance(0.65, threshold=None) is True


# ─────────────────────────────────────────────────────────────────────────────
# Guardrail 2: check_groundedness (mocked NLI model)
# ─────────────────────────────────────────────────────────────────────────────


from app import guardrails


class TestCheckGroundedness:
    """Tests for check_groundedness using a mock NLI model."""

    def _patch_nli(self, entailment_scores: list[float]):
        """Return a context manager that injects a mock NLI model.

        entailment_scores: per-pair entailment probability (index 1 in [contradiction, entailment, neutral]).
        """
        mock_model = MagicMock()
        # Build fake score matrix: [contradiction=0.1, entailment=score, neutral=0.1]
        fake_output = np.array(
            [[0.1, s, 0.1] for s in entailment_scores], dtype=np.float32
        )
        mock_model.predict.return_value = fake_output
        return patch.object(guardrails, "_nli_model", mock_model)

    def test_grounded_when_entailment_above_threshold(self):
        with self._patch_nli([0.85, 0.70, 0.60]):
            is_grounded, score = guardrails.check_groundedness(
                answer="Test answer.",
                passages=["Passage A", "Passage B", "Passage C"],
                threshold=0.50,
            )
        assert is_grounded is True
        assert score == pytest.approx(0.85, abs=1e-4)

    def test_refused_when_entailment_below_threshold(self):
        with self._patch_nli([0.30, 0.20, 0.10]):
            is_grounded, score = guardrails.check_groundedness(
                answer="Hallucinated answer.",
                passages=["Passage A", "Passage B", "Passage C"],
                threshold=0.50,
            )
        assert is_grounded is False
        assert score == pytest.approx(0.30, abs=1e-4)

    def test_exactly_at_threshold_passes(self):
        with self._patch_nli([0.50]):
            is_grounded, score = guardrails.check_groundedness(
                answer="Borderline answer.",
                passages=["Passage A"],
                threshold=0.50,
            )
        assert is_grounded is True

    def test_empty_answer_returns_false(self):
        """Empty answer should be refused without calling the model."""
        mock_model = MagicMock()
        with patch.object(guardrails, "_nli_model", mock_model):
            is_grounded, score = guardrails.check_groundedness(
                answer="",
                passages=["Passage A"],
                threshold=0.50,
            )
        assert is_grounded is False
        assert score == 0.0
        mock_model.predict.assert_not_called()

    def test_empty_passages_returns_false(self):
        mock_model = MagicMock()
        with patch.object(guardrails, "_nli_model", mock_model):
            is_grounded, score = guardrails.check_groundedness(
                answer="Some answer.",
                passages=[],
                threshold=0.50,
            )
        assert is_grounded is False
        mock_model.predict.assert_not_called()

    def test_model_not_loaded_raises(self):
        with patch.object(guardrails, "_nli_model", None):
            with pytest.raises(RuntimeError, match="NLI model not loaded"):
                guardrails.check_groundedness(
                    answer="Some answer.",
                    passages=["Passage"],
                    threshold=0.50,
                )

    def test_only_top_n_passages_evaluated(self):
        """check_groundedness should only pass top_n_passages pairs to the model."""
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.1, 0.9, 0.0]], dtype=np.float32)
        passages = ["P1", "P2", "P3", "P4", "P5"]
        with patch.object(guardrails, "_nli_model", mock_model):
            guardrails.check_groundedness(
                answer="Answer.",
                passages=passages,
                threshold=0.50,
                top_n_passages=1,
            )
        # Only 1 pair should have been passed to predict.
        call_args = mock_model.predict.call_args[0][0]
        assert len(call_args) == 1
        assert call_args[0] == ("P1", "Answer.")
