"""LIBERO-PRO _task suites: the instruction comes from the perturbed BDDL (research 423)."""
import pytest

E = pytest.importorskip("policy.libero.eval")


def test_bddl_language(tmp_path):
    p = tmp_path / "x.bddl"
    p.write_text("(define (problem p)\n  (:domain robosuite)\n  (:language open the bottom   drawer of the cabinet)\n"
                 "  (:goal (And (Open wooden_cabinet_1_bottom_region))))\n")
    assert E.bddl_language(p) == "open the bottom drawer of the cabinet"


def test_bddl_language_missing(tmp_path):
    p = tmp_path / "y.bddl"
    p.write_text("(define (problem p))")
    with pytest.raises(ValueError):
        E.bddl_language(p)
