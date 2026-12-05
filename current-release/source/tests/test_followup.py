"""Evidence-preserving follow-up, display-only rarity and gate-weight contracts."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'source/scripts'))
from common import read, sha
from audit_followup import gate_profile


def test_small_heterogeneous_gates_do_not_become_uniform():
    a = gate_profile([0, 0], [.001, .009], 2)
    b = gate_profile([0, 0], [.01, .09], 2)
    assert a['tvd_median'] == b['tvd_median'] == pytest.approx(.4)
    assert a['ess_fraction_median'] == pytest.approx(1 / (2 * (.1**2 + .9**2)))
    assert a['isolated_nodes'] == 1 and a['zero_mass_nodes'] == 0


def test_uniform_multiset_weights_and_zero_mass_are_counted():
    a = gate_profile([0, 0, 0, 1], [.1, .1, .1, 0], 3)
    assert a['tvd_median'] == pytest.approx(0)
    assert a['ess_fraction_median'] == pytest.approx(1)
    assert a['defined_nodes'] == a['zero_mass_nodes'] == a['isolated_nodes'] == 1


def test_recovered_analysis_functions_are_identical_to_the_retained_runner():
    import ast
    from recover_followup_runners import remove_extension
    current = ROOT / 'source/scripts/run_followup.py'
    text = current.read_text()
    recipes = [(['transfer'], remove_extension(text, 'whole'))]
    recipes.append((['scale', 'rescore', 'nulls'], remove_extension(recipes[0][1], 'transfer')))
    current_functions = {node.name: ast.dump(node, include_attributes=False)
                         for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)}
    for modes, recovered in recipes:
        expected = read(ROOT / f'results/followup-20261010/run-{modes[0]}.json')['script_sha256']
        path = ROOT / 'source/provenance/followup-runners' / expected / 'run_followup.py'
        assert sha(path) == expected and path.read_text() == recovered
        for node in ast.parse(recovered).body:
            if isinstance(node, ast.FunctionDef) and node.name != 'main':
                assert ast.dump(node, include_attributes=False) == current_functions[node.name]


def test_saved_gate_diagnostic_is_bound_to_all_original_predictions():
    path = ROOT / 'results/followup-20261010'
    receipt = read(path / 'run-gate-weights-20261011.json')
    producer = read(ROOT / 'qa/followup_evidence_audit.json')['gate_diagnostic_producer']
    assert receipt['script_sha256'] == producer['sha256'] == sha(ROOT / producer['path'])
    assert producer['original_receipt_preserved']
    assert receipt['frozen_run_lock_sha256'] == sha(ROOT / 'results/run-lock.json')
    assert len(receipt['prediction_sha256']) == 39
    for filename, expected in receipt['prediction_sha256'].items():
        assert sha(ROOT / filename) == expected
    table = pd.read_csv(path / 'gate_weight_diagnostics-20261011.csv')
    assert len(table) == 39 and not table.duplicated(['object', 'seed']).any()
    assert not table[['isolated_nodes', 'zero_mass_nodes']].to_numpy().any()
    assert table.tvd_median.between(0, 1).all() and table.ess_fraction_median.between(0, 1).all()


