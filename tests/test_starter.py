"""The quickstart's clean/attacked pair uses the real FL loop."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.runner import (
    build_aggregation_from_cfg,
    build_attack_from_cfg,
    run_experiment,
)


@pytest.mark.parametrize(
    "name",
    sorted(
        path.stem
        for path in (Path(__file__).resolve().parents[1] / "configs" / "attack").glob("*.yaml")
    ),
)
def test_attack_configs_build(name):
    cfg = compose_config([f"attack={name}"])
    assert build_attack_from_cfg(cfg.attack).config.name == name


@pytest.mark.parametrize(
    "name",
    ["fedit_naive", "exact_deltaw", "canonicalized_fedit", "consensus_frame",
     "consensus_frame_magnitude"],
)
def test_aggregation_configs_build(name):
    cfg = compose_config([f"aggregation={name}"])
    assert build_aggregation_from_cfg(cfg.aggregation) is not None


def test_standard_aggregation_does_not_import_optional_geometry():
    root = Path(__file__).resolve().parents[1]
    script = (
        f"import sys; sys.path.insert(0, {str(root / 'src')!r}); "
        "import fedlora_attacks.fl.aggregation; "
        "assert 'fedlora_attacks.fl.aggregation.consensus_frame' not in sys.modules; "
        "assert 'fedlora_attacks.fl.aggregation.canonicalized_fedit' not in sys.modules; "
        "assert 'fedlora_attacks.probes.geometry' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], cwd=root, check=True)


@pytest.mark.smoke
def test_paired_backdoor_uses_same_partition_and_records_asr(tmp_path, monkeypatch):
    def unexpected_diagnostics(*args, **kwargs):
        raise AssertionError("Aggregation diagnostics must be opt-in")

    monkeypatch.setattr("fedlora_attacks.fl.server.deltaw_discrepancy", unexpected_diagnostics)
    attacked = compose_config(
        [
            "experiment=quickstart",
            f"output_dir={tmp_path}",
            "fl.num_rounds=1",
            "fl.local_steps=1",
            "data.num_train=128",
            "data.num_test=32",
        ]
    )
    clean = copy.deepcopy(attacked)
    assert "defense" not in attacked
    clean.attack.attack_start_round = 1

    clean_result = run_experiment(clean, experiment_name="test_pair/clean")
    attack_result = run_experiment(attacked, experiment_name="test_pair/attacked")

    clean_partition = json.loads((Path(clean_result.run_dir) / "partition.json").read_text())
    attack_partition = json.loads((Path(attack_result.run_dir) / "partition.json").read_text())
    assert clean_partition == attack_partition
    assert clean_result.final_asr is not None
    assert attack_result.final_asr is not None
    assert len(clean_result.rounds) == len(attack_result.rounds) == 1
