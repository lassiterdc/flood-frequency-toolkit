"""Chunk 3a.1 (C15, DR-16): the `fft` environment specification pins `pytest-admission` to the vetted version."""

from pathlib import Path

import yaml

ENVIRONMENT_FILE = Path(__file__).resolve().parents[1] / "environment.yaml"
VETTED_VERSION = "0.7.0"


def _pip_requirements(spec: dict) -> list[str]:
    return [
        requirement
        for dependency in spec["dependencies"]
        if isinstance(dependency, dict)
        for requirement in dependency.get("pip", [])
    ]


def test_environment_pins_pytest_admission_to_the_vetted_version():
    spec = yaml.safe_load(ENVIRONMENT_FILE.read_text())
    named = [r for r in _pip_requirements(spec) if r.replace("_", "-").startswith("pytest-admission")]
    assert named == [f"pytest-admission=={VETTED_VERSION}"]
