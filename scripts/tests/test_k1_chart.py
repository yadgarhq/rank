"""K1: what the chart RENDERS for the model, the pool and the NetworkPolicy.

`test_values_schema.py` holds the schema's shape. This file holds the render:
the eight `RANK_*` variables come from the values that name them, the model is
an `image` volume of `model.artifact` mounted read-only at `model.dir`, and the
NetworkPolicy admits `recall` and nothing else on 50052 (the recall plan, § K1;
ADR-1820).

Every render goes through `chart/ci/values.yaml` first, as every other suite
here does, then a case-specific file with DISTINCT values, so a template that
read the wrong key renders the wrong value rather than a coincidentally equal
one.

Run: python3 -m pytest scripts/tests/ -q
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "chart"
CI_VALUES = CHART / "ci" / "values.yaml"

MODEL = {
    "dir": "/var/run/k1-model",
    "id": "org/k1-test-model",
    "family": "modernbert",
    "revision": "1234567890abcdef1234567890abcdef12345678",
    "digest": "ab" * 32,
    "artifact": "ghcr.io/yadgarhq/k1-test-model@sha256:" + "cd" * 32,
}
POOL = {"inferenceThreads": 3, "inferenceConcurrency": 2, "inferenceBatchSize": 5}


def helm(*arguments: str) -> subprocess.CompletedProcess[str]:
    binary = shutil.which("helm")
    # NOT A SKIP (ADR-0650): a pass reported without helm is a pass nobody earned.
    assert binary, "helm is not on PATH; install it rather than skipping"
    return subprocess.run([binary, *arguments], capture_output=True, text=True)


def render(tmp_path: Path, body: dict) -> list[dict]:
    values = tmp_path / "k1.yaml"
    values.write_text(yaml.safe_dump(body))
    result = helm("template", "x", str(CHART), "-f", str(CI_VALUES), "-f", str(values))
    assert result.returncode == 0, result.stderr
    return [d for d in yaml.safe_load_all(result.stdout) if isinstance(d, dict)]


def one(docs: list[dict], kind: str) -> dict:
    (found,) = [d for d in docs if d.get("kind") == kind]
    return found


def test_the_eight_variables_render_from_the_values_that_name_them(tmp_path):
    pod = one(render(tmp_path, {"model": MODEL, **POOL}), "Deployment")["spec"]["template"]
    (container,) = pod["spec"]["containers"]
    env = {e["name"]: e.get("value") for e in container["env"]}
    # The four `RANK_CACHE_*` variables are K3's (`test_k3_cache_chart.py`).
    assert {k: v for k, v in env.items() if k.startswith(("RANK_MODEL_", "RANK_INFERENCE_"))} == {
        "RANK_MODEL_DIR": MODEL["dir"],
        "RANK_MODEL_ID": MODEL["id"],
        "RANK_MODEL_FAMILY": MODEL["family"],
        "RANK_MODEL_REVISION": MODEL["revision"],
        "RANK_MODEL_SHA256": MODEL["digest"],
        "RANK_INFERENCE_THREADS": "3",
        "RANK_INFERENCE_CONCURRENCY": "2",
        "RANK_INFERENCE_BATCH_SIZE": "5",
    }


def test_the_model_is_an_image_volume_of_the_artifact_mounted_read_only(tmp_path):
    pod = one(render(tmp_path, {"model": MODEL, **POOL}), "Deployment")["spec"]["template"]
    (volume,) = [v for v in pod["spec"]["volumes"] if v["name"] == "model"]
    assert volume == {
        "name": "model",
        "image": {"reference": MODEL["artifact"], "pullPolicy": "IfNotPresent"},
    }
    (container,) = pod["spec"]["containers"]
    (mount,) = [m for m in container["volumeMounts"] if m["name"] == "model"]
    assert mount == {"name": "model", "mountPath": MODEL["dir"], "readOnly": True}
    assert not pod["spec"].get("initContainers"), "the model needs no init container"


def test_the_network_policy_admits_recall_only_on_50052(tmp_path):
    docs = render(tmp_path, {"networkPolicy": {"enabled": True}})
    policy = one(docs, "NetworkPolicy")
    assert policy["spec"]["policyTypes"] == ["Ingress"]
    (rule,) = policy["spec"]["ingress"]
    assert rule["ports"] == [{"protocol": "TCP", "port": 50052}]
    assert rule["from"] == [{"podSelector": {"matchLabels": {"app": "recall"}}}]


def test_the_resource_requests_are_the_values_given(tmp_path):
    body = {"resources": {"requests": {"cpu": "750m", "memory": "900Mi"}}}
    pod = one(render(tmp_path, body), "Deployment")["spec"]["template"]
    (container,) = pod["spec"]["containers"]
    assert container["resources"]["requests"] == {"cpu": "750m", "memory": "900Mi"}


def test_a_render_without_the_model_is_refused_naming_it(tmp_path):
    """Without `chart/ci/values.yaml` nothing names the model, and the schema
    refuses rather than render a pod with no model to load."""
    result = helm(
        "template", "x", str(CHART), "--set", "tls.enabled=true", "--set-string", "tls.clientAuth=off"
    )
    assert result.returncode != 0, result.stdout
    assert "model" in result.stderr
