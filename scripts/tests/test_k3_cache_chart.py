"""K3: what the chart states and renders for the score cache (ADR-1661).

- `cache.ttlSeconds` is a schema-`required` integer whose `values.yaml` value
  is R0's proposal for the `rank` cache, 3,600 s (docs
  measurements/recall-r0-inference-2026-12-28.md, criterion 10).
- The four `RANK_CACHE_*` variables render from the values that name them,
  whether the cache is on or not.
- `cache.enabled` ships true (CP3). The Valkey hop's variables and volumes
  render only while the cache is on, and `valkey.tls.enabled` has no default
  then (ADR-0845); `chart/ci/values.yaml` states it for the offline gates.

Every render goes through `chart/ci/values.yaml` first, then a case file with
DISTINCT values, so a template that read the wrong key renders the wrong value.

Run: python3 -m pytest scripts/tests/ -q
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CHART = REPO / "chart"
CI_VALUES = CHART / "ci" / "values.yaml"

# R0's proposal for the `rank` cache TTL, in seconds. A literal (ADR-0599): a
# new measurement is a deliberate edit here, not a silent drift.
R0_RANK_TTL_SECONDS = 3600

CACHE = {"enabled": True, "ttlSeconds": 7201, "maxEntryBytes": 333, "timeoutMs": 41}


def test_the_cache_timeout_is_capped_at_400_ms(tmp_path):
    """A call with no deadline reads the cache before it asks for a permit, so a
    stalled read costs up to `timeoutMs` before its #1392 refusal. 400 keeps that
    refusal inside 500 ms; 401 is refused, though the library would take 1000."""
    ok = template(tmp_path, {"cache": {"timeoutMs": 400}})
    assert ok.returncode == 0, ok.stderr
    refused = template(tmp_path, {"cache": {"timeoutMs": 401}})
    assert refused.returncode != 0, "timeoutMs=401 rendered"
    assert "timeoutMs" in refused.stderr, refused.stderr


def helm(*arguments: str) -> subprocess.CompletedProcess[str]:
    binary = shutil.which("helm")
    # NOT A SKIP (ADR-0650): a pass reported without helm is a pass nobody earned.
    assert binary, "helm is not on PATH; install it rather than skipping"
    return subprocess.run([binary, *arguments], capture_output=True, text=True)


def template(tmp_path: Path, body: dict) -> subprocess.CompletedProcess[str]:
    values = tmp_path / "k3.yaml"
    values.write_text(yaml.safe_dump(body))
    return helm("template", "x", str(CHART), "-f", str(CI_VALUES), "-f", str(values))


def pod(tmp_path: Path, body: dict) -> dict:
    result = template(tmp_path, body)
    assert result.returncode == 0, result.stderr
    docs = [d for d in yaml.safe_load_all(result.stdout) if isinstance(d, dict)]
    (deployment,) = [d for d in docs if d.get("kind") == "Deployment"]
    return deployment["spec"]["template"]["spec"]


def env(spec: dict) -> dict[str, str | None]:
    (container,) = spec["containers"]
    return {e["name"]: e.get("value") for e in container["env"]}


def test_the_ttl_is_a_required_integer_whose_default_is_r0s_proposal():
    schema = json.loads((CHART / "values.schema.json").read_text())
    cache = schema["properties"]["cache"]
    assert "cache" in schema["required"]
    assert "ttlSeconds" in cache["required"]
    assert cache["properties"]["ttlSeconds"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 2592000,
    }
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    assert values["cache"]["ttlSeconds"] == R0_RANK_TTL_SECONDS


def test_the_ttl_cannot_be_dropped_or_made_a_string(tmp_path):
    for bad in (None, "3600", 0, 2592001, 1.5):
        result = template(tmp_path, {"cache": {"ttlSeconds": bad}})
        assert result.returncode != 0, f"ttlSeconds={bad!r} rendered"
        assert "ttlSeconds" in result.stderr, result.stderr


def test_the_default_render_is_an_enabled_cache_over_tls(tmp_path):
    """CP3 (platform 108e9b8 minted `rank-client-tls` and the `valkey-ingress`
    line): the chart ships `cache.enabled: true`, the cache plan's consumer
    contract default, so a bare render dials the cache over TLS with the ci
    override's `valkey.tls.enabled: true`."""
    values = yaml.safe_load((CHART / "values.yaml").read_text())
    assert values["cache"]["enabled"] is True
    spec = pod(tmp_path, {})
    variables = env(spec)
    assert {k: v for k, v in variables.items() if k.startswith("RANK_CACHE_")} == {
        "RANK_CACHE_ENABLED": "1",
        "RANK_CACHE_TTL_SECONDS": "3600",
        "RANK_CACHE_MAX_ENTRY_BYTES": "256",
        "RANK_CACHE_TIMEOUT_MS": "25",
    }
    assert variables["VALKEY_TLS_ENABLED"] == "1"
    volumes = {v["name"]: v["secret"] for v in spec["volumes"] if v["name"].startswith("valkey")}
    assert volumes["valkey-ca"]["secretName"] == "valkey-tls"
    assert volumes["valkey-ca"]["items"] == [{"key": "ca.crt", "path": "ca.pem"}]
    assert volumes["valkey-client"]["secretName"] == "rank-client-tls"


def test_a_disabled_cache_renders_no_hop(tmp_path):
    spec = pod(tmp_path, {"cache": {"enabled": False}})
    variables = env(spec)
    assert variables["RANK_CACHE_ENABLED"] == "0"
    assert not [k for k in variables if "VALKEY" in k], variables
    assert not [v["name"] for v in spec["volumes"] if v["name"].startswith("valkey")]


def test_an_enabled_cache_over_tls_renders_the_hop_from_its_values(tmp_path):
    spec = pod(
        tmp_path,
        {
            "cache": CACHE,
            "valkey": {
                "addr": "cache.k3:6390",
                "passwordSecret": "k3-pass",
                "passwordSecretKey": "k3-pass-key",
                "tls": {
                    "enabled": True,
                    "caSecret": "k3-ca",
                    "caSecretKey": "k3-ca-key",
                    "clientCertSecret": "k3-leaf",
                },
            },
        },
    )
    variables = env(spec)
    assert {k: v for k, v in variables.items() if k.startswith("RANK_CACHE_")} == {
        "RANK_CACHE_ENABLED": "1",
        "RANK_CACHE_TTL_SECONDS": "7201",
        "RANK_CACHE_MAX_ENTRY_BYTES": "333",
        "RANK_CACHE_TIMEOUT_MS": "41",
    }
    assert {k: v for k, v in variables.items() if "VALKEY" in k} == {
        "YADGAR_VALKEY_ADDR": "cache.k3:6390",
        "VALKEY_TLS_ENABLED": "1",
        "VALKEY_TLS_CA_FILE": "/var/run/config/valkey-ca/ca.pem",
        "VALKEY_TLS_CLIENT_CERT_FILE": "/var/run/secrets/valkey-client/tls.crt",
        "VALKEY_TLS_CLIENT_KEY_FILE": "/var/run/secrets/valkey-client/tls.key",
        "YADGAR_VALKEY_PASSWORD_FILE": "/var/run/secrets/valkey/password",
    }
    volumes = {v["name"]: v["secret"] for v in spec["volumes"] if v["name"].startswith("valkey")}
    assert volumes["valkey-ca"]["secretName"] == "k3-ca"
    assert volumes["valkey-ca"]["items"] == [{"key": "k3-ca-key", "path": "ca.pem"}]
    assert volumes["valkey-client"]["secretName"] == "k3-leaf"
    assert volumes["valkey-client"]["items"] == [
        {"key": "tls.crt", "path": "tls.crt"},
        {"key": "tls.key", "path": "tls.key"},
    ]
    assert volumes["valkey-password"]["secretName"] == "k3-pass"
    assert volumes["valkey-password"]["items"] == [{"key": "k3-pass-key", "path": "password"}]
    (container,) = spec["containers"]
    mounts = {m["name"]: m for m in container["volumeMounts"] if m["name"].startswith("valkey")}
    assert {n: (m["mountPath"], m.get("readOnly")) for n, m in mounts.items()} == {
        "valkey-ca": ("/var/run/config/valkey-ca", True),
        "valkey-client": ("/var/run/secrets/valkey-client", True),
        "valkey-password": ("/var/run/secrets/valkey", True),
    }
    for mount in mounts.values():
        assert "subPath" not in mount, "a subPath mount is never refreshed"


def test_an_enabled_cache_in_cleartext_renders_no_tls_material(tmp_path):
    spec = pod(tmp_path, {"cache": CACHE, "valkey": {"tls": {"enabled": False}}})
    variables = env(spec)
    assert variables["VALKEY_TLS_ENABLED"] == "0"
    assert not [k for k in variables if k.startswith("VALKEY_TLS_") and k != "VALKEY_TLS_ENABLED"]
    names = [v["name"] for v in spec["volumes"]]
    assert "valkey-ca" not in names and "valkey-client" not in names


def test_an_enabled_cache_refuses_a_missing_tls_switch_by_name(tmp_path):
    """`valkey.tls.enabled` has no default (ADR-0845): `chart/ci/values.yaml`
    states it for the offline gates, so this render drops it from that file."""
    ci = yaml.safe_load(CI_VALUES.read_text())
    assert ci["valkey"]["tls"]["enabled"] is True
    del ci["valkey"]
    bare = tmp_path / "ci-without-valkey.yaml"
    bare.write_text(yaml.safe_dump(ci))
    result = helm("template", "x", str(CHART), "-f", str(bare))
    assert result.returncode != 0, "an enabled cache rendered with no valkey.tls.enabled"
    assert "valkey.tls.enabled" in result.stderr, result.stderr
    for tls in ({"enabled": "true"}, {"enabled": None}):
        result = template(tmp_path, {"cache": CACHE, "valkey": {"tls": tls}})
        assert result.returncode != 0, f"valkey.tls={tls!r} rendered"
        assert "valkey.tls.enabled" in result.stderr, result.stderr
