"""The real-weights OCI artifact publish (recall P13, ADR-1820, O-R10 (c')).

The `weights` workflow reads `.github/weights/manifest`, fetches every file it
names from huggingface.co at the pinned revision, checks each against its
SHA-256, checks the manifest digest the chart's `model.digest` carries, and
builds the model as an image-shaped OCI artifact: a standard image config with
`rootfs.diff_ids` and ONE UNCOMPRESSED tar layer holding the files at the layer
root. That is the only shape yaadgaar #1369 measured to mount as a Kubernetes
`image` volume: a custom config does not pull, and the ORAS default shape
(custom layer media types) mounts EMPTY with no error.

These tests pin:

- the manifest: a 40-hex revision, 64-hex digests, exactly the files the loader
  reads (parsed out of `src/model/files.rs`, so a loader change that this
  manifest does not follow fails here), and the pinned manifest digest, which is
  the plan's formula over the pinned file digests;
- the build: the artifact's shape, a deterministic tar (same input, same content
  digest), and a refusal for a wrong file digest, a wrong manifest digest, a
  missing file and an extra file;
- the verify step: it reads the artifact back from a registry by digest,
  anonymously, and refuses a custom layer media type, a missing file and a
  `diff_ids` that does not match the layer.
"""

import hashlib
import importlib.util
import io
import json
import re
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".github" / "weights"
MANIFEST = DIR / "manifest"
FILES_RS = ROOT / "src" / "model" / "files.rs"
HF = "https://huggingface.co/"


def load_publish():
    spec = importlib.util.spec_from_file_location("publish", DIR / "publish.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


publish = load_publish()


def rust_const(name):
    """The string array `name` as `src/model/files.rs` declares it."""
    text = FILES_RS.read_text(encoding="utf-8")
    match = re.search(rf"const {name}: \[&str; \d+\] = \[(.*?)\];", text, re.S)
    assert match, f"{name} not found in {FILES_RS}"
    return re.findall(r'"([^"]+)"', match.group(1))


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---- the manifest -----------------------------------------------------------


def test_the_rules_match_the_loader_files():
    assert list(publish.RULES["bert"][0]) == rust_const("BERT_FILES")
    assert list(publish.RULES["modernbert"][0]) == rust_const("MODERNBERT_FILES")
    assert publish.RULES["bert"][1] == () and publish.RULES["modernbert"][1] == ()


def test_the_manifest_pins_the_parent_charts_model():
    model = publish.parse(MANIFEST.read_text(encoding="utf-8"))
    assert model.id == "cross-encoder/ettin-reranker-32m-v1"  # ADR-1656
    assert model.revision == "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd"
    assert model.family == "modernbert"
    assert model.repository == "ghcr.io/yadgarhq/models/cross-encoder/ettin-reranker-32m-v1"
    assert sorted(model.files) == rust_const("MODERNBERT_FILES")
    # R0's weights digest (measurements/recall-r0-inference-2026-12-28.md).
    assert (
        model.files["model.safetensors"]
        == "1fb540f3ad6cd4d4e4c5cfe3be48586f1fd50ae80578f2d430d1b74f5d52d95e"
    )
    assert model.digest == "85850ce42f085ab3d5988047b0665e683c7ab54fa1e333f66854b5f24762b9f9"


def test_the_pinned_digest_is_the_plans_formula_over_the_file_digests():
    model = publish.parse(MANIFEST.read_text(encoding="utf-8"))
    text = "\n".join(f"{model.files[p]}  {p}" for p in sorted(model.files))
    assert sha(text.encode()) == model.digest
    assert publish.manifest_digest(model.files) == model.digest


def test_the_formula_reproduces_the_digests_the_rust_tests_pin():
    # tests/support/mod.rs pins each tiny model's manifest digest; the same
    # formula over .github/test-models/manifest's digests of the files the
    # loader reads must give it, so the Python formula and the loader agree.
    support = (ROOT / "tests" / "support" / "mod.rs").read_text(encoding="utf-8")
    lines = (ROOT / ".github" / "test-models" / "manifest").read_text(encoding="utf-8")
    for var, family, const in [
        ("RANK_TEST_MODEL_DIR_BERT", "bert", "BERT_DIGEST"),
        ("RANK_TEST_MODEL_DIR_MODERNBERT", "modernbert", "MODERNBERT_DIGEST"),
    ]:
        pinned = re.search(rf'const {const}: &str =\s*"([0-9a-f]{{64}})"', support).group(1)
        files = {}
        for line in lines.splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[0] == var and parts[1] in publish.RULES[family][0]:
                files[parts[1]] = parts[2]
        assert sorted(files) == list(publish.RULES[family][0])
        assert publish.manifest_digest(files) == pinned


def test_every_url_is_huggingface_at_the_pinned_revision():
    model = publish.parse(MANIFEST.read_text(encoding="utf-8"))
    for path in model.files:
        url = publish.url(model, path)
        assert url == f"{HF}{model.id}/resolve/{model.revision}/{path}"


@pytest.mark.parametrize(
    "bad",
    [
        "model a/b b33e5ce modernbert " + "0" * 64,  # short revision
        "model a/b " + "0" * 40 + " gpt " + "0" * 64,  # unknown family
        "model a/b " + "0" * 40 + " modernbert " + "0" * 63,  # short digest
        "file config.json " + "A" * 64,  # upper-case hex
        "repository ghcr.io/x@sha256:" + "0" * 64,  # a digest, not a name
        "what is this",
    ],
)
def test_a_malformed_line_is_refused(bad):
    with pytest.raises(publish.Refused):
        publish.parse(bad)


# ---- the build --------------------------------------------------------------

SOURCE = {
    "config.json": b'{"a": 1}\n',
    "model.safetensors": b"\x00" * 4096,
    "tokenizer.json": b'{"t": 2}\n',
}


FILE_NAMES = sorted(SOURCE)


def manifest_text(files, family="bert", digest=None):
    digest = digest or publish.manifest_digest({p: sha(b) for p, b in files.items()})
    lines = [
        f"model org/name {'a' * 40} {family} {digest}",
        "repository ghcr.io/yadgarhq/models/org/name",
    ]
    lines += [f"file {p} {sha(b)}" for p, b in sorted(files.items())]
    return "\n".join(lines) + "\n"


def build(tmp_path, files=SOURCE, text=None, name="out"):
    model = publish.parse(text or manifest_text(files))
    source = {publish.url(model, p): b for p, b in files.items()}
    out = tmp_path / name
    digest = publish.build(model, out, lambda u: source[u])
    return model, out, digest


def blob(out, digest):
    return (out / "blobs" / "sha256" / digest.removeprefix("sha256:")).read_bytes()


def test_the_artifact_is_an_image_with_one_uncompressed_tar_layer(tmp_path):
    model, out, digest = build(tmp_path)
    index = json.loads((out / "index.json").read_text())
    assert index["manifests"][0]["digest"] == digest
    assert index["manifests"][0]["annotations"]["org.opencontainers.image.ref.name"] == "a" * 12
    manifest = json.loads(blob(out, digest))
    assert manifest["mediaType"] == "application/vnd.oci.image.manifest.v1+json"
    assert "artifactType" not in manifest
    assert manifest["config"]["mediaType"] == "application/vnd.oci.image.config.v1+json"
    assert [layer["mediaType"] for layer in manifest["layers"]] == [
        "application/vnd.oci.image.layer.v1.tar"
    ]
    assert manifest["annotations"]["io.yadgarhq.model.digest"] == model.digest
    config = json.loads(blob(out, manifest["config"]["digest"]))
    assert config["architecture"] == "amd64" and config["os"] == "linux"
    # Uncompressed, so the diff id IS the layer digest.
    assert config["rootfs"] == {"type": "layers", "diff_ids": [manifest["layers"][0]["digest"]]}
    layer = blob(out, manifest["layers"][0]["digest"])
    with tarfile.open(fileobj=io.BytesIO(layer), mode="r:") as tar:
        members = tar.getmembers()
        assert [m.name for m in members] == sorted(SOURCE)
        for m in members:
            assert (m.mtime, m.uid, m.gid, m.mode) == (0, 0, 0, 0o644)
            assert tar.extractfile(m).read() == SOURCE[m.name]


def test_a_subdirectory_gets_its_own_directory_entry(tmp_path):
    files = dict(SOURCE, **{"1_Pooling/config.json": b"{}"})
    model = publish.parse(manifest_text(files))
    source = {publish.url(model, p): b for p, b in files.items()}
    rules = dict(publish.RULES, bert=(tuple(sorted(files)), ()))
    digest = publish.build(model, tmp_path / "o", lambda u: source[u], rules=rules)
    manifest = json.loads(blob(tmp_path / "o", digest))
    layer = blob(tmp_path / "o", manifest["layers"][0]["digest"])
    with tarfile.open(fileobj=io.BytesIO(layer), mode="r:") as tar:
        entries = [(m.name, m.isdir(), m.mode) for m in tar.getmembers()]
    assert entries[0] == ("1_Pooling", True, 0o755)
    assert entries[1] == ("1_Pooling/config.json", False, 0o644)


def test_the_build_is_deterministic(tmp_path):
    assert build(tmp_path, name="a")[2] == build(tmp_path, name="b")[2]


def test_a_wrong_file_digest_is_refused_naming_the_file(tmp_path):
    text = manifest_text(SOURCE)
    wrong = dict(SOURCE, **{"config.json": b"{}"})
    with pytest.raises(publish.Refused, match="config.json"):
        build(tmp_path, files=wrong, text=text)


def test_a_wrong_manifest_digest_is_refused_naming_both(tmp_path):
    text = manifest_text(SOURCE, digest="f" * 64)
    with pytest.raises(publish.Refused, match="f" * 64):
        build(tmp_path, text=text)


def test_a_missing_loader_file_is_refused(tmp_path):
    files = {p: b for p, b in SOURCE.items() if p != "tokenizer.json"}
    with pytest.raises(publish.Refused, match="tokenizer.json"):
        build(tmp_path, files=files)


def test_a_file_the_loader_does_not_read_is_refused(tmp_path):
    files = dict(SOURCE, **{"README.md": b"hi"})
    with pytest.raises(publish.Refused, match="README.md"):
        build(tmp_path, files=files)


# ---- the verify step --------------------------------------------------------


class Registry:
    """A registry serving one OCI layout read-only, with an optional bearer
    challenge answered anonymously, as ghcr.io does for a public package."""

    def __init__(self, layout, challenge=False):
        self.layout, self.challenge, self.tokens = layout, challenge, []
        registry = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                registry.get(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def get(self, h):
        if h.path.startswith("/token"):
            self.tokens.append(h.headers.get("Authorization"))
            return self.send(h, 200, b'{"token": "anon"}')
        if self.challenge and h.headers.get("Authorization") != "Bearer anon":
            realm = f'Bearer realm="{self.base}/token",service="stub",scope="repository:x:pull"'
            return self.send(h, 401, b"", {"WWW-Authenticate": realm})
        digest = h.path.rsplit("/", 1)[-1]
        path = self.layout / "blobs" / "sha256" / digest.removeprefix("sha256:")
        if not path.exists():
            return self.send(h, 404, b"")
        return self.send(h, 200, path.read_bytes())

    @staticmethod
    def send(h, code, body, headers=None):
        h.send_response(code)
        for k, v in (headers or {}).items():
            h.send_header(k, v)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    def close(self):
        self.server.shutdown()


@pytest.fixture
def built(tmp_path):
    return build(tmp_path)


def test_verify_reads_the_artifact_back_anonymously(built):
    model, out, digest = built
    reg = Registry(out, challenge=True)
    try:
        report = publish.verify(model, digest, registry=reg.base)
    finally:
        reg.close()
    assert reg.tokens and all(t is None for t in reg.tokens)  # anonymous
    assert report["digest"] == model.digest
    assert sorted(report["files"]) == sorted(SOURCE)


def rewrite(out, digest, change):
    """Re-publish the layout's manifest with `change` applied; the new digest."""
    manifest = json.loads(blob(out, digest))
    change(manifest, out)
    data = json.dumps(manifest).encode()
    new = "sha256:" + sha(data)
    (out / "blobs" / "sha256" / sha(data)).write_bytes(data)
    return new


def put_blob(out, data):
    (out / "blobs" / "sha256" / sha(data)).write_bytes(data)
    return "sha256:" + sha(data)


def custom_layer_type(manifest, out):
    manifest["layers"][0]["mediaType"] = "application/vnd.yadgarhq.model.file.v1"


def missing_file(manifest, out):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:", format=tarfile.USTAR_FORMAT) as tar:
        for name in ("config.json", "model.safetensors"):
            info = tarfile.TarInfo(name)
            info.size = len(SOURCE[name])
            tar.addfile(info, io.BytesIO(SOURCE[name]))
    layer = buf.getvalue()
    digest = put_blob(out, layer)
    manifest["layers"][0].update(digest=digest, size=len(layer))
    config = {"architecture": "amd64", "os": "linux"}
    config["rootfs"] = {"type": "layers", "diff_ids": [digest]}
    data = json.dumps(config).encode()
    manifest["config"].update(digest=put_blob(out, data), size=len(data))


def stale_diff_id(manifest, out):
    config = json.loads(blob(out, manifest["config"]["digest"]))
    config["rootfs"]["diff_ids"] = ["sha256:" + "0" * 64]
    data = json.dumps(config).encode()
    manifest["config"].update(digest=put_blob(out, data), size=len(data))


def tampered_file(manifest, out):
    """Every name present, one file's bytes changed: only the per-file digest
    check can see it (the names and the manifest shape are all valid)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:", format=tarfile.USTAR_FORMAT) as tar:
        for name in FILE_NAMES:
            data = b'{"changed": true}\n' if name == "config.json" else SOURCE[name]
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    layer = buf.getvalue()
    digest = put_blob(out, layer)
    manifest["layers"][0].update(digest=digest, size=len(layer))
    config = {"architecture": "amd64", "os": "linux"}
    config["rootfs"] = {"type": "layers", "diff_ids": [digest]}
    data = json.dumps(config).encode()
    manifest["config"].update(digest=put_blob(out, data), size=len(data))


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (custom_layer_type, "vnd.yadgarhq.model.file.v1"),
        (missing_file, "tokenizer.json"),
        (stale_diff_id, "diff_ids"),
        (tampered_file, "config.json"),
    ],
)
def test_verify_refuses_an_artifact_that_would_not_mount_whole(built, change, match):
    model, out, digest = built
    bad = rewrite(out, digest, change)
    reg = Registry(out)
    try:
        with pytest.raises(publish.Refused, match=match):
            publish.verify(model, bad, registry=reg.base)
    finally:
        reg.close()


def test_verify_refuses_a_manifest_whose_bytes_are_not_the_digest(built):
    model, out, digest = built
    fake = "sha256:" + "1" * 64
    (out / "blobs" / "sha256" / ("1" * 64)).write_bytes(blob(out, digest))
    reg = Registry(out)
    try:
        with pytest.raises(publish.Refused, match="1" * 64):
            publish.verify(model, fake, registry=reg.base)
    finally:
        reg.close()


def test_verify_names_a_private_or_absent_package(built):
    model, out, digest = built
    reg = Registry(out, challenge=True)
    reg.get = lambda h: Registry.send(h, 403, b"")  # every request refused
    try:
        with pytest.raises(publish.Refused, match="private or absent"):
            publish.verify(model, digest, registry=reg.base)
    finally:
        reg.close()


def test_verify_names_a_package_refused_after_the_anonymous_token(built):
    model, out, digest = built
    reg = Registry(out, challenge=True)
    original = reg.get

    def get(h):
        if h.headers.get("Authorization") == "Bearer anon":
            return Registry.send(h, 403, b"")
        return original(h)

    reg.get = get
    try:
        with pytest.raises(publish.Refused, match="private or absent"):
            publish.verify(model, digest, registry=reg.base)
    finally:
        reg.close()


def test_the_publish_job_runs_only_from_main():
    import yaml

    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "weights.yaml").read_text())
    publish_job = workflow["jobs"]["publish"]
    assert "github.ref == 'refs/heads/main'" in publish_job["if"]
    assert "packages" not in workflow["jobs"]["check"]["permissions"]
