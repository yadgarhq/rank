#!/usr/bin/env python3
"""Build, and read back, the model weights as an image-shaped OCI artifact.

Recall plan P13 (ADR-1820, O-R10 (c'), yaadgaar #1369). Stdlib only.

    publish.py build  <manifest> <out-dir>          -> prints the content digest
    publish.py verify <manifest> <digest> [<registry base URL>]

`build` fetches every file the manifest names from huggingface.co at the pinned
revision, checks each against its SHA-256, checks the manifest digest (the
chart's `model.digest`, which the binary recomputes at boot), and writes an OCI
image layout: a standard image config with `rootfs.diff_ids`, and ONE
UNCOMPRESSED tar layer with the files at the layer root. That is the shape
#1369 measured to mount as a Kubernetes `image` volume. A custom config media
type does not pull, and custom layer media types (the ORAS default) mount EMPTY
with no error, so neither is ever written. The tar is deterministic: the same
files give the same content digest.

`verify` reads the artifact back from the registry BY DIGEST and ANONYMOUSLY,
as a node pulls it, and refuses anything that would not mount whole: a wrong
media type, a `diff_ids` that is not the layer, a missing or extra file, or a
file whose SHA-256 is not the manifest's.

THE MANIFEST, one directive per line, `#` comments:

    model <hf id> <40-hex revision> <family> <64-hex manifest digest>
    repository <registry host>/<name>
    file <path> <64-hex sha256>
"""

import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# The files each family's loader reads (`src/model/files.rs`), then the files
# it reads when present. rank reads only the first list.
RULES = {
    "bert": (("config.json", "model.safetensors", "tokenizer.json"), ()),
    "modernbert": (
        (
            "1_Pooling/config.json",
            "2_Dense/config.json",
            "2_Dense/model.safetensors",
            "3_LayerNorm/config.json",
            "3_LayerNorm/model.safetensors",
            "4_Dense/config.json",
            "4_Dense/model.safetensors",
            "config.json",
            "model.safetensors",
            "tokenizer.json",
        ),
        (),
    ),
}
SOURCE = "https://github.com/yadgarhq/rank"

MANIFEST_TYPE = "application/vnd.oci.image.manifest.v1+json"
CONFIG_TYPE = "application/vnd.oci.image.config.v1+json"
LAYER_TYPE = "application/vnd.oci.image.layer.v1.tar"
INDEX_TYPE = "application/vnd.oci.image.index.v1+json"
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
NAME = re.compile(r"^[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+$")
PATH = re.compile(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*$")


class Refused(Exception):
    """The artifact cannot be built or does not verify; the message says why."""


@dataclass
class Model:
    id: str = ""
    revision: str = ""
    family: str = ""
    digest: str = ""
    repository: str = ""
    files: dict = field(default_factory=dict)

    @property
    def tag(self):
        return self.revision[:12]


def parse(text):
    """The manifest, every line checked before anything is fetched."""
    model = Model()
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        where = f"manifest line {number} ({line!r})"
        if parts[0] == "model" and len(parts) == 5:
            _, model.id, model.revision, model.family, model.digest = parts
            if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", model.id):
                raise Refused(f"{where}: the model id is not <org>/<name>")
            if not HEX40.match(model.revision):
                raise Refused(f"{where}: the revision is not a 40-hex commit")
            if model.family not in RULES:
                raise Refused(f"{where}: the family is not one of {sorted(RULES)}")
            if not HEX64.match(model.digest):
                raise Refused(f"{where}: the manifest digest is not 64 lowercase hex")
        elif parts[0] == "repository" and len(parts) == 2:
            if not NAME.match(parts[1]):
                raise Refused(f"{where}: not a registry host and repository name")
            model.repository = parts[1]
        elif parts[0] == "file" and len(parts) == 3:
            if not PATH.match(parts[1]) or ".." in parts[1].split("/"):
                raise Refused(f"{where}: not a relative path")
            if not HEX64.match(parts[2]):
                raise Refused(f"{where}: the sha256 is not 64 lowercase hex")
            if parts[1] in model.files:
                raise Refused(f"{where}: {parts[1]} is named twice")
            model.files[parts[1]] = parts[2]
        else:
            raise Refused(f"{where}: not a model, repository or file line")
    return model


def manifest_digest(files):
    """The plan's manifest digest: SHA-256 over `<sha256>  <path>` per file,
    sorted by path, joined with `\\n`, no newline after the last."""
    text = "\n".join(f"{files[p]}  {p}" for p in sorted(files))
    return hashlib.sha256(text.encode()).hexdigest()


def url(model, path):
    return f"https://huggingface.co/{model.id}/resolve/{model.revision}/{path}"


def check_files(model, names, rules):
    """Refuse a file set that is not what the loader reads."""
    if not (model.id and model.repository and model.files):
        raise Refused("the manifest needs a model line, a repository line and file lines")
    required, optional = rules[model.family]
    names = set(names)
    missing = sorted(set(required) - names)
    if missing:
        raise Refused(f"{model.family} needs {', '.join(missing)}; the manifest does not name it")
    extra = sorted(names - set(required) - set(optional))
    if extra:
        raise Refused(f"{', '.join(extra)}: the {model.family} loader does not read it")
    computed = manifest_digest(model.files)
    if computed != model.digest:
        raise Refused(f"manifest digest {computed} is not the pinned {model.digest}")


def fetch(address):
    with urllib.request.urlopen(address, timeout=300) as response:  # noqa: S310
        return response.read()


def layer_bytes(contents):
    """One uncompressed, deterministic tar: directories 0755, files 0644,
    mtime 0, owner 0, sorted, with an entry for every parent directory."""
    names = set(contents)
    for path in contents:
        parts = path.split("/")[:-1]
        names.update("/".join(parts[: i + 1]) for i in range(len(parts)))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:", format=tarfile.USTAR_FORMAT) as tar:
        for name in sorted(names):
            info = tarfile.TarInfo(name)
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            if name in contents:
                info.mode, info.size = 0o644, len(contents[name])
                tar.addfile(info, io.BytesIO(contents[name]))
            else:
                info.type, info.mode = tarfile.DIRTYPE, 0o755
                tar.addfile(info)
    return buf.getvalue()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def write_blob(out, data):
    digest = hashlib.sha256(data).hexdigest()
    (out / "blobs" / "sha256" / digest).write_bytes(data)
    return {"digest": f"sha256:{digest}", "size": len(data)}


def annotations(model):
    return {
        "io.yadgarhq.model.digest": model.digest,
        "io.yadgarhq.model.family": model.family,
        "io.yadgarhq.model.id": model.id,
        "org.opencontainers.image.source": SOURCE,
        "org.opencontainers.image.version": model.revision,
    }


def build(model, out, get=fetch, rules=RULES):
    """Fetch, check and lay out the artifact under `out`; its content digest."""
    check_files(model, model.files, rules)
    contents = {}
    for path, expected in sorted(model.files.items()):
        data = get(url(model, path))
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise Refused(f"{path}: sha256 {actual} is not the pinned {expected}")
        contents[path] = data
    out = Path(out)
    (out / "blobs" / "sha256").mkdir(parents=True, exist_ok=True)
    layer = write_blob(out, layer_bytes(contents))
    config = {
        "architecture": "amd64",
        "os": "linux",
        "config": {"Labels": annotations(model)},
        "rootfs": {"type": "layers", "diff_ids": [layer["digest"]]},
    }
    manifest = {
        "schemaVersion": 2,
        "mediaType": MANIFEST_TYPE,
        "config": {"mediaType": CONFIG_TYPE, **write_blob(out, canonical(config))},
        "layers": [{"mediaType": LAYER_TYPE, **layer}],
        "annotations": annotations(model),
    }
    entry = write_blob(out, canonical(manifest))
    ref = {"org.opencontainers.image.ref.name": model.tag}
    index = {
        "schemaVersion": 2,
        "mediaType": INDEX_TYPE,
        "manifests": [{"mediaType": MANIFEST_TYPE, **entry, "annotations": ref}],
    }
    (out / "index.json").write_bytes(canonical(index))
    (out / "oci-layout").write_bytes(canonical({"imageLayoutVersion": "1.0.0"}))
    return entry["digest"]


def _challenge(header):
    """The bearer challenge's parameters, e.g. realm, service, scope."""
    return dict(re.findall(r'(\w+)="([^"]*)"', header))


def _get(base, name, kind, digest, token, accept):
    request = urllib.request.Request(f"{base}/v2/{name}/{kind}/{digest}")
    request.add_header("Accept", accept)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
        return response.read()


def _refusal(kind, digest, error):
    """A registry refusal, naming the likely cause of the common ones."""
    if error.code in (401, 403, 404):
        return Refused(
            f"{kind} {digest}: HTTP {error.code} to an anonymous pull. The package is "
            "private or absent: a node cannot pull it. Set the package public on its "
            "settings page (no API sets it), then run this workflow again."
        )
    return Refused(f"{kind} {digest}: HTTP {error.code}")


def pull(base, name, kind, digest, state, accept="*/*"):
    """GET one object by digest, answering a bearer challenge ANONYMOUSLY (no
    credential is ever sent) and checking the bytes against the digest."""
    try:
        data = _get(base, name, kind, digest, state.get("token"), accept)
    except urllib.error.HTTPError as e:
        header = e.headers.get("WWW-Authenticate", "")
        if e.code != 401 or not header.lower().startswith("bearer "):
            raise _refusal(kind, digest, e) from e
        params = _challenge(header)
        query = urllib.parse.urlencode({k: v for k, v in params.items() if k != "realm"})
        try:
            answer = json.loads(fetch(f"{params['realm']}?{query}"))
            state["token"] = answer.get("token") or answer.get("access_token")
            data = _get(base, name, kind, digest, state["token"], accept)
        except urllib.error.HTTPError as again:
            raise _refusal(kind, digest, again) from again
    actual = "sha256:" + hashlib.sha256(data).hexdigest()
    if actual != digest:
        raise Refused(f"{kind} {digest}: the bytes served hash to {actual}")
    return data


def verify(model, digest, registry=None, rules=RULES):
    """Read the artifact back by digest and check it mounts whole."""
    host, name = model.repository.split("/", 1)
    base = registry or f"https://{host}"
    state = {}
    manifest = json.loads(pull(base, name, "manifests", digest, state, MANIFEST_TYPE))
    if manifest.get("mediaType") != MANIFEST_TYPE or "artifactType" in manifest:
        raise Refused(f"manifest media type {manifest.get('mediaType')}: not an image manifest")
    if manifest["config"]["mediaType"] != CONFIG_TYPE:
        raise Refused(f"config media type {manifest['config']['mediaType']}: not an image config")
    layers = manifest.get("layers", [])
    if [layer["mediaType"] for layer in layers] != [LAYER_TYPE]:
        types = ", ".join(layer["mediaType"] for layer in layers)
        raise Refused(f"layer media types [{types}]: want exactly one {LAYER_TYPE}")
    config = json.loads(pull(base, name, "blobs", manifest["config"]["digest"], state))
    if config.get("rootfs", {}).get("diff_ids") != [layers[0]["digest"]]:
        raise Refused(f"config rootfs.diff_ids {config.get('rootfs')} is not the layer")
    layer = pull(base, name, "blobs", layers[0]["digest"], state)
    found = {}
    with tarfile.open(fileobj=io.BytesIO(layer), mode="r:") as tar:
        for member in tar.getmembers():
            if member.isfile():
                found[member.name] = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
    missing = sorted(set(model.files) - set(found))
    if missing:
        raise Refused(f"{', '.join(missing)}: not in the layer")
    for path, expected in sorted(model.files.items()):
        if found[path] != expected:
            raise Refused(f"{path}: sha256 {found[path]} in the layer, pinned {expected}")
    check_files(Model(**{**model.__dict__, "files": found}), found, rules)
    return {"digest": manifest_digest(found), "files": found}


def main(argv):
    if len(argv) >= 3 and argv[0] == "build":
        model = parse(Path(argv[1]).read_text(encoding="utf-8"))
        print(build(model, argv[2]))
        return 0
    if len(argv) in (3, 4) and argv[0] == "verify":
        model = parse(Path(argv[1]).read_text(encoding="utf-8"))
        report = verify(model, argv[2], argv[3] if len(argv) == 4 else None)
        for path, digest in sorted(report["files"].items()):
            print(f"{digest}  {path}")
        print(f"manifest digest {report['digest']}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Refused as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        sys.exit(1)
