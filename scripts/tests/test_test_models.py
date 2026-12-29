"""The tiny cross-encoders K1 and K2 read (recall P13, yaadgaar 1359, ADR-1659).

ADR-1659: "CI unit and contract tests for embed and rank use a tiny
random-weight model of the same architecture, fetched by pinned URL and SHA-256
and cached." The shared `ci-pr.yaml` `test` job (yadgarhq/actions) reads
`.github/test-models/manifest`, puts every file it names under one directory
per variable, checks each with `sha256sum -c`, and exports the variable to
`cargo test`. K1's model tests read `RANK_TEST_MODEL_DIR_BERT` and
`RANK_TEST_MODEL_DIR_MODERNBERT` (plans/the-recall-module.md, K1: two
cross-encoders, one per family, ADR-1820) and fail, never skip, when either is
unset.

These tests pin the manifest:

- exactly those two variables, each with the files its family's loader reads;
- every URL is huggingface.co at a 40-hex commit, never a branch or a short
  revision, and only from the two Apache-2.0 base models named below, never a
  `cross-encoder/*` repository (MS MARCO terms, #1342);
- every digest is 64 lowercase hex digits;
- `generate.py` reproduces every `generate:` line's digest, byte for byte, so
  a digest here cannot drift from what CI generates;
- the weights it writes have the shapes the config names, and the head tensors
  have the shapes the loader reads.
"""

import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".github" / "test-models"
MANIFEST = DIR / "manifest"
GENERATOR = DIR / "generate.py"
BERT_BASE = ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594")
MODERNBERT_BASE = ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8")
VARS = {"RANK_TEST_MODEL_DIR_BERT": "bert", "RANK_TEST_MODEL_DIR_MODERNBERT": "modernbert"}
BASES = {"bert": BERT_BASE, "modernbert": MODERNBERT_BASE}
FETCHED = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"}
FILES = {
    "bert": {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"},
    "modernbert": {
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "1_Pooling/config.json",
        "2_Dense/config.json",
        "2_Dense/model.safetensors",
        "3_LayerNorm/config.json",
        "3_LayerNorm/model.safetensors",
        "4_Dense/config.json",
        "4_Dense/model.safetensors",
    },
}
URL = re.compile(
    r"^https://huggingface\.co/(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
    r"/resolve/(?P<rev>[0-9a-f]{40})/(?P<path>[A-Za-z0-9_./-]+)$"
)


def lines():
    out = []
    for raw in MANIFEST.read_text().splitlines():
        if raw.strip() and not raw.lstrip().startswith("#"):
            out.append(raw.split())
    return out


def test_every_line_has_four_fields():
    assert lines(), "the manifest names no file"
    for fields in lines():
        assert len(fields) == 4, fields


def test_the_variables_are_the_two_k1_reads():
    assert {var for var, *_ in lines()} == set(VARS)


@pytest.mark.parametrize("var", sorted(VARS))
def test_each_directory_holds_a_whole_model(var):
    files = [f for v, f, *_ in lines() if v == var]
    assert sorted(files) == sorted(FILES[VARS[var]]), files


def test_every_digest_is_64_lowercase_hex():
    for _, _, digest, _ in lines():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), digest


def test_every_url_is_pinned_at_a_commit():
    urls = [src for *_, src in lines() if not src.startswith("generate:")]
    assert urls
    for src in urls:
        assert URL.match(src), f"not huggingface.co at a 40-hex revision: {src}"


def test_each_url_fetches_the_file_it_names():
    for _, file, _, src in lines():
        if not src.startswith("generate:"):
            assert URL.match(src)["path"] == file, (file, src)


def test_nothing_is_fetched_from_a_cross_encoder_or_ms_marco_repository():
    for _, _, _, src in lines():
        assert "cross-encoder" not in src.lower(), src
        assert "marco" not in src.lower(), src


def test_the_tokenizers_are_the_apache_base_models():
    for var, file, _, src in lines():
        if not src.startswith("generate:"):
            m = URL.match(src)
            assert (m["repo"], m["rev"]) == BASES[VARS[var]], (var, file, src)


def test_only_tokenizer_files_are_fetched_and_all_else_is_generated():
    for var, file, _, src in lines():
        if file in FETCHED:
            assert URL.match(src), (var, file, src)
        else:
            assert src == f"generate:{VARS[var]}", (var, file, src)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = {}
    for var, family in VARS.items():
        d = tmp_path_factory.mktemp(family)
        subprocess.run([sys.executable, "-I", str(GENERATOR), family, str(d)], check=True)
        out[var] = d
    return out


def test_the_generator_reproduces_every_pinned_digest(generated):
    for var, file, digest, src in lines():
        if src.startswith("generate:"):
            got = hashlib.sha256((generated[var] / file).read_bytes()).hexdigest()
            assert got == digest, f"{var}/{file}: generate.py writes {got}, manifest pins {digest}"


def safetensors_header(path):
    data = path.read_bytes()
    (size,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + size])
    header.pop("__metadata__")
    end = max(t["data_offsets"][1] for t in header.values())
    assert len(data) == 8 + size + end
    return header


def shapes(path):
    header = safetensors_header(path)
    assert all(t["dtype"] == "F32" for t in header.values())
    return {name: t["shape"] for name, t in header.items()}


def test_the_bert_weights_match_the_config_and_carry_the_classifier(generated):
    d = generated["RANK_TEST_MODEL_DIR_BERT"]
    c = json.loads((d / "config.json").read_text())
    h = c["hidden_size"]
    s = shapes(d / "model.safetensors")
    assert s["bert.embeddings.word_embeddings.weight"] == [c["vocab_size"], h]
    assert s["bert.encoder.layer.0.attention.self.query.weight"] == [h, h]
    assert s["bert.pooler.dense.weight"] == [h, h]
    assert s["classifier.weight"] == [1, h]
    assert s["classifier.bias"] == [1]
    assert c["id2label"] == {"0": "LABEL_0"}
    assert c["architectures"] == ["BertForSequenceClassification"]


def test_the_modernbert_base_matches_the_ettin_layout(generated):
    d = generated["RANK_TEST_MODEL_DIR_MODERNBERT"]
    c = json.loads((d / "config.json").read_text())
    h = c["hidden_size"]
    s = shapes(d / "model.safetensors")
    # The real reranker's tensors carry no `model.` prefix (plan, F6); K1 renames them.
    assert s["embeddings.tok_embeddings.weight"] == [c["vocab_size"], h]
    assert s["final_norm.weight"] == [h]
    assert not [n for n in s if n.startswith(("model.", "head.", "classifier."))]
    # The config has `rope_parameters`, as the real one does, not candle's two thetas.
    assert set(c["rope_parameters"]) == {"full_attention", "sliding_attention"}
    assert "global_rope_theta" not in c and "local_rope_theta" not in c


def test_the_modernbert_head_has_the_four_modules(generated):
    d = generated["RANK_TEST_MODEL_DIR_MODERNBERT"]
    h = json.loads((d / "config.json").read_text())["hidden_size"]
    pooling = json.loads((d / "1_Pooling" / "config.json").read_text())
    assert pooling["word_embedding_dimension"] == h
    assert pooling["pooling_mode_cls_token"] is True
    assert pooling["pooling_mode_mean_tokens"] is False
    assert shapes(d / "2_Dense" / "model.safetensors") == {"linear.weight": [h, h]}
    assert shapes(d / "3_LayerNorm" / "model.safetensors") == {
        "norm.weight": [h],
        "norm.bias": [h],
    }
    assert shapes(d / "4_Dense" / "model.safetensors") == {
        "linear.weight": [1, h],
        "linear.bias": [1],
    }
    dense2 = json.loads((d / "2_Dense" / "config.json").read_text())
    dense4 = json.loads((d / "4_Dense" / "config.json").read_text())
    assert (dense2["in_features"], dense2["out_features"], dense2["bias"]) == (h, h, False)
    assert (dense4["in_features"], dense4["out_features"], dense4["bias"]) == (h, 1, True)
    assert json.loads((d / "3_LayerNorm" / "config.json").read_text()) == {"dimension": h}
