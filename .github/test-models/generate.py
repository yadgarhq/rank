"""Write a tiny random-weight cross-encoder for one model family (recall P13, ADR-1659).

    python3 -E -s .github/test-models/generate.py <bert|modernbert> <dir>

The shared `ci-pr.yaml` `test` job runs this for each `generate:<family>` line in
`.github/test-models/manifest`, then checks every file it wrote against that
line's SHA-256 with `sha256sum -c`. So the output must be byte-identical on
every run: the standard library alone, one seed per file, and
`random.Random.random()`, the one method whose sequence Python guarantees for a
seed across versions.

WHY GENERATED AND NOT FETCHED (O-R7, decided under ADR-1804; the same ruling as
yadgarhq/embed#11). No public tiny-random checkpoint of either family carries a
licence, and every `cross-encoder/*` checkpoint carries MS MARCO training
(#1342). Nothing from those repositories is fetched or used. Only the weights,
the configs and the head modules are generated here. The tokenizer files are the
base models' own, fetched by pinned URL at a fixed revision, both Apache-2.0:
`google-bert/bert-base-uncased` for the BERT family and
`answerdotai/ModernBERT-base` for the ModernBERT family.

THE SHAPE IS THE REAL MODEL'S ARCHITECTURE, SHRUNK. The vocabulary is the real
one, so the fetched tokenizer's ids index this embedding table. Hidden size 32
keeps each file small; at the real 384 the embedding table alone is 47 MB.

`bert` is a `BertForSequenceClassification` checkpoint: the encoder under
`bert.`, the pooler, and `classifier.*` with one label. candle-transformers
0.11.1 `BertModel` loads the `bert.` prefix itself; the pooler and the
classifier are the hand-written head (plan F6).

`modernbert` mirrors the real reranker (`ettin-reranker-32m-v1`, ADR-1656), a
sentence-transformers pipeline of five parts (plan F6):
- `model.safetensors` holds the ModernBERT base with NO `model.` prefix, so K1's
  tensor-name adapter (`VarBuilder::rename_f`) has something to rename;
- `config.json` carries `rope_parameters` and `classifier_pooling: "mean"`, as
  the real one does, so K1's config adapter has something to map, and the
  pooling that counts is `1_Pooling`'s (CLS);
- `1_Pooling`, `2_Dense` (hidden to hidden, GELU, no bias), `3_LayerNorm` and
  `4_Dense` (hidden to 1, bias) are each their own directory, with the tensor
  names sentence-transformers writes (`linear.weight`, `norm.weight`).
"""

import json
import random
import struct
import sys
from pathlib import Path

SCALE = 0.04  # weights are uniform in [-0.02, 0.02)

BERT = {
    "seed": 1359,
    "config": {
        "architectures": ["BertForSequenceClassification"],
        "attention_probs_dropout_prob": 0.1,
        "hidden_act": "gelu",
        "hidden_dropout_prob": 0.1,
        "hidden_size": 32,
        "id2label": {"0": "LABEL_0"},
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "label2id": {"LABEL_0": 0},
        "layer_norm_eps": 1e-12,
        "max_position_embeddings": 512,
        "model_type": "bert",
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
        "type_vocab_size": 2,
        "vocab_size": 30522,
    },
}

MODERNBERT = {
    "seed": 760,
    "config": {
        "architectures": ["ModernBertForSequenceClassification"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 50281,
        "classifier_pooling": "mean",
        "cls_token_id": 50281,
        "eos_token_id": 50282,
        "global_attn_every_n_layers": 3,
        "hidden_activation": "gelu",
        "hidden_size": 32,
        "id2label": {"0": "LABEL_0"},
        "intermediate_size": 64,
        "label2id": {"LABEL_0": 0},
        "layer_norm_eps": 1e-05,
        "local_attention": 128,
        "max_position_embeddings": 512,
        "mlp_bias": False,
        "model_type": "modernbert",
        "norm_bias": False,
        "norm_eps": 1e-05,
        "num_attention_heads": 2,
        "num_hidden_layers": 3,
        "pad_token_id": 50283,
        "rope_parameters": {
            "full_attention": {"rope_theta": 160000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
        "sep_token_id": 50282,
        "vocab_size": 50368,
    },
}


def bert_tensors(c):
    """(name, shape, kind) in load order; kind is rand, ones or zeros."""
    h, i = c["hidden_size"], c["intermediate_size"]
    out = [
        ("bert.embeddings.word_embeddings.weight", [c["vocab_size"], h], "rand"),
        ("bert.embeddings.position_embeddings.weight", [c["max_position_embeddings"], h], "rand"),
        ("bert.embeddings.token_type_embeddings.weight", [c["type_vocab_size"], h], "rand"),
        ("bert.embeddings.LayerNorm.weight", [h], "ones"),
        ("bert.embeddings.LayerNorm.bias", [h], "zeros"),
    ]
    for n in range(c["num_hidden_layers"]):
        p = f"bert.encoder.layer.{n}."
        for lin, o, k in (
            ("attention.self.query", h, h),
            ("attention.self.key", h, h),
            ("attention.self.value", h, h),
            ("attention.output.dense", h, h),
            ("intermediate.dense", i, h),
            ("output.dense", h, i),
        ):
            out.append((p + lin + ".weight", [o, k], "rand"))
            out.append((p + lin + ".bias", [o], "zeros"))
            if lin in ("attention.output.dense", "output.dense"):
                ln = p + lin.rsplit(".", 1)[0] + ".LayerNorm"
                out.append((ln + ".weight", [h], "ones"))
                out.append((ln + ".bias", [h], "zeros"))
    out += [
        ("bert.pooler.dense.weight", [h, h], "rand"),
        ("bert.pooler.dense.bias", [h], "zeros"),
        ("classifier.weight", [1, h], "rand"),
        ("classifier.bias", [1], "zeros"),
    ]
    return out


def modernbert_tensors(c):
    """The base, named as the real checkpoint names it: no `model.` prefix."""
    h, i = c["hidden_size"], c["intermediate_size"]
    out = [
        ("embeddings.tok_embeddings.weight", [c["vocab_size"], h], "rand"),
        ("embeddings.norm.weight", [h], "ones"),
    ]
    for n in range(c["num_hidden_layers"]):
        p = f"layers.{n}."
        if n > 0:  # layer 0's attention norm is an identity, as in ModernBERT-base
            out.append((p + "attn_norm.weight", [h], "ones"))
        out.append((p + "attn.Wqkv.weight", [3 * h, h], "rand"))
        out.append((p + "attn.Wo.weight", [h, h], "rand"))
        out.append((p + "mlp_norm.weight", [h], "ones"))
        out.append((p + "mlp.Wi.weight", [2 * i, h], "rand"))
        out.append((p + "mlp.Wo.weight", [h, i], "rand"))
    out.append(("final_norm.weight", [h], "ones"))
    return out


def tensor_bytes(rng, shape, kind):
    count = 1
    for d in shape:
        count *= d
    if kind == "ones":
        values = [1.0] * count
    elif kind == "zeros":
        values = [0.0] * count
    else:
        values = [(rng.random() - 0.5) * SCALE for _ in range(count)]
    return struct.pack(f"<{count}f", *values)


def safetensors(seed, tensors):
    """A safetensors file: u64 header length, JSON header, then F32 data."""
    rng = random.Random(seed)
    header, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
    for name, shape, kind in tensors:
        blob = tensor_bytes(rng, shape, kind)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    head += b" " * (-len(head) % 8)  # the data starts 8-byte aligned
    return struct.pack("<Q", len(head)) + head + b"".join(blobs)


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_bert(out):
    seed, c = BERT["seed"], BERT["config"]
    put_json(out / "config.json", c)
    (out / "model.safetensors").write_bytes(safetensors(seed, bert_tensors(c)))


def write_modernbert(out):
    seed, c = MODERNBERT["seed"], MODERNBERT["config"]
    h = c["hidden_size"]
    put_json(out / "config.json", c)
    (out / "model.safetensors").write_bytes(safetensors(seed, modernbert_tensors(c)))
    put_json(
        out / "1_Pooling" / "config.json",
        {
            "word_embedding_dimension": h,
            "pooling_mode_cls_token": True,
            "pooling_mode_mean_tokens": False,
            "pooling_mode_max_tokens": False,
            "pooling_mode_mean_sqrt_len_tokens": False,
        },
    )
    modules = (
        (
            "2_Dense",
            {
                "in_features": h,
                "out_features": h,
                "bias": False,
                "activation_function": "torch.nn.modules.activation.GELU",
            },
            [("linear.weight", [h, h], "rand")],
        ),
        (
            "3_LayerNorm",
            {"dimension": h},
            [("norm.weight", [h], "ones"), ("norm.bias", [h], "zeros")],
        ),
        (
            "4_Dense",
            {
                "in_features": h,
                "out_features": 1,
                "bias": True,
                "activation_function": "torch.nn.modules.linear.Identity",
            },
            [("linear.weight", [1, h], "rand"), ("linear.bias", [1], "zeros")],
        ),
    )
    for n, (name, config, tensors) in enumerate(modules, start=1):
        put_json(out / name / "config.json", config)
        (out / name / "model.safetensors").write_bytes(safetensors(seed + n, tensors))


FAMILIES = {"bert": write_bert, "modernbert": write_modernbert}


def main(argv):
    if len(argv) != 3 or argv[1] not in FAMILIES:
        sys.exit(f"usage: generate.py <{'|'.join(FAMILIES)}> <dir>")
    out = Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    FAMILIES[argv[1]](out)


if __name__ == "__main__":
    main(sys.argv)
