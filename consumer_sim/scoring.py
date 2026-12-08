"""Local mean-pooled sentence embeddings and a versioned purchase-intent scale."""

import hashlib
import json
from pathlib import Path

from .protocol import compact, digest
from .storage import get

ANCHORS = {
    "language": "English",
    "dimension_id": "purchase_intent",
    "groups": [
        [
            "I definitely would not buy this.",
            "I probably would not buy this.",
            "I am undecided about buying this.",
            "I probably would buy this.",
            "I definitely would buy this.",
        ],
        [
            "I have no intention of purchasing it.",
            "I lean against purchasing it.",
            "I am on the fence about purchasing it.",
            "I am inclined to purchase it.",
            "I intend to purchase it.",
        ],
    ],
}


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_anchors(path, language):
    anchors = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else ANCHORS
    if (
        not isinstance(anchors, dict)
        or anchors.get("language") != language
        or anchors.get("dimension_id") != "purchase_intent"
    ):
        raise ValueError("provide purchase_intent anchors matching the frozen language")
    groups = anchors.get("groups")
    if (
        not isinstance(groups, list)
        or not groups
        or any(
            not isinstance(g, list)
            or len(g) != 5
            or any(not isinstance(a, str) or not a.strip() for a in g)
            for g in groups
        )
    ):
        raise ValueError("each anchor group needs five ordered sentences")
    return anchors


class Encoder:
    def __init__(self, folder):
        import numpy as np
        import onnxruntime as ort
        import tokenizers

        tokenizer = folder / "tokenizer.json"
        model = folder / "model_quantized.onnx"
        self.identity = dict(
            model_sha256=file_hash(model),
            tokenizer_sha256=file_hash(tokenizer),
            onnxruntime=ort.__version__,
            tokenizers=tokenizers.__version__,
            numpy=np.__version__,
            pooling="masked_mean",
            batch_size=1,
            max_tokens=256,
        )
        self.tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {v.name for v in self.session.get_inputs()}

    def encode(self, texts):
        import numpy as np

        # Dynamic quantization can depend on other texts in a batch. Encode distinct texts alone.
        cache = {}
        for text in dict.fromkeys(texts):
            e = self.tokenizer.encode(text)
            mask = np.array([e.attention_mask], dtype=np.int64)
            inputs = dict(
                input_ids=np.array([e.ids], dtype=np.int64),
                attention_mask=mask,
                token_type_ids=np.array([e.type_ids], dtype=np.int64),
            )
            hidden = self.session.run(["last_hidden_state"], {k: inputs[k] for k in self.inputs})[0]
            cache[text] = (hidden[0] * mask[0, :, None]).sum(axis=0) / mask.sum(), bool(
                e.overflowing
            )
        return np.stack([cache[t][0] for t in texts]), [cache[t][1] for t in texts]


def measure(vector, anchors):
    import numpy as np

    norms = np.linalg.norm(vector) * np.linalg.norm(anchors, axis=2)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-12):
        return dict(status="unscorable", review_reason="invalid_vector")
    sims = (anchors @ vector) / norms
    shifted = sims - sims.min(axis=1, keepdims=True)
    denom = shifted.sum(axis=1, keepdims=True)
    if not np.isfinite(sims).all() or np.any(denom <= 1e-10):
        return dict(status="unscorable", review_reason="flat_similarity")
    weights = (shifted / denom).mean(axis=0)
    return dict(
        status="scored",
        similarities=sims.tolist(),
        weights_1_to_5=weights.tolist(),
        mean_score=float(weights @ np.arange(1, 6)),
        review_reason=None,
    )


def prepare(folder, anchors):
    import numpy as np

    enc = Encoder(folder)
    spec = dict(
        algorithm="cosine-shift-min-mean-v1",
        embedding=enc.identity,
        anchors=anchors,
        review_rules="literal-english-conditional-or-missing-v1",
    )
    version = digest(spec)
    vecs, truncated = enc.encode([s for group in anchors["groups"] for s in group])
    if any(truncated):
        raise ValueError("anchor sentence exceeds encoder limit")
    vectors = np.asarray(vecs).reshape(len(anchors["groups"]), 5, -1)
    return enc, vectors, spec, version


def rate(text, vec, trunc, vectors, language):
    result = (
        measure(vec, vectors) if not trunc else dict(status="unscorable", review_reason="truncated")
    )
    if result["status"] == "scored" and language == "English":
        words = " " + text.lower() + " "
        if any(
            w in words for w in ("need more information", "not enough information", "can't tell")
        ):
            return dict(
                status="unscorable",
                review_reason="information_missing",
                similarities=result["similarities"],
            )
        if " if " in words or "unless " in words:
            result["review_reason"] = "conditional_language"
    return result


def check_scale(folder, corpus):
    enc, vectors, _, version = prepare(folder, ANCHORS)
    examples = [
        json.loads(line)
        for line in corpus.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    vecs, flags = enc.encode([row["text"] for row in examples])
    for row, vec, trunc in zip(examples, vecs, flags, strict=True):
        outcome = rate(row["text"], vec, trunc, vectors, ANCHORS["language"])
        bounds = row["expected_mean_range"]
        value = outcome.get("mean_score")
        row.update(
            mean_score=value,
            review_reason=outcome["review_reason"],
            within_expected=(
                value is None
                if bounds is None
                else value is not None and bounds[0] <= value <= bounds[1]
            ),
        )
    return dict(scorer_version=version, examples=examples)


def score(db, folder, anchor_file=None):
    anchors = load_anchors(anchor_file, get(db, "manifest")["protocol"]["language"])
    enc, vectors, spec, version = prepare(folder, anchors)
    with db:
        db.execute(
            "INSERT OR IGNORE INTO scorers VALUES (?,?)",
            (version, compact(dict(version=version, **spec))),
        )
    rows = db.execute(
        "SELECT a.attempt_id,a.answer FROM attempts a WHERE a.status='success' AND "
        "NOT EXISTS (SELECT 1 FROM scores z WHERE z.response_id=a.attempt_id "
        "AND scorer_version=?) ORDER BY a.attempt_id",
        (version,),
    )
    added = 0
    while batch := rows.fetchmany(32):
        vecs, truncated = enc.encode([r["answer"] for r in batch])
        with db:
            for r, vec, trunc in zip(batch, vecs, truncated, strict=True):
                result = rate(r["answer"], vec, trunc, vectors, anchors["language"])
                data = dict(
                    response_id=r["attempt_id"],
                    dimension_id="purchase_intent",
                    scorer_version=version,
                    **result,
                )
                db.execute(
                    "INSERT INTO scores VALUES (?,?,?)", (r["attempt_id"], version, compact(data))
                )
                added += 1
    return dict(scorer_version=version, new_rows=added)
