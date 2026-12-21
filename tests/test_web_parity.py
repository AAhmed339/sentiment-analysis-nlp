"""The browser demo must give the same answers as PyTorch."""

import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from sentiment_nlp.export_web import dequantize, export, numpy_trajectory, quantize
from sentiment_nlp.text import tokenize
from sentiment_nlp.train import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
SENTENCES = [
    "I love this movie!",
    "This film isn't good at all.",
    "an unknownword appears here",
    "awful acting and plot",
]


def test_quantize_roundtrip_is_close():
    w = np.random.default_rng(0).normal(size=(7, 5)).astype(np.float32)
    assert np.abs(dequantize(quantize(w)) - w).max() < np.abs(w).max() / 127 + 1e-6


def test_exported_model_matches_pytorch(small_checkpoint, tmp_path):
    payload = export(small_checkpoint, tmp_path / "model.json")
    model, vocab, _ = load_checkpoint(small_checkpoint)
    for s in SENTENCES:
        ref = model.prefix_probabilities(torch.tensor(vocab.encode(tokenize(s)))).numpy()
        assert np.allclose(numpy_trajectory(payload, s), ref, atol=0.02)


def _run_js(node, model_path, sentences):
    script = (
        "import fs from 'fs';"
        f"import {{ SentimentLSTM, tokenize }} from '{(ROOT / 'docs' / 'lstm.js').as_uri()}';"
        f"const m = new SentimentLSTM(JSON.parse(fs.readFileSync('{model_path}', 'utf8')));"
        f"const s = {json.dumps(sentences)};"
        "console.log(JSON.stringify(s.map(t => ({tokens: tokenize(t), p: m.analyse(t).map(x => x.p)}))));"
    )
    out = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_javascript_matches_python(node, small_checkpoint, tmp_path):
    path = tmp_path / "model.json"
    payload = export(small_checkpoint, path)
    for s, js in zip(SENTENCES, _run_js(node, path, SENTENCES)):
        assert js["tokens"] == tokenize(s)
        assert np.allclose(js["p"], numpy_trajectory(payload, s), atol=1e-4)


def test_published_demo_model_is_consistent(node):
    path = ROOT / "docs" / "model.json"
    payload = json.loads(path.read_text())
    assert payload["format"] == "sentiment-nlp-lstm/1"
    js = _run_js(node, path, SENTENCES[:2])
    for s, r in zip(SENTENCES[:2], js):
        assert np.allclose(r["p"], numpy_trajectory(payload, s), atol=1e-4)
