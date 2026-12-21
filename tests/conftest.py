import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import torch

from sentiment_nlp.data import TOY_DATA
from sentiment_nlp.model import LSTMSentiment
from sentiment_nlp.text import Vocab
from sentiment_nlp.train import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def toy_df():
    return pd.DataFrame(TOY_DATA, columns=["text", "label"])


@pytest.fixture
def small_checkpoint(tmp_path, toy_df):
    torch.manual_seed(0)
    vocab = Vocab.build(toy_df["text"])
    model = LSTMSentiment(len(vocab), embed_dim=8, hidden_dim=6, dropout=0.0)
    path = tmp_path / "small.pt"
    save_checkpoint(path, model, vocab, max_len=12)
    return path


@pytest.fixture
def node():
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("node is not installed")
    return exe


def load_json(path):
    return json.loads(Path(path).read_text())
