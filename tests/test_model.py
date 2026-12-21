import numpy as np
import torch

from sentiment_nlp.baseline import build_baseline
from sentiment_nlp.model import LSTMSentiment
from sentiment_nlp.text import Vocab, pad_or_truncate, tokenize
from sentiment_nlp.train import TextDataset, main


def test_prediction_does_not_depend_on_padding(toy_df):
    torch.manual_seed(0)
    vocab = Vocab.build(toy_df["text"])
    model = LSTMSentiment(len(vocab), 16, 16, dropout=0.0).eval()
    ids = vocab.encode(tokenize("i love this movie"))
    short = torch.tensor([pad_or_truncate(ids, 5)])
    long = torch.tensor([pad_or_truncate(ids, 40)])
    lengths = torch.tensor([len(ids)])
    assert torch.allclose(model(short, lengths), model(long, lengths), atol=1e-6)


def test_last_prefix_probability_matches_forward(toy_df):
    torch.manual_seed(1)
    vocab = Vocab.build(toy_df["text"])
    model = LSTMSentiment(len(vocab), 16, 16, dropout=0.0).eval()
    ids = vocab.encode(tokenize("what a great experience"))
    traj = model.prefix_probabilities(torch.tensor(ids))
    full = torch.softmax(model(torch.tensor([ids]), torch.tensor([len(ids)])), 1)[0, 1]
    assert traj.shape == (len(ids),)
    assert torch.isclose(traj[-1], full, atol=1e-6)


def test_dataset_never_yields_zero_length(toy_df):
    vocab = Vocab.build(toy_df["text"])
    ds = TextDataset(["!!!"], [1], vocab, max_len=4)
    ids, length, label = ds[0]
    assert length.item() == 1 and ids.tolist() == [1, 0, 0, 0]


def test_toy_training_learns_the_notebook_examples():
    history = main(["--toy", "--epochs", "40"])["history"]
    assert history[-1]["train_acc"] == 1.0
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_tfidf_baseline_separates_clear_cases(toy_df):
    # Repeat the toy set so every word passes the min_df=2 filter.
    twice = toy_df.loc[toy_df.index.repeat(2)]
    pipe = build_baseline().fit(twice["text"], twice["label"])
    probs = pipe.predict_proba(["i love this wonderful film", "terrible and horrible"])[:, 1]
    assert probs[0] > 0.5 > probs[1]
    assert np.isfinite(probs).all()
