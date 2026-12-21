import pytest

from sentiment_nlp.text import PAD_TOKEN, UNK_TOKEN, Vocab, pad_or_truncate, tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Fantastic acting!!! and plot.") == ["fantastic", "acting", "and", "plot"]


def test_tokenize_keeps_negation_as_a_word():
    assert tokenize("It isn't good, it wasn\u2019t fun") == ["it", "is", "not", "good", "it", "was", "not", "fun"]


def test_tokenize_rejects_non_strings():
    with pytest.raises(TypeError):
        tokenize(None)


def test_vocab_reserves_pad_and_unk_and_orders_by_frequency():
    vocab = Vocab.build(["good good bad", "good film"])
    assert vocab.itos[:3] == [PAD_TOKEN, UNK_TOKEN, "good"]
    assert vocab.encode(["good", "never-seen"]) == [2, 1]


def test_vocab_min_freq_and_max_size():
    vocab = Vocab.build(["a a b c"], min_freq=2)
    assert "a" in vocab and "b" not in vocab
    assert len(Vocab.build(["a b c d e"], max_size=4)) == 4


def test_vocab_rejects_invalid_lists():
    with pytest.raises(ValueError):
        Vocab(["x", "y"])
    with pytest.raises(ValueError):
        Vocab([PAD_TOKEN, UNK_TOKEN, "a", "a"])


def test_pad_or_truncate():
    assert pad_or_truncate([5, 6], 4) == [5, 6, 0, 0]
    assert pad_or_truncate([1, 2, 3, 4, 5], 3) == [1, 2, 3]
    with pytest.raises(ValueError):
        pad_or_truncate([1], 0)
