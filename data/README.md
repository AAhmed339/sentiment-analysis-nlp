# Data

The Rotten Tomatoes sentence-polarity corpus is downloaded on demand and is not stored in this repository:

```bash
python -m sentiment_nlp.train --download
```

Files land in `data/rotten_tomatoes/{train,validation,test}.parquet` (8,530 / 1,066 / 1,066 sentences, balanced).
Source: Bo Pang and Lillian Lee, "Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales", ACL 2005, distributed through the Hugging Face dataset `cornell-movie-review-data/rotten_tomatoes`.
