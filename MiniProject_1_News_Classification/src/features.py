from sklearn.feature_extraction.text import TfidfVectorizer

def make_tfidf_vectorizer(max_feats: int = 5000, ngrams=(1, 2)):
    return TfidfVectorizer(
        max_features=max_feats,
        ngram_range=ngrams,
        sublinear_tf=True,
        norm="l2",
        min_df=2,
        stop_words=None,
    )
