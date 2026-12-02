from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

class DenseNewsClassifier:
    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(model_id)
        self.head = LogisticRegression(max_iter=1000, C=1.0)

    def fit(self, texts, labels):
        vecs = self.encoder.encode(texts, batch_size=64, show_progress_bar=False)
        self.head.fit(vecs, labels)

    def predict(self, texts):
        vecs = self.encoder.encode(texts, show_progress_bar=False)
        return self.head.predict(vecs)
