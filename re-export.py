import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer

# Ini class TransformerRecommender yang sama kayak waktu training
class TransformerRecommender:
    def __init__(self, model, vectorizer):
        self.model = model
        self.vectorizer = vectorizer

    def predict(self, text):
        X = self.vectorizer.transform([text])
        return self.model.predict(X)[0]

# Misal kamu udah punya model dan vectorizer hasil training
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Bungkus ke dalam class
recommender = TransformerRecommender(model, vectorizer)

# Simpan ulang ke file yang akan digunakan di FastAPI
with open("transformer_recommender.pkl", "wb") as f:
    pickle.dump(recommender, f)

print("✅ Model berhasil dibungkus ulang dan disimpan sebagai transformer_recommender.pkl")
