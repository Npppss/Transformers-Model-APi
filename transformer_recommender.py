from sklearn.base import BaseEstimator, TransformerMixin

class TransformerRecommender(BaseEstimator, TransformerMixin):
    def __init__(self, model, vectorizer):
        self.model = model
        self.vectorizer = vectorizer

    def fit(self, X, y=None):
        X_vect = self.vectorizer.fit_transform(X)
        self.model.fit(X_vect, y)
        return self

    def predict(self, X):
        X_vect = self.vectorizer.transform(X)
        return self.model.predict(X_vect)
