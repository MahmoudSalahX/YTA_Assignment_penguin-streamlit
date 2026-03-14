import joblib

def predict(data):
    clf = joblib.load("penguin_clf.pkl")
    return clf.predict(data)
