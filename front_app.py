from flask import Flask, render_template, request
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Run once if not downloaded
# nltk.download('stopwords')

app = Flask(__name__, template_folder="templates", static_folder="static")

# Load model and vectorizer (from SAME training)
model = joblib.load("Fake_Real_news_predictor.pkl")
tfidf = joblib.load("tfidf_Vectorizer.pkl")

# SAME preprocessing as training
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    news = ""

    if request.method == "POST":
        news = request.form["news"]

        cleaned_news = clean_text(news)
        vector = tfidf.transform([cleaned_news])

        pred = model.predict(vector)[0]

        # ✅ CORRECT LABEL LOGIC (from your notebook)
        if pred == 1:
            result = "REAL NEWS"
        else:
            result = "FAKE NEWS"

    return render_template("index.html", result=result, news=news)

if __name__ == "__main__":
    app.run(debug=True)
