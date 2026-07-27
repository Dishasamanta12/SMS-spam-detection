from flask import Flask, request, jsonify, render_template
import joblib
import os

app = Flask(__name__, static_folder='static', template_folder='templates')
model = joblib.load(os.path.join(os.path.dirname(__file__), "model.pkl"))
vectorizer = joblib.load(os.path.join(os.path.dirname(__file__), "vectorizer.pkl"))

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    text = data.get("text","")
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    return jsonify({"prediction": "spam" if pred==1 else "ham"})

@app.route("/", methods=["GET"])
def home():
    return """
    <h2>SMS Spam Classifier (local)</h2>
    <form method="post" action="/predict_form">
      <textarea name="text" rows="4" cols="60"></textarea><br/>
      <button type="submit">Predict</button>
    </form>
    """

@app.route("/predict_form", methods=["POST"])
def predict_form():
    text = request.form.get("text","")
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    return f"<p>Prediction: <b>{'spam' if pred==1 else 'ham'}</b></p><p>Text: {text}</p>"

if __name__ == "__main__":
    app.run(debug=True, port=7860)
