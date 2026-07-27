
SMS Spam Filtering Project
==========================

What is included:
- sms_data.csv : sample SMS dataset (synthetic but realistic).
- model.pkl : trained sklearn LogisticRegression model.
- vectorizer.pkl : TF-IDF vectorizer used to transform text.
- app.py : small Flask app to run locally and test predictions.
- requirements.txt : Python package requirements.
- run_training.py : script to re-train the model from sms_data.csv (optional).

How to run locally:
1. Create a virtual environment and activate it.
2. Install requirements: pip install -r requirements.txt
3. To run the Flask app: python app.py
   Then visit http://127.0.0.1:7860 and try entering messages.
4. To re-train the model from the dataset: run run_training.py (if present).

Notes:
- This project uses a small synthetic dataset for demonstration. For production use,
  replace sms_data.csv with a larger labeled dataset (e.g., the UCI SMS Spam Collection).
- You can use the saved model and vectorizer to serve predictions in production.
"# SMS-spam-detection" 
"# SMS-spam-detection" 
