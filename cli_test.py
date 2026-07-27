from joblib import load

# Load model and vectorizer
vec = load("vectorizer.pkl")
model = load("model.pkl")

print("\n🔍 SMS Spam Detector (Live Mode)")
print("Type 'exit' to stop.\n")

while True:
    text = input("Enter message: ")

    # Exit condition
    if text.lower().strip() == "exit":
        print("\nProgram stopped.")
        break

    # Transform and predict
    text_vec = vec.transform([text])
    p = model.predict(text_vec)[0]

    # Output result
    if p == 1:
        print("Result: 🛑 SPAM\n")
    else:
        print("Result: ✅ HAM (Not Spam)\n")
