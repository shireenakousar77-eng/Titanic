from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
model = pickle.load(open('titanic_model.pkl', 'rb'))

# Home route
@app.route('/')
def home():
    return render_template('index.html')


# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from form
        pclass = int(request.form['pclass'])
        sex = int(request.form['sex'])
        age = float(request.form['age'])

        # Convert input to DataFrame (fix warning issue)
        input_data = pd.DataFrame([[pclass, sex, age]],
                                  columns=['Pclass', 'Sex', 'Age'])

        # Prediction
        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)[0][1]

        # Result
        result = "🟢 Survived" if prediction[0] == 1 else "🔴 Not Survived"

        return render_template(
            'index.html',
            prediction_text=result,
            prob=f"Survival Chance: {round(probability*100, 2)}%"
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error: {str(e)}"
        )


# Run app
if __name__ == "__main__":
    app.run(debug=True)