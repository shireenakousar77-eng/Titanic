import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle

# Dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
data = pd.read_csv(url)

# Preprocessing
data = data[['Pclass', 'Sex', 'Age', 'Survived']]
data['Sex'] = data['Sex'].map({'male': 1, 'female': 0})
data['Age'].fillna(data['Age'].mean(), inplace=True)

X = data[['Pclass', 'Sex', 'Age']]
y = data['Survived']

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X, y)

# Save model
pickle.dump(model, open('titanic_model.pkl', 'wb'))

print("✅ Model trained and saved as titanic_model.pkl")