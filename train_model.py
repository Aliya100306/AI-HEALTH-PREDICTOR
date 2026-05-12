import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# load dataset
data = pd.read_csv("dataset.csv")

X = data.drop("Outcome", axis=1)
y = data["Outcome"]

# split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# train model
model = LogisticRegression()
model.fit(X_train, y_train)

# predictions
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Diabetes Model Accuracy:", accuracy)

# save model
pickle.dump(model, open("model.pkl", "wb"))