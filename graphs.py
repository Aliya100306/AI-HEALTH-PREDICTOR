import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("dataset.csv")

# ---- Diabetes Outcome Graph ----
plt.figure()
data["Outcome"].value_counts().plot(kind="bar")
plt.title("Diabetes Outcome Distribution")
plt.xlabel("Outcome")
plt.ylabel("Count")

plt.savefig("static/diabetes_graph.png")


# ---- Age Distribution Graph ----
plt.figure()
data["Age"].plot(kind="hist", bins=10)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

plt.savefig("static/age_graph.png")

print("Graphs generated successfully!")