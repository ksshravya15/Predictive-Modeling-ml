import joblib
import pandas as pd

model = joblib.load("../models/random_forest_model.pkl")

sample = pd.DataFrame({
    "Pclass":[3],
    "Age":[24],
    "SibSp":[0],
    "Parch":[0],
    "Fare":[7.25],
    "Sex_male":[1],
    "Embarked_Q":[0],
    "Embarked_S":[1]
})

prediction = model.predict(sample)

print(prediction)