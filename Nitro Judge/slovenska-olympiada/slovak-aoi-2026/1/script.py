import pandas as pd
from sklearn import pipeline, compose, preprocessing, linear_model

train, test = pd.read_csv("train_data.csv"), pd.read_csv("test_data.csv")

pred = pipeline.Pipeline([
	("prep", compose.ColumnTransformer([("scale", preprocessing.StandardScaler(), test.columns[1:])])),
	("model", linear_model.RidgeClassifier())
]).fit(train, train.Class).predict(test)

pd.DataFrame({
	"subtaskID": [1] * len(test),
	"datapointID": test.datapointID,
	"answer": pred
}).to_csv("output.csv", index=False)