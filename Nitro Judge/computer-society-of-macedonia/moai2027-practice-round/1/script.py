import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

train, test = pd.read_csv("train_data.csv"), pd.read_csv("test_data.csv")
soiltypes_train = train.Soil_Type.value_counts()

pred = make_pipeline(
	make_column_transformer(
		(StandardScaler(), [i for i in test.columns[1:] if test.dtypes[i] != "str"]),
		(OneHotEncoder(), [i for i in test.columns[1:] if test.dtypes[i] == "str"]),
	),
	HistGradientBoostingClassifier(max_iter=5000)
).fit(train, train.Suitability).predict(test)

pd.DataFrame({
	"subtaskID": [1] * len(test) + [2] * len(test) + [3] * len(test) + [4] * len(test) + [5] * len(test),
	"datapointID": test.ID.tolist() * 5,
	"answer": [
		*(.4 * test.Nitrogen + .3 * test.Phosphorus + .3 * test.Potassium),
		*test.pH.map(lambda x: "Acid" if x < 6 else "Neutral" if x <= 7.5 else "Alkaline"),
		*(test.Moisture > train.Moisture.median()).astype(int),
		*(test.Soil_Type.map(lambda x: soiltypes_train[x])),
		*pred
	]
}).to_csv("submission.csv", index=False)