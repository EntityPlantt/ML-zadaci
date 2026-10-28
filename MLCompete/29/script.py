import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

train, test = pd.read_csv("train.csv"), pd.read_csv("test.csv")

tv = TfidfVectorizer()

test["label"] = LinearSVC().fit(tv.fit_transform(train.text), train.label).predict(tv.transform(test.text))

test[["SampleID", "label"]].to_csv("output.csv", index=False)