import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

train, test = pd.read_csv("train.csv"), pd.read_csv("test.csv")

test["language"] = Pipeline([
	("tf-idf", TfidfVectorizer(analyzer="char", ngram_range=(1, 4))),
	("classify", LinearSVC())
]).fit(train.Text, train.language).predict(test.Text)

test[["SampleID", "language"]].to_csv("output.csv", index=False)