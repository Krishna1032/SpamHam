import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Bagging Classifier**
from sklearn.ensemble import BaggingClassifier

# Naive Bayes**
from sklearn.naive_bayes import GaussianNB

# Support Vector Machine
from sklearn.svm import SVC

# Multi-layer Preceptron Neural Network
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score


class SpamClassifier:
    def __init__(self, file_path="mail_data.csv"):
        self.df = pd.read_csv(file_path)
        self.data = self.clean_data()

    def clean_data(self):
        data = self.df.dropna()
        data.loc[
            data["Category"] == "spam", "Category"
        ] = 1  # Change 'spam' to 1 (positive class)
        data.loc[
            data["Category"] == "ham", "Category"
        ] = 0  # Change 'ham' to 0 (negative class)
        data["Category"] = data["Category"].astype(int)  # Convert to integer type
        return data

    def split_data(self, test_size=0.2, random_state=3):
        X = self.data["Message"]
        Y = self.data["Category"]
        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=test_size, random_state=random_state
        )
        return X_train, X_test, Y_train, Y_test

    def vectorize_text(
        self, X_train, X_test, min_df=1, stop_words="english", lowercase=True
    ):
        feature_extraction = TfidfVectorizer(
            min_df=min_df, stop_words=stop_words, lowercase=lowercase
        )
        X_train_features = feature_extraction.fit_transform(X_train)
        X_test_features = feature_extraction.transform(X_test)
        return X_train_features, X_test_features, feature_extraction

    def train_logistic_regression(self, X_train_features, Y_train):
        model = LogisticRegression()
        model.fit(X_train_features, Y_train)
        return model

    def train_decision_tree(self, X_train_features, Y_train, random_state=1):
        model = DecisionTreeClassifier(random_state=random_state)
        model.fit(X_train_features, Y_train)
        return model

    def train_random_forest(self, X_train_features, Y_train, random_state=1):
        model = RandomForestClassifier(random_state=random_state)
        model.fit(X_train_features, Y_train)
        return model

    def train_bagging_classifier(self, X_train_features, Y_train, random_state=1):
        model = BaggingClassifier(random_state=random_state)
        model.fit(X_train_features, Y_train)
        return model

    def train_GaussianNB(self, X_train_features, Y_train):
        model = GaussianNB()
        X_train_array = X_train_features.toarray()
        model.fit(X_train_array, Y_train)
        return model

    def train_svm(self, X_train_features, Y_train, random_state=1):
        model = SVC(kernel="linear", random_state=42)
        model.fit(X_train_features, Y_train)
        return model
    
    def train_mlp(self, X_train_feature, Y_train):
        model = MLPClassifier()
        model.fit(X_train_feature, Y_train)
        return model

    def calculate_metrics(self, model, X_test_features, Y_test):
        prediction = model.predict(X_test_features)
        accuracy = accuracy_score(Y_test, prediction)
        precision = precision_score(Y_test, prediction)
        recall = recall_score(Y_test, prediction)
        return accuracy, precision, recall

    def predict_and_display(self, model, input_data_features, feature_extraction):
        if isinstance(input_data_features, str):
            # If the input data is a string, assume it's a single text sample
            input_data_features = feature_extraction.transform([input_data_features])

        input_data_array = input_data_features.toarray()
        prediction = model.predict(input_data_array)
        result = (
            "ham" if prediction[0] == 0 else "spam"
        )  # Reverse the encoding for display
        return result

    
