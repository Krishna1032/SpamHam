import streamlit as st
from spam_classifier import SpamClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from email_extract import parse_email  # Assuming you have a function to parse email
from utils import load_lottie
from streamlit_lottie import st_lottie

st.set_page_config(page_title="Classifier", page_icon=":ninja:", layout="wide")

st.title("Email Classifier With Machine Learning")


def main():
    spam_classifier = SpamClassifier()

    X_train, X_test, Y_train, Y_test = spam_classifier.split_data()

    # Vectorize text
    (
        X_train_features,
        X_test_features,
        feature_extraction,
    ) = spam_classifier.vectorize_text(X_train, X_test)

    # Train models (you can skip this if you have already trained the models)

    # Load trained models
    logistic_regression_model = spam_classifier.train_logistic_regression(
        X_train_features, Y_train
    )
    decision_tree_model = spam_classifier.train_decision_tree(X_train_features, Y_train)
    random_forest_model = spam_classifier.train_random_forest(X_train_features, Y_train)
    bagging_classifier_model = spam_classifier.train_bagging_classifier(X_train_features, Y_train)
    GaussianNB_model = spam_classifier.train_GaussianNB(X_train_features, Y_train)
    svm_model = spam_classifier.train_svm(X_train_features, Y_train)
    mlp_model = spam_classifier.train_mlp(X_train_features,Y_train)

    with st.container():
        st.write("---")

        # Input text box
        user_input = st.text_area(
            "Enter the text message:", placeholder="Enter the text message:"
        )
        st.write("##")

        col1, col2 = st.columns([3, 1])

        with col1:
            # Predictions
            if st.button("Logistic Regression"):
                input_data_features = feature_extraction.transform([user_input])
                result = spam_classifier.predict_and_display(
                    logistic_regression_model, input_data_features, feature_extraction
                )
                st.success(f"Prediction (Logistic Regression): {result}")

            if st.button("Bagging Classifier"):
                input_data_features = feature_extraction.transform([user_input])
                result = spam_classifier.predict_and_display(
                    bagging_classifier_model, input_data_features, feature_extraction
                )
                st.success(f"Prediction (Bagging Classifier): {result}")

            if st.button("Random Forest"):
                input_data_features = feature_extraction.transform([user_input])
                result = spam_classifier.predict_and_display(
                    random_forest_model, input_data_features, feature_extraction
                )
                st.success(f"Prediction (Random Forest): {result}")

            if st.button("Decision Tree"):
                input_data_features = feature_extraction.transform([user_input])
                result = spam_classifier.predict_and_display(
                    decision_tree_model, input_data_features, feature_extraction
                )
                st.success(f"Prediction (Decision Tree): {result}")

            # Evaluate the model on the test set
            # decision_tree_predict = decision_tree_model.predict(X_test_features)
            # accuracy = accuracy_score(Y_test, Y_test_predicted)
            # precision = precision_score(Y_test, Y_test_predicted)
            # recall = recall_score(Y_test, Y_test_predicted)

            # # Display metrics
            # st.info(f"Accuracy (Decision Tree): {accuracy:.2f}")
            # st.info(f"Precision Decision Tree): {precision:.2f}")
            # st.info(f"Recall (Decision Tree): {recall:.2f}")

            if st.button("Naive Bays"):
                input_data_features = feature_extraction.transform([user_input])
                result = spam_classifier.predict_and_display(
                    GaussianNB_model, input_data_features, feature_extraction
                )
                st.success(f"Prediction (Naive Bays): {result}")

            if st.button("SVM"):
                input_data_features = feature_extraction.transform([user_input])
                result = spam_classifier.predict_and_display(
                    svm_model, input_data_features, feature_extraction
                )
                st.success(f"Prediction (SVM): {result}")

            if st.button("MLP"):
                input_data_features = feature_extraction.transform([user_input])
                result = spam_classifier.predict_and_display(
                    mlp_model, input_data_features, feature_extraction
                )
                st.success(f"Prediction (MLP): {result}")

            def prediction_status(model):
                prediction = model.predict(X_test_features.toarray())
                accuracy = accuracy_score(Y_test, prediction)
                precision = precision_score(Y_test, prediction)
                recall = recall_score(Y_test, prediction)
                return accuracy, precision, recall
            
            #print (prediction_status(decision_tree_model))
            #print (prediction_status(random_forest_model))
            #print (prediction_status(GaussianNB_model))
            #print (prediction_status(svm_model))
            #print (prediction_status(mlp_model))
            #print (prediction_status(logistic_regression_model))
            #print (prediction_status(bagging_classifier_model))

        with col2:
            lottie_animation = load_lottie("./animation/classifier.json")
            st_lottie(lottie_animation, height=300, width=300, key="email")

    with st.container():
        st.write("---")

        # File uploader
        uploaded_file = st.file_uploader(
            "Upload an EML or TXT file", type=["eml", "txt"]
        )

        if uploaded_file is not None:
            # Display uploaded file
            st.success("File Uploaded Successfully!")

            # Parse email or text based on file type

            email_data = parse_email(uploaded_file)

            subject_text = (
                email_data["Subject"].decode("utf-8")
                if isinstance(email_data["Subject"], bytes)
                else email_data["Subject"]
            )
            body_text = (
                email_data["Body"].decode("utf-8")
                if isinstance(email_data["Body"], bytes)
                else email_data["Body"]
            )
            image_text = (
                email_data["Image_text"].decode("utf-8")
                if isinstance(email_data["Image_text"], bytes)
                else email_data["Image_text"]
            )
            html_text = (
                email_data["HTML_text"].decode("utf-8")
                if isinstance(email_data["HTML_text"], bytes)
                else email_data["HTML_text"]
            )

            email_text = (
                subject_text + " " + body_text + " " + image_text + " " + html_text
            )

            if st.button("Logistic Regression", key="logistic_regression"):
                input_data_features = feature_extraction.transform([email_text])
                result = spam_classifier.predict_and_display(
                    logistic_regression_model, email_text, feature_extraction
                )
                st.success(f"Prediction (Logistic Regression): {result}")
            
            if st.button("Bagging Classifier", key="bagging_classifier"):
                input_data_features = feature_extraction.transform([email_text])
                result = spam_classifier.predict_and_display(
                    bagging_classifier_model, email_text, feature_extraction
                )
                st.success(f"Prediction (Bagging Classifier): {result}")

            if st.button("Random Forest", key = "random_forest"):
                input_data_features = feature_extraction.transform([email_text])
                result = spam_classifier.predict_and_display(
                    random_forest_model, email_text, feature_extraction
                )
                st.success(f"Prediction (Random Forest): {result}")

            if st.button("Decision Tree", key="decision_tree"):
                input_data_features = feature_extraction.transform([email_text])
                result = spam_classifier.predict_and_display(
                    decision_tree_model, email_text, feature_extraction
                )
                st.success(f"Prediction (Random Forest): {result}")

            if st.button("Naive Bays", key = "naive_bays"):
                input_data_features = feature_extraction.transform([email_text])
                result = spam_classifier.predict_and_display(
                    GaussianNB_model, email_text, feature_extraction
                )
                st.success(f"Prediction (Naive Bays): {result}")

            if st.button("SVM", key = "svm"):
                input_data_features = feature_extraction.transform([email_text])
                result = spam_classifier.predict_and_display(
                    svm_model, email_text, feature_extraction
                )
                st.success(f"Prediction (SVM): {result}")

            if st.button("MLP", key = "mlp"):
                input_data_features = feature_extraction.transform([email_text])
                result = spam_classifier.predict_and_display(
                    mlp_model, email_text, feature_extraction
                )
                st.success(f"Prediction (SVM): {result}")

            # To check in terminal
            prediction_result = spam_classifier.predict_and_display(
                logistic_regression_model, email_text, feature_extraction
            )
            print(f"The email is predicted as: {prediction_result}")





if __name__ == "__main__":
    main()
