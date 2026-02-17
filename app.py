import streamlit as st
import pickle

# Load saved files
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

st.title("Spam / Ham Mail Classifier")

input_mail = st.text_area("Enter your email or SMS message:")

if st.button("Classify"):
    if input_mail:
        input_data_features = vectorizer.transform([input_mail])
        prediction = model.predict(input_data_features)

        if prediction[0] == 1:
            st.success("Ham Mail ✅")
        else:
            st.error("Spam Mail 🚨")
    else:
        st.warning("Please enter a message.")
