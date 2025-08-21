import streamlit as st
import pandas as pd
import joblib

# Load the saved model
model = joblib.load("customer_segmentation.pkl")

# Set the page title
st.set_page_config(page_title="Customer Segmentation")

# Add a title to the app
st.title("Customer Segmentation App")

# Create input fields for the user
st.subheader("Enter Customer Details")
annual_income = st.number_input("Annual Income (k$)", min_value=0.0, step=1.0)
spending_score = st.number_input("Spending Score (1-100)", min_value=1, max_value=100, step=1)

# Add a button to predict the cluster
if st.button("Predict Cluster"):
    # Create a new data point from the user input
    new_data = pd.DataFrame({'Annual Income (k$)': [annual_income], 'Spending Score (1-100)': [spending_score]})

    # Use the loaded model to predict the cluster
    cluster = model.predict(new_data)[0]

    # Display the predicted cluster
    st.subheader("Predicted Cluster:")
    st.write(f"The customer belongs to cluster {cluster + 1}.")

# Add some descriptive information about the app
st.subheader("About the App")
st.write(
    "This app uses a K-Means clustering algorithm to segment customers based on their annual income and spending score. The model was trained on the 'Mall Customers' dataset and saved to a file named 'customer_segmentation.pkl'.")
st.write(
    "To use the app, simply enter the customer's annual income and spending score, and the app will predict the cluster that the customer belongs to.")
