import streamlit as st
import pandas as pd
import numpy as np
from prediction import predict

# Title and description
st.set_page_config(page_title="Penguin Classifier", page_icon="🐧", layout="centered")

st.title('🐧 Penguin Species Classifier')
st.markdown("""
This app predicts the **species** of Palmer Penguins!
Data was collected by Dr. Kristen Gorman and the Palmer Station, Antarctica LTER.
""")

st.header("Penguin Characteristics")

# Create layout with columns
col1, col2 = st.columns(2)

with col1:
    st.subheader("Bill Metrics")
    bill_length = st.slider('Bill Length (mm)', 30.0, 60.0, 45.0)
    bill_depth = st.slider('Bill Depth (mm)', 10.0, 25.0, 15.0)

with col2:
    st.subheader("Physical Metrics")
    flipper_length = st.slider('Flipper Length (mm)', 170.0, 240.0, 200.0)
    body_mass = st.slider('Body Mass (g)', 2500.0, 6500.0, 4000.0)

st.divider()

if st.button("Predict Penguin Species"):
    # Prepare data for prediction
    input_data = np.array([[bill_length, bill_depth, flipper_length, body_mass]])
    
    # Make prediction
    prediction = predict(input_data)
    
    # Display result with styling
    st.success(f"### Predicted Species: {prediction[0]}")
    
    # Add an image if we could generate one, but for now just text
    if prediction[0] == 'Adelie':
        st.info("Adelie penguins are the most common species in the Antarctic.")
    elif prediction[0] == 'Chinstrap':
        st.info("Chinstrap penguins have a narrow black band under their heads.")
    else:
        st.info("Gentoo penguins are the largest species in the Palmer Archipelago.")

st.sidebar.markdown("""
### About
This project is a Streamlit replication of the Iris Classifier, adapted for the Penguin dataset.
""")
