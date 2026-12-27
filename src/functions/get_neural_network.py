import streamlit as st
from google.cloud import storage  # pyright: ignore
import pickle

from typing import Any


# Function to run once and get neural net from pickle stored in bucket
@st.cache_data(show_spinner=False)  # type: ignore
def get_neural_network() -> Any:
    # Create a storage client
    client = storage.Client()

    # Specify the bucket name
    bucket = client.get_bucket("pre-trained-neural-network")  # pyright: ignore

    # Get pickled neural network
    blob = bucket.blob("nn.pickle")  # pyright: ignore

    pickle_data = blob.download_as_bytes()  # pyright: ignore

    # Load the pickle data
    return pickle.loads(pickle_data)
