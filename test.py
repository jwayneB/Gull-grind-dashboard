import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Gull & Grind Dashboard",
    layout="wide"
)

st.title("Gull & Grind Sales Dashboard")

st.write("Welcome to the ECON 2P36 Final Project!")

st.subheader("Installation Test")

st.success("Streamlit is working correctly!")

st.write("Pandas version:", pd.__version__)
st.write("NumPy version:", np.__version__)
