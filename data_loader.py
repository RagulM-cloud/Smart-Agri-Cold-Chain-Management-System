import streamlit as st
import pandas as pd
import os

DATA_DIR = "data"

@st.cache_data
def load_farmers():
    return pd.read_csv(os.path.join(DATA_DIR, "farmers.csv"))

@st.cache_data
def load_warehouses():
    return pd.read_csv(os.path.join(DATA_DIR, "warehouses.csv"))

@st.cache_data
def load_stores():
    return pd.read_csv(os.path.join(DATA_DIR, "retail_stores.csv"))

@st.cache_data
def load_historical_sales():
    return pd.read_csv(os.path.join(DATA_DIR, "historical_sales.csv"))

@st.cache_data
def load_trucks():
    return pd.read_csv(os.path.join(DATA_DIR, "truck_fleet.csv"))

@st.cache_data
def load_drivers():
    return pd.read_csv(os.path.join(DATA_DIR, "drivers.csv"))

@st.cache_data
def load_all_data():
    return {
        'farmers': load_farmers(),
        'warehouses': load_warehouses(),
        'stores': load_stores(),
        'historical': load_historical_sales(),
        'trucks': load_trucks(),
        'drivers': load_drivers()
    }