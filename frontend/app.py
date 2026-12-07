import os
import streamlit as st
import requests

st.set_page_config(page_title="Molecular Toxicity Predictor",page_icon="🧪")
st.title("Single-Task Molecular Property Prediction")
st.write("Enter a molecular SMILES string to obtain an MPNN model estimate.")
api_url=st.sidebar.text_input("API URL",os.getenv("API_URL","http://localhost:8000"))
smiles=st.text_area("SMILES",value="CCO",height=90)
if st.button("Predict"):
    try:
        response=requests.post(f"{api_url.rstrip('/')}/predict",json={"smiles":smiles},timeout=60)
        if response.ok:
            result=response.json()
            st.metric("Predicted toxicity value",f"{result['predicted_toxicity_value']:.6g}")
            st.write("Canonical SMILES:",result["canonical_smiles"])
            st.write("Predicted log10 value:",result["predicted_log10_value"])
            st.write("Maximum training-set Tanimoto similarity:",result["max_training_tanimoto_similarity"])
            st.caption("Similarity is a chemical-neighborhood indicator, not a calibrated confidence score.")
        else: st.error(response.text)
    except requests.RequestException as exc: st.error(f"Could not reach API: {exc}")
st.warning("Research prototype only. This prediction is not a clinical, regulatory, or human-safety assessment.")
