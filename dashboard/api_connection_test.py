
import streamlit as st
import api_client

st.set_page_config(
    page_title="FastAPI Connection Test",
    layout="wide"
)

st.title("Thailand Dengue — Backend Connection Test")

if st.button("Test FastAPI Connection"):
    try:
        health = api_client.health()
        provinces = api_client.provinces()
        risk_meta, risk = api_client.risk_map()
        performance = api_client.model_performance()

        st.success("Connected to FastAPI successfully!")

        c1, c2, c3 = st.columns(3)

        c1.metric("API Status", health["status"])
        c2.metric("Provinces", len(provinces))
        c3.metric("Risk Map Records", len(risk))

        st.subheader("Risk Map Data")
        st.dataframe(risk.head(10))

        st.subheader("Model Information")
        st.json({
            "selected_model": performance["selected_model"],
            "metrics": performance["metrics"]
        })

    except api_client.BackendError as exc:
        st.error(f"Backend connection failed: {exc}")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
