import streamlit as st
import pandas as pd
from imputation_engine import (
    run_automated_system_user_input,
    highlight_imputed_values
)

st.set_page_config(
    page_title="ASI Automated Imputation System",
    layout="wide"
)

st.title("📊 ASI Automated MICE Imputation System")
st.markdown("Upload ASI microdata, select industry & variable, and perform automated imputation.")

# -------------------- SIDEBAR --------------------
st.sidebar.header("🔧 User Inputs")

uploaded_file = st.sidebar.file_uploader(
    "Upload ASI File (CSV / Excel)",
    type=["csv", "xlsx"]
)

isic_5d_code = st.sidebar.number_input(
    "ISIC 5-Digit Code",
    min_value=0,
    step=1,
    value=14101
)

target_col = st.sidebar.text_input(
    "Target Column for Imputation",
    value="Q20_5_v"
)

run_button = st.sidebar.button("🚀 Run Imputation")

# -------------------- MAIN LOGIC --------------------
if uploaded_file and run_button:

    with st.spinner("Running automated imputation system..."):
        # Save uploaded file temporarily
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        df_result = run_automated_system_user_input(
            file_path=temp_path,
            isic_5d_code=isic_5d_code,
            target_col=target_col
        )

    if df_result is not None and not df_result.empty:

        st.success("✅ Imputation completed successfully")

        # Metrics
        imputed_count = df_result["IMPUTED_MASK"].sum()
        st.metric("Imputed Values", int(imputed_count))
        st.metric("Total Rows (Filtered)", len(df_result))

        # Display styled dataframe
        st.subheader("📋 Imputed Dataset (Highlighted Values)")
        styled_df = highlight_imputed_values(df_result, target_col)
        st.dataframe(styled_df, use_container_width=True)

        # Download button
        csv_data = df_result.drop(columns=["IMPUTED_MASK"]).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Imputed CSV",
            data=csv_data,
            file_name=f"ASI_{isic_5d_code}_{target_col}_IMPUTED.csv",
            mime="text/csv"
        )

    else:
        st.warning("⚠️ No output generated. Check filters or missingness thresholds.")

else:
    st.info("👈 Upload file and provide inputs to begin.")
