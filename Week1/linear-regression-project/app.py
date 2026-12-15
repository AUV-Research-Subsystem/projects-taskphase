import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Laptop Deal Checker", page_icon="💻")

HERE = Path(__file__).parent
if not (HERE / "model.joblib").exists():
    import train

    with st.spinner("Training the model (first run only)..."):
        train.main()

model = joblib.load(HERE / "model.joblib")
with open(HERE / "metrics.json") as f:
    m = json.load(f)
opt = m["options"]
val_mae = m["linear_regression"]["validation"]["MAE_eur"]

st.title("💻 Laptop Deal Checker")
st.caption("Enter a laptop's specs and the asking price. The model estimates a typical price from the dataset it learned on.")

c1, c2 = st.columns(2)
company = c1.selectbox("Brand", opt["Company"])
type_name = c2.selectbox("Type", opt["TypeName"])
cpu = c1.selectbox("CPU", opt["Cpu_brand"])
gpu = c2.selectbox("GPU brand", opt["Gpu_brand"])
ram = c1.selectbox("RAM (GB)", [int(r) for r in opt["Ram_GB"]], index=2)
storage_type = c2.selectbox("Storage type", opt["Storage_type"])
storage = c1.number_input("Storage (GB)", 16, 4000, 512, step=64)
inches = c2.slider("Screen size (inches)", 10.0, 18.5, 15.6, 0.1)
weight = c1.slider("Weight (kg)", 0.7, 4.5, 2.0, 0.1)
asking = c2.number_input("Asking price (EUR)", 100, 10000, 1000, step=50)

row = pd.DataFrame([{
    "Company": company, "TypeName": type_name, "Cpu_brand": cpu, "Gpu_brand": gpu,
    "Storage_type": storage_type, "Inches": inches, "Ram_GB": ram,
    "Storage_GB": storage, "Weight_kg": weight,
}])
est = float(np.exp(model.predict(row)[0]))
diff = asking - est

st.metric("Estimated typical price", f"€{est:,.0f}", f"{diff:+,.0f} vs asking", delta_color="inverse")
st.write(f"Typical error on unseen laptops: about ±€{val_mae:,.0f} (validation MAE).")

if abs(diff) <= val_mae:
    st.info("The asking price is within the model's normal error, so it looks about fair.")
elif diff > 0:
    st.warning("Asking price is well above the estimate. Possibly overpriced, or the model is missing something.")
else:
    st.success("Asking price is well below the estimate. Possibly a deal, or check for something the model can't see.")

with st.expander("How well does the model work?"):
    b, l = m["baseline"], m["linear_regression"]
    st.table(pd.DataFrame({
        "Baseline (median) MAE €": [b["train"]["MAE_eur"], b["validation"]["MAE_eur"], b["test"]["MAE_eur"]],
        "Linear regression MAE €": [l["train"]["MAE_eur"], l["validation"]["MAE_eur"], l["test"]["MAE_eur"]],
        "Linear regression RMSE €": [l["train"]["RMSE_eur"], l["validation"]["RMSE_eur"], l["test"]["RMSE_eur"]],
        "R² (log price)": [l["train"]["R2_log_price"], l["validation"]["R2_log_price"], l["test"]["R2_log_price"]],
    }, index=["train", "validation", "test"]).round(2))
    st.image(str(HERE / "error_plot.png"))
    st.markdown(
        "**Limits:** the data is a snapshot of old listings, so prices are out of date. "
        "It ignores condition, seller, and exact CPU/GPU model. Treat the output as a rough guide."
    )
