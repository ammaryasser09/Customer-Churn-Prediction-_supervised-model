import streamlit as st
import numpy as np
import onnxruntime as rt

background_image_url = "https://static.seekingalpha.com/uploads/2023/1/30/55504453-16750630845841992_origin.png"

st.markdown(
    f"""
    <style>
    .stApp {{
        background: url("{background_image_url}");
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        min-height: 100vh;
        color: #FFFFFF;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        backdrop-filter: brightness(0.6);
    }}
    .css-1d391kg h1 {{
        color: #FFFFFF !important;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.7);
    }}
    .stTextInput > div > input, 
    .stNumberInput > div > input {{
        background-color: transparent !important;
        color: #FFFFFF !important;
        border: none !important;
        outline: none !important;
        box-shadow: none !important;
        font-size: 16px;
        padding: 6px 8px;
    }}
    .stNumberInput, .stTextInput {{
        background-color: transparent !important;
        padding: 0;
        margin-bottom: 12px;
    }}
    button[kind="primary"] {{
        background-color: #4CAF50 !important;
        color: white !important;
        font-weight: bold;
    }}
    </style>
    """,
    unsafe_allow_html=True
)

models = {
    "Decision Tree": "C:/Users/User/project_1/clf.onnx",
    "Logistic Regression": "C:/Users/User/project_1/lg.onnx",
    "Random Forest": "C:/Users/User/project_1/rf.onnx",
    "K-Nearest Neighbors": "C:/Users/User/project_1/knn_model.onnx"
}

features_info = {
    'Gender': {"type": "categorical", "options": ["Male", "Female"]},
    'Senior Citizen': {"type": "categorical", "options": ["No", "Yes"]},
    'Partner': {"type": "categorical", "options": ["No", "Yes"]},
    'Dependents': {"type": "categorical", "options": ["No", "Yes"]},
    'Tenure Months': {"type": "numerical", "min": 0, "step": 1},
    'Phone Service': {"type": "categorical", "options": ["No", "Yes"]},
    'Multiple Lines': {"type": "categorical", "options": ["No", "Yes"]},
    'Internet Service': {"type": "categorical", "options": ["No", "DSL", "Fiber optic"]},
    'Online Security': {"type": "categorical", "options": ["No", "Yes"]},
    'Online Backup': {"type": "categorical", "options": ["No", "Yes"]},
    'Device Protection': {"type": "categorical", "options": ["No", "Yes"]},
    'Tech Support': {"type": "categorical", "options": ["No", "Yes"]},
    'Streaming TV': {"type": "categorical", "options": ["No", "Yes"]},
    'Streaming Movies': {"type": "categorical", "options": ["No", "Yes"]},
    'Contract': {"type": "categorical", "options": ["Month-to-month", "One year", "Two year"]},
    'Paperless Billing': {"type": "categorical", "options": ["No", "Yes"]},
    'Payment Method': {"type": "categorical", "options": ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]},
    'Monthly Charges': {"type": "numerical", "min": 0.0, "step": 0.01, "format": "%.2f"},
    'Total Charges': {"type": "numerical", "min": 0.0, "step": 0.01, "format": "%.2f"},
    'Churn Score': {"type": "numerical", "min": 0, "step": 1},
    'CLTV': {"type": "numerical", "min": 0, "step": 1}
}

def encode_feature(feature_name, value):
    info = features_info[feature_name]
    if info["type"] == "categorical":
        return info["options"].index(value)
    else:
        return value

st.title("Customer Churn Prediction 📊")
st.markdown("Enter the values for each feature:")

user_input = []

for feature, params in features_info.items():
    if params["type"] == "categorical":
        val = st.selectbox(f"{feature}:", params["options"])
    else:
        if "format" in params:
            val = st.number_input(
                f"{feature}:", 
                min_value=params["min"], 
                step=params["step"], 
                format=params["format"]
            )
        else:
            val = st.number_input(
                f"{feature}:", 
                min_value=params["min"], 
                step=params["step"]
            )
    user_input.append(encode_feature(feature, val))

selected_model = st.selectbox("Select Model", list(models.keys()))
model_path = models[selected_model]

if st.button("Predict"):
    input_array = np.array(user_input, dtype=np.float32).reshape(1, -1)
    try:
        session = rt.InferenceSession(model_path)
        input_name = session.get_inputs()[0].name
        pred_onx = session.run(None, {input_name: input_array})[0]

        prediction = int(pred_onx[0])

        if prediction == 1:
            st.error("🔥⚠️ The customer is likely to **churn**.")
        else:
            st.success("✅😊 The customer is likely to **stay**.")
    except Exception as e:
        st.error(f"Error loading model or making prediction: {e}")
