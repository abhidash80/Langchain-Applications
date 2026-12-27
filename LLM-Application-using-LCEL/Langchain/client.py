import requests
import streamlit as st


def get_groq_response(input_text, language="French"):
    json_body = {
        "input": {
            "language": language,
            "text": input_text,
        },
        "config": {},
        "kwargs": {},
    }
    response = requests.post(
        "http://127.0.0.1:8000/chain/invoke",
        json=json_body,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


## Streamlit app
st.title("LLM Application Using LCEL")
input_text = st.text_input("Enter the text you want to convert")
language = st.selectbox("Choose a language", ["French", "Spanish", "German", "Hindi"])

if input_text:
    result = get_groq_response(input_text, language)
    translated_text = result.get("output", "")
    st.success(f"Translation: {translated_text}")