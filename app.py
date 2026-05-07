import streamlit as st
from src.generate import generate

st.title("📝 Poem Generator")

start = st.text_input("Start your poem", "In the ")
length = st.slider("Length", 100, 500, 300)

if st.button("Generate"):
    poem = generate(start, length)
    st.text_area("Generated Poem", poem, height=300)

# import torch
# print("CUDA available:", torch.cuda.is_available())
# print("Device:", torch.cuda.get_device_name(0))