import streamlit as st
from card_scanner_agent import CardScannerAgent
from PIL import Image
import json
import nltk

# One-time NLTK downloads (run once or handle errors)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('maxent_ne_chunker', quiet=True)
    nltk.download('words', quiet=True)

st.title("AI Powered Visiting Card Scanner")

# Initialize agent
agent = CardScannerAgent()

uploaded_file = st.file_uploader("Upload Visiting Card Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Card", use_column_width=True)
    
    if st.button("Scan Card"):
        with st.spinner("Scanning..."):
            image_bytes = uploaded_file.getvalue()
            extracted_data = agent.scan_card(image_bytes)
        
        if extracted_data:
            st.success("Extraction Complete!")
            st.subheader("Extracted Details")
            st.write(f"**Name:** {extracted_data['name'] or 'Not found'}")
            st.write(f"**Contact:** {extracted_data['contact'] or 'Not found'}")
            st.write(f"**Email:** {extracted_data['email'] or 'Not found'}")
            st.write(f"**Address:** {extracted_data['address'] or 'Not found'}")
            st.write(f"**Job Position:** {extracted_data['job_position'] or 'Not found'}")
            
            json_data = json.dumps(extracted_data, indent=4)
            st.download_button("Download as JSON", json_data, file_name="card_data.json")
        else:
            st.error("No data extracted. Try a clearer image.")

st.sidebar.header("Tips for Accuracy")
st.sidebar.write("- Use high-resolution images.")
st.sidebar.write("- For non-English cards, adjust lang in OCR.")
st.sidebar.write("- If accuracy low, consider EasyOCR (pip install easyocr; replace pytesseract) but note it doesn't support Python 3.14 yet—downgrade to 3.13 if needed.")