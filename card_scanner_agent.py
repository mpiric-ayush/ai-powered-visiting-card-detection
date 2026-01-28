import pytesseract
import nltk
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk
import re
from PIL import Image
import numpy as np
from io import BytesIO
from utils import preprocess_image, deskew_image, detect_text_regions

class CardScannerAgent:
    def __init__(self):
        # NLTK setup (downloads happen outside or on first run)
        pass
    
    def scan_card(self, image_bytes: bytes) -> dict:
        # Load and pre-process image (improved for accuracy)
        image = Image.open(BytesIO(image_bytes))
        open_cv_image = np.array(image)
        preprocessed = preprocess_image(open_cv_image)
        deskewed = deskew_image(preprocessed)
        roi = detect_text_regions(deskewed)
        
        # OCR with custom config (PSM 4 for sparse text, better for cards)
        config = r'--oem 3 --psm 4'
        raw_text = pytesseract.image_to_string(roi, config=config, lang='eng')
        
        # Extraction with NLTK NER + regex
        entities = {
            "name": None,
            "contact": None,
            "email": None,
            "address": None,
            "job_position": None
        }
        
        # Regex for email and phone (improved patterns)
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        phone_pattern = r'(?:(?:\+?(\d{1,3}))?[\s.-]?\(?(?:(\d{3})\)?[\s.-]?)?\d{3}[\s.-]?\d{4})'
        emails = re.findall(email_pattern, raw_text)
        phones = re.findall(phone_pattern, raw_text)
        if emails:
            entities["email"] = emails[0]  # Take first valid email
        if phones:
            entities["contact"] = ''.join(phones[0])  # Clean phone
        
        # NLTK NER for name, address, job_position
        tokenized = word_tokenize(raw_text)
        tagged = pos_tag(tokenized)
        chunked = ne_chunk(tagged)
        
        for chunk in chunked:
            if hasattr(chunk, 'label'):
                entity_text = ' '.join(c[0] for c in chunk)
                label = chunk.label()
                if label == 'PERSON' and not entities["name"]:
                    entities["name"] = entity_text
                elif label in ['ORGANIZATION', 'TITLE'] and not entities["job_position"]:
                    entities["job_position"] = entity_text
                elif label in ['GPE', 'LOCATION'] and not entities["address"]:
                    entities["address"] = entity_text
        
        # Fallback heuristics for address (if multi-line, join location-like lines)
        if not entities["address"]:
            lines = raw_text.split('\n')
            address_candidates = [line.strip() for line in lines if re.search(r'\d{5}|street|road|city|state', line.lower())]
            if address_candidates:
                entities["address"] = ' '.join(address_candidates)
        
        # Post-processing: Clean and validate
        for key in entities:
            if entities[key]:
                entities[key] = entities[key].strip()
                if key == "email" and not re.match(r"[^@]+@[^@]+\.[^@]+", entities[key]):
                    entities[key] = None  # Invalidate bad email
        
        return entities