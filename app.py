from flask import Flask, render_template, request
import re
import os
import requests
from dotenv import load_dotenv

load_dotenv()  # Load .env file

app = Flask(__name__)
# Configuration
HF_TOKEN = os.getenv("HF_TOKEN")  # Store in .env file
MODEL_REPO = "Draxgabe/amazon-sentiment-analysis"
USE_API = False  # Set to True to use Inference API

if not USE_API:
    # Option 1: Load model directly
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO, use_auth_token=HF_TOKEN)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO, use_auth_token=HF_TOKEN)
    classifier = pipeline("text-classification", model=model, tokenizer=tokenizer)
else:
    # Option 2: Use Inference API
    API_URL = f"https://api-inference.huggingface.co/models/{MODEL_REPO}"
    HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

def clean_text(text):
    return re.sub(r'[^a-zA-Z\s]', '', text).lower().strip()

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        review = request.form.get('review', '')
        if not review.strip():
            return render_template('index.html', error="Please enter a valid review")
        
        cleaned_review = clean_text(review)
        
        if USE_API:
            # API Call
            response = requests.post(API_URL, headers=HEADERS, json={"inputs": cleaned_review})
            result = response.json()
            if isinstance(result, dict) and 'error' in result:
                return render_template('index.html', error="Model is loading, try again later")
            sentiment = result[0][0]['label']
            confidence = f"{result[0][0]['score']*100:.1f}%"
        else:
            # Local Model
            result = classifier(cleaned_review)[0]
            sentiment = result['label']
            confidence = f"{result['score']*100:.1f}%"
        
        return render_template(
            'result.html',
            review=review,
            sentiment=sentiment.capitalize(),
            confidence=confidence
        )
    
    return render_template('index.html')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)