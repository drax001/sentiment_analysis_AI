# Customer Sentiment Analyzer

This is a Flask web application that performs sentiment analysis on customer reviews using a Hugging Face transformer model.

## 🌟 Features

- Analyze customer reviews for sentiment (Positive/Negative/Neutral)
- Uses Hugging Face Transformers via:
  - Local model inference (default)
  - OR Hugging Face Inference API (optional)
- Clean UI for review input and result display
- Hugging Face token authentication via `.env` file

## 📦 Tech Stack

- Python
- Flask
- Hugging Face Transformers
- Hugging Face Inference API (optional)
- HTML (Jinja2 templates)

## 🚀 How to Run

1. **Clone the Repository**

   ```bash
   git clone https://github.com/your-username/customer-sentiment-analyzer.git
   cd customer-sentiment-analyzer
