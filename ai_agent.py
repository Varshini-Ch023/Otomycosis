from flask import Flask, request, jsonify
from flask_cors import CORS
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing. Check your .env file.")

# Configure Gemini AI
genai.configure(api_key=api_key)

# Select the best available model
MODEL_NAME = "gemini-1.5-pro-latest"  # Updated to the best available model
print(f"Using AI Model: {MODEL_NAME}")
model = genai.GenerativeModel(MODEL_NAME)

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS to allow requests from different origins

@app.route("/generate", methods=["POST"])
def generate_response():
    data = request.json
    prompt = data.get("prompt", "").strip()
    
    if not prompt:
        return jsonify({"error": "No prompt provided"}), 400
    
    try:
        response = model.generate_content(prompt)
        return jsonify({"response": response.text})
    except Exception as e:
        return jsonify({"error": f"AI Agent Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(port=5001, debug=True)
