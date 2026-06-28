import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Load the model
model = genai.GenerativeModel("gemini-2.5-flash")

def generate_suggestions(user_data, prediction):

    prompt = f"""
You are an environmental sustainability expert.

The user's estimated daily carbon footprint is {prediction:.2f} kg CO₂.

User details:
{user_data}

Generate:
1. A short summary.
2. Five practical suggestions to reduce emissions.
3. Mention the biggest contributor if possible.
4. Keep the response under 200 words.
5. Use simple English.
"""

    response = model.generate_content(prompt)

    return response.text
