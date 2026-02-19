from google import genai
import json
import os
import re

def _get_client():
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")
    return genai.Client(api_key=api_key)

def evaluate_answer(property_data, user_answer, context):
    client = _get_client()

    prompt = f"""
You are a Real Estate Investment Tutor.

Property Details:
Location: {property_data['location']}
Price: {property_data['price']}
Carpet Area: {property_data['carpet_area_sqft']}
Legal Status: {property_data['legal_status']}
Expected Rent: {property_data['expected_rent']}

Relevant Knowledge:
{context}

Student Answer:
{user_answer}

Return ONLY valid JSON:

{{
  "score": number (0-10),
  "mistake": "short description",
  "explanation": "clear explanation",
  "recommendation": "concept to revise"
}}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    text = (response.text or "").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Gemini sometimes wraps JSON in markdown fences.
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return {
            "score": 0,
            "mistake": "Parsing error",
            "explanation": text,
            "recommendation": "Retry"
        }
