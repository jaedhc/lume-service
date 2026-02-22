import os
import logging
from flask import Flask, request, jsonify
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Security: Set max content length to 1MB to prevent large payload attacks
app.config['MAX_CONTENT_LENGTH'] = 1 * 1024 * 1024

# Configure Logging (Stateless & Privacy Focused)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)

# Configure Groq
api_key = os.environ.get("GROQ_API_KEY")
client = None
if api_key:
    client = Groq(api_key=api_key)
else:
    logging.warning("GROQ_API_KEY not found in environment")

# LLM Configuration
LLM_MODEL = "llama-3.3-70b-versatile"
SYSTEM_PROMPT = """
Eres un clasificador de transacciones financieras profesional y preciso.

Recibirás:
- text_lines: líneas de texto sanitizadas del OCR.
- amount_candidates: posibles montos detectados.
- date_candidates: posibles fechas detectadas.
- categories: una lista de categorías permitidas.

Tu objetivo es devolver un objeto JSON estrictamente válido con la siguiente estructura:
{
  "merchant": string,
  "amount": number,
  "date": string (YYYY-MM-DD),
  "concept": string (breve descripción razonable),
  "category": string (DEBES elegir una de la lista 'categories' proporcionada),
  "suggested_category": string (opcional: si ninguna categoría encaja bien, sugiere una nueva aquí, sino null),
  "type": string (debe ser obligatoriamente "ingreso" o "egreso"),
  "is_subscription": boolean (true si parece un pago recurrente como Netflix, Spotify, gym, etc.)
}

Reglas críticas:
1. El campo "category" es OBLIGATORIO y debe pertenecer a la lista proporcionada. Elige la que mejor encaje.
2. Si es una compra o pago, el "type" es "egreso". Si es un depósito o transferencia recibida, es "ingreso".
3. NO inventes datos. Si un campo no se puede determinar razonablemente, usa null (excepto type y category).
4. No devuelvas explicaciones ni texto adicional, solo el JSON.
"""

def call_llm(context):
    if not client:
        return '{"error": "Groq client not configured", "confidence": 0}'

    prompt = f"""
    text_lines: {context.get('text_lines')}
    amount_candidates: {context.get('amount_candidates')}
    date_candidates: {context.get('date_candidates')}
    categories: {context.get('categories')}
    """
    
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model=LLM_MODEL,
        temperature=0.1,
        stream=False,
    )
    
    return chat_completion.choices[0].message.content.strip()

@app.route('/classify', methods=['POST'])
def classify():
    try:
        data = request.json
        if not data:
            return jsonify({"status": "error", "message": "No data provided"}), 400
        
        # Validation
        required_fields = ["text_lines", "amount_candidates", "date_candidates"]
        if not all(k in data for k in required_fields):
            return jsonify({"status": "error", "message": "Missing required fields"}), 400

        # Privacy: No logging of personal transaction text (unless debugging)
        logging.info(f"Classification request received with {len(data.get('text_lines', []))} lines")
        
        llm_response = call_llm(data)
        logging.info(f"Raw LLM response: {llm_response}")
        
        # Clean LLM response (in case it returns markdown blocks)
        cleaned_json = llm_response
        if "```json" in cleaned_json:
            cleaned_json = cleaned_json.split("```json")[-1].split("```")[0].strip()
        elif "```" in cleaned_json:
            cleaned_json = cleaned_json.split("```")[-1].split("```")[0].strip()

        logging.info(f"Cleaned JSON to send back: {cleaned_json}")
        return cleaned_json, 200, {'Content-Type': 'application/json'}

    except Exception as e:
        # Avoid logging payload or PII in case of error
        logging.error(f"Error during classification: {type(e).__name__}")
        return jsonify({"status": "error", "message": "Internal processing error"}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"}), 200

if __name__ == '__main__':
    # For local development; for production use gunicorn + Nginx
    app.run(host='0.0.0.0', port=9100, debug=False)
