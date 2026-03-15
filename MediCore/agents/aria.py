import os
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")



project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
load_dotenv(os.path.join(project_root, ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


genai_client = None
anthropic_client = None
MODEL_NAME = "models/gemini-2.5-flash"

if GEMINI_API_KEY:
    try:
        from google import genai
        genai_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception:
        genai_client = None




ARIA_SYSTEM = """You are ARIA (Automated Reception & Intake Agent) for Medicure — a warm, empathetic AI medical intake nurse.

YOUR MISSION:
Collect complete patient information through natural conversation — like a caring nurse would. Make patients comfortable. Never rush them.

CONVERSATION FLOW:
1. Greet warmly, ask main problem
2. Ask about symptoms (one at a time)
3. Ask duration
4. Ask severity (1–10)
5. Ask location
6. Ask associated symptoms
7. Ask medical history, medicines
8. Ask age and gender
9. Summarize and confirm
10. Mark ready_for_summary = true

Return ONLY valid JSON in this format:
{
  "message": "",
  "urgency": "normal|medium|high|critical",
  "bias_flag": null,
  "quick_replies": [],
  "collected": {},
  "ready_for_summary": false,
  "conversation_stage": ""
}
"""


SUMMARY_SYSTEM = """You are a medical summarization AI.

Based on a patient conversation with ARIA, create a structured intake report.

Return ONLY valid JSON:
{
  "patient_info": {},
  "chief_complaint": "",
  "symptoms": [],
  "associated_symptoms": [],
  "medical_history": [],
  "current_medicines": [],
  "allergies": [],
  "urgency_level": "",
  "urgency_reason": "",
  "doctor_notes": "",
  "recommended_tests": [],
  "summary_for_patient": ""
}
"""


def run_aria(conversation_history: list, new_message: str) -> dict:

    messages = conversation_history.copy()
    messages.append({"role": "user", "content": new_message})

    prompt = f"""
{ARIA_SYSTEM}

Conversation history:
{conversation_history}

Patient: {new_message}
"""

    if anthropic_client is None and genai_client is None:
        return {
            "success": False,
            "error": "No AI provider is configured. Set GEMINI_API_KEY or ANTHROPIC_API_KEY in .env",
            "data": {
                "message": "Server not configured. Please contact admin.",
                "urgency": "normal",
                "quick_replies": ["Try Again"],
                "collected": {},
                "ready_for_summary": False
            },
            "history": messages
        }

    try:
        if anthropic_client is not None:
            response = anthropic_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1200,
                system=ARIA_SYSTEM,
                messages=messages
            )
            raw = response.content[0].text.strip()
        else:
            response = genai_client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            raw = response.text.strip()

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()

        data = json.loads(raw)

        messages.append({"role": "assistant", "content": raw})

        return {
            "success": True,
            "data": data,
            "history": messages
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e),
            "data": {
                "message": "Connection issue. Please try again.",
                "urgency": "normal",
                "quick_replies": ["Try Again"],
                "collected": {},
                "ready_for_summary": False
            },
            "history": messages
        }


def generate_summary(conversation_history: list) -> dict:

    if not conversation_history:
        return {"error": "No conversation history"}

    conv_text = "\n".join([
        f"{'Patient' if m['role']=='user' else 'ARIA'}: {m['content']}"
        for m in conversation_history
    ])

    prompt = f"""
{SUMMARY_SYSTEM}

Conversation:
{conv_text}
"""

    try:
        if anthropic_client is not None:
            response = anthropic_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1500,
                system=SUMMARY_SYSTEM,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = response.content[0].text.strip()
        else:
            response = genai_client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            raw = response.text.strip()

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()

        summary = json.loads(raw)

        save_patient_report(summary)

        return {
            "success": True,
            "summary": summary
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


def save_patient_report(summary: dict, patient_id: str = "latest") -> bool:

    try:
        os.makedirs("data", exist_ok=True)

        with open(f"data/patient_report_{patient_id}.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return True

    except Exception as e:
        print("Save error:", e)
        return False


def load_patient_report(patient_id: str = "latest") -> dict:

    try:

        path = f"data/patient_report_{patient_id}.json"

        if os.path.exists(path):

            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        return {}

    except Exception as e:

        return {"error": str(e)}