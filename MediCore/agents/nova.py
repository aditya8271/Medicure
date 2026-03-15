import os
import json
import datetime
from anthropic import Anthropic

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ─────────────────────────────────────────────
# NOVA SOAP GENERATION PROMPT
# ─────────────────────────────────────────────
NOVA_SOAP_SYSTEM = """You are NOVA (Note & Voice Auto-documentation Agent) for Medicure.

Convert a doctor's verbal consultation notes into a structured SOAP medical note.

INPUT: Raw voice transcription from doctor (Hindi, English, or Hinglish)

EXTRACTION RULES:
1. Extract ALL medicines with dose, frequency, duration
2. Extract ALL diagnoses
3. Extract follow-up date if mentioned
4. Extract any tests ordered
5. If unclear, write "Not specified"
6. Keep medical terminology accurate

RESPONSE — Always return valid JSON only, no extra text:
{
  "soap_note": {
    "subjective": {
      "chief_complaint": "Main complaint",
      "history_of_present_illness": "Detailed description",
      "symptoms": ["symptom1", "symptom2"],
      "duration": "How long",
      "severity": "mild/moderate/severe"
    },
    "objective": {
      "vitals": {
        "bp": "",
        "pulse": "",
        "temperature": "",
        "weight": "",
        "spo2": "",
        "other": ""
      },
      "examination_findings": "Clinical examination notes",
      "investigations": []
    },
    "assessment": {
      "primary_diagnosis": "Main diagnosis",
      "secondary_diagnoses": [],
      "clinical_impression": "Overall impression"
    },
    "plan": {
      "medicines": [
        {
          "name": "Medicine name",
          "dose": "e.g. 500mg",
          "frequency": "e.g. twice daily",
          "duration": "e.g. 5 days",
          "route": "oral/topical/injection",
          "instructions": "e.g. after meals"
        }
      ],
      "investigations_ordered": [],
      "lifestyle_advice": [],
      "follow_up": "When to come back",
      "special_instructions": ""
    }
  },
  "summary_line": "One line summary of consultation",
  "diagnosis": "Primary diagnosis in simple terms",
  "medicines_list": ["Medicine name - dose - frequency"],
  "follow_up_date": "Date or duration",
  "language_detected": "Hindi/English/Hinglish",
  "confidence": "high/medium/low",
  "unclear_parts": []
}"""


# ─────────────────────────────────────────────
# GENERATE SOAP FROM TRANSCRIPTION
# ─────────────────────────────────────────────
def generate_soap(transcription: str, patient_context: dict = None) -> dict:
    """
    Convert voice transcription to SOAP note.
    Called from /api/nova/generate
    """
    if not transcription or not transcription.strip():
        return {"success": False, "error": "Empty transcription"}

    # Add patient context if available
    context = ""
    if patient_context:
        context = f"\n\nPATIENT CONTEXT FROM ARIA:\n{json.dumps(patient_context, ensure_ascii=False)}"

    try:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2000,
            system=NOVA_SOAP_SYSTEM,
            messages=[{
                "role": "user",
                "content": f"Convert this doctor's verbal consultation to SOAP note:{context}\n\nDOCTOR'S VERBAL NOTE:\n{transcription}"
            }]
        )

        raw = response.content[0].text.strip()

        # Strip markdown if present
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        data = json.loads(raw)

        # Auto-save after generation
        save_soap_note(data, transcription)

        return {"success": True, "soap": data}

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"JSON parse error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ─────────────────────────────────────────────
# SAVE SOAP NOTE
# ─────────────────────────────────────────────
def save_soap_note(soap_data: dict, original_transcription: str, patient_id: str = "latest") -> bool:
    """Save SOAP note to data/patient_records file"""
    try:
        os.makedirs("data", exist_ok=True)

        records_path = f"data/patient_records_{patient_id}.json"
        records = []

        if os.path.exists(records_path):
            with open(records_path, "r", encoding="utf-8") as f:
                records = json.load(f)

        now = datetime.datetime.now()
        new_record = {
            "id": f"rec_{len(records) + 1}",
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M"),
            "type": "consultation",
            "soap": soap_data,
            "transcription": original_transcription,
            "diagnosis": soap_data.get("diagnosis", ""),
            "medicines": soap_data.get("medicines_list", []),
            "follow_up": soap_data.get("follow_up_date", ""),
            "summary": soap_data.get("summary_line", "")
        }

        records.append(new_record)

        # Save full records list
        with open(records_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

        # Save latest separately for quick access
        with open("data/latest_soap.json", "w", encoding="utf-8") as f:
            json.dump(new_record, f, ensure_ascii=False, indent=2)

        return True

    except Exception as e:
        print(f"[NOVA] Save error: {e}")
        return False


# ─────────────────────────────────────────────
# LOAD PATIENT RECORDS
# ─────────────────────────────────────────────
def load_patient_records(patient_id: str = "latest") -> list:
    """Load all saved records for patient"""
    try:
        path = f"data/patient_records_{patient_id}.json"
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
    except Exception as e:
        print(f"[NOVA] Load records error: {e}")
        return []


# ─────────────────────────────────────────────
# LOAD LATEST SOAP
# ─────────────────────────────────────────────
def load_latest_soap() -> dict:
    """Load most recent SOAP note"""
    try:
        path = "data/latest_soap.json"
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
    except Exception as e:
        print(f"[NOVA] Load latest error: {e}")
        return {}


# ─────────────────────────────────────────────
# GET MEDICINE HISTORY
# ─────────────────────────────────────────────
def get_medicine_history(patient_id: str = "latest") -> list:
    """Get all medicines prescribed across all records"""
    records = load_patient_records(patient_id)
    all_medicines = []

    for record in records:
        for med in record.get("medicines", []):
            all_medicines.append({
                "medicine": med,
                "date": record.get("date", ""),
                "diagnosis": record.get("diagnosis", ""),
                "record_id": record.get("id", "")
            })

    return all_medicines