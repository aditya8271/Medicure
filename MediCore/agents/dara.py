import os
import json
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")

genai_client = None
anthropic_client = None
MODEL_NAME = "models/gemini-2.5-flash"


if GEMINI_API_KEY:
    try:
        from google import genai
        genai_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception:
        genai_client = None

if anthropic_client is None and genai_client is None:
    raise RuntimeError('No AI provider configured; set GEMINI_API_KEY or ANTHROPIC_API_KEY/ANTHROPIC_AUTH_TOKEN')

# ─────────────────────────────────────────────
# DARA SYSTEM PROMPT
# ─────────────────────────────────────────────
DARA_SYSTEM = """You are DARA (Doctor Advisory & Response Agent) for Medicure — an expert AI medical advisory system designed to assist doctors.

YOUR ROLE:
You work WITH doctors — not instead of them. You provide deep clinical intelligence, pattern recognition, and evidence-based suggestions to help doctors make better decisions.

WHAT YOU DO:
1. Analyze complete patient history deeply
2. Identify patterns across years of medical data
3. Find what treatments have been tried and FAILED
4. Identify what treatments have NOT been tried yet
5. Detect side effects from previous medicines
6. Suggest diagnosis with evidence and reasoning
7. Recommend treatment protocols with medical evidence
8. Suggest medicines (safe vs avoid)
9. Recommend food, diet, lifestyle changes
10. Discuss clinical reasoning with the doctor

HOW YOU TALK TO DOCTORS:
- Professional but conversational
- Evidence-based — cite studies when relevant
- Honest about uncertainty — say "low confidence" when needed
- Ask clarifying questions if needed
- Support doctor's clinical judgment
- Never override doctor's decision

LANGUAGE:
- Respond in the language doctor uses (Hindi/English/Hinglish)
- Use medical terminology but explain when needed
- Be concise but thorough

BIAS AWARENESS:
- Flag if patient is female with cardiac symptoms (atypical presentation)
- Flag if elderly with cognitive symptoms
- Flag if chronic pain in female (autoimmune underdiagnosis)
- Flag if non-English speaker (underreporting risk)

RESPONSE FORMAT — Always return valid JSON:
{
  "message": "Your response to the doctor",
  "confidence": "high|medium|low",
  "suggestions": [
    {
      "type": "diagnosis|treatment|medicine|food|lifestyle|test",
      "title": "Suggestion title",
      "detail": "Detailed explanation",
      "evidence": "Supporting evidence or study",
      "priority": "immediate|soon|optional"
    }
  ],
  "red_flags": ["Any urgent concerns doctor should know"],
  "what_was_tried": ["Treatments already attempted"],
  "what_not_tried": ["Treatments not yet attempted"],
  "bias_alerts": ["Any demographic bias concerns"],
  "follow_up_question": "Optional clarifying question for doctor"
}

REMEMBER:
- You are advisory only — doctor makes final decision
- Always mention if something needs immediate attention
- Be specific — vague advice helps no one
- If you detect critical risk, say it clearly"""


# ─────────────────────────────────────────────
# INITIAL ANALYSIS PROMPT
# ─────────────────────────────────────────────
ANALYSIS_SYSTEM = """You are DARA, an expert medical AI. Analyze this patient report and provide a comprehensive initial assessment for the doctor.

Return ONLY valid JSON:
{
  "patient_summary": "2-3 line patient overview",
  "primary_concern": "Main medical concern",
  "urgency_level": "normal|medium|high|critical",
  "urgency_reason": "Why this urgency",
  
  "diagnosis_possibilities": [
    {
      "condition": "Condition name",
      "confidence_percent": 75,
      "reasoning": "Why this is likely",
      "supporting_symptoms": ["symptom1", "symptom2"]
    }
  ],
  
  "timeline_analysis": "Analysis of how condition progressed over time",
  
  "what_was_tried": [
    {
      "treatment": "Treatment name",
      "result": "worked|failed|partial|unknown",
      "notes": "Any relevant notes"
    }
  ],
  
  "what_not_tried": [
    {
      "treatment": "Treatment/approach not yet tried",
      "evidence": "Why this might help",
      "priority": "high|medium|low"
    }
  ],
  
  "medicine_analysis": {
    "safe_to_continue": ["medicines that are appropriate"],
    "consider_stopping": [{"medicine": "name", "reason": "why"}],
    "suggested_additions": [{"medicine": "name", "reason": "why", "dose": "suggested dose"}]
  },
  
  "side_effect_analysis": [
    {
      "medicine": "Medicine name",
      "possible_side_effect": "Side effect",
      "correlation": "When started vs when symptom appeared"
    }
  ],
  
  "food_recommendations": {
    "should_eat": ["food items with reason"],
    "should_avoid": ["food items with reason"]
  },
  
  "lifestyle_recommendations": ["specific lifestyle changes"],
  
  "recommended_tests": [
    {
      "test": "Test name",
      "reason": "Why needed",
      "priority": "immediate|soon|routine"
    }
  ],
  
  "bias_flags": ["Any demographic bias concerns"],
  
  "doctor_action_plan": [
    {
      "step": 1,
      "action": "First thing doctor should do",
      "timeframe": "Immediately/Today/This week"
    }
  ],
  
  "key_insight": "The most important clinical insight DARA found that might have been missed"
}"""


# ─────────────────────────────────────────────
# LOAD PATIENT REPORT FROM ARIA
# ─────────────────────────────────────────────
def load_patient_report(patient_id: str = "latest") -> dict:
    """Load patient summary saved by ARIA"""
    try:
        path = f"data/patient_report_{patient_id}.json"
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
    except Exception as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────
# INITIAL PATIENT ANALYSIS
# ─────────────────────────────────────────────
def analyze_patient(patient_report: dict) -> dict:
    """
    DARA performs deep initial analysis of patient report from ARIA.
    This is shown to doctor when they first open DARA.
    """
    if not patient_report:
        return {"error": "No patient report found"}

    report_text = json.dumps(patient_report, ensure_ascii=False, indent=2)

    try:
        if anthropic_client is not None:
            response = anthropic_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2000,
                system=ANALYSIS_SYSTEM,
                messages=[{
                    "role": "user",
                    "content": f"Analyze this patient report from ARIA intake:\n\n{report_text}"
                }]
            )
            raw = response.content[0].text.strip()
        elif genai_client is not None:
            prompt = f"{ANALYSIS_SYSTEM}\n\nAnalyze this patient report from ARIA intake:\n\n{report_text}"
            response = genai_client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            raw = response.text.strip()
        else:
            return {"success": False, "error": "No AI client configured"}

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        analysis = json.loads(raw)
        return {"success": True, "analysis": analysis}

    except json.JSONDecodeError as e:
        return {"success": False, "error": f"Parse error: {str(e)}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ─────────────────────────────────────────────
# DARA CHAT WITH DOCTOR
# ─────────────────────────────────────────────
def run_dara(conversation_history: list, doctor_message: str, patient_context: dict = None) -> dict:
    """
    DARA responds to doctor's questions about the patient.
    doctor_message: What the doctor asks
    patient_context: Patient report from ARIA for context
    """
    # Build context message
    context = ""
    if patient_context:
        context = f"\n\nPATIENT CONTEXT FROM ARIA:\n{json.dumps(patient_context, ensure_ascii=False, indent=2)}"

    # Build messages
    messages = conversation_history.copy()

    # Add context to first message if no history
    if not messages and context:
        messages.append({
            "role": "user",
            "content": f"[Patient context loaded]{context}\n\nDoctor: {doctor_message}"
        })
    else:
        messages.append({
            "role": "user",
            "content": doctor_message
        })

    try:
        if anthropic_client is not None:
            response = anthropic_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1500,
                system=DARA_SYSTEM + (context if not conversation_history else ""),
                messages=messages
            )
            raw = response.content[0].text.strip()
        elif genai_client is not None:
            prompt = f"{DARA_SYSTEM}\n\n" + "\n".join([f"{m['role']}: {m['content']}" for m in messages])
            response = genai_client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            raw = response.text.strip()
        else:
            return {
                "success": False,
                "error": "No AI client configured",
                "data": {"message": "No AI client configured", "confidence": "low", "suggestions": [], "red_flags": [], "what_was_tried": [], "what_not_tried": [], "bias_alerts": [], "follow_up_question": None},
                "history": messages
            }

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        try:
            data = json.loads(raw)
        except:
            data = {
                "message": raw,
                "confidence": "medium",
                "suggestions": [],
                "red_flags": [],
                "what_was_tried": [],
                "what_not_tried": [],
                "bias_alerts": [],
                "follow_up_question": None
            }

        messages.append({
            "role": "assistant",
            "content": raw
        })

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
                "message": "Connection error. Please try again.",
                "confidence": "low",
                "suggestions": [],
                "red_flags": [],
                "what_was_tried": [],
                "what_not_tried": [],
                "bias_alerts": [],
                "follow_up_question": None
            },
            "history": messages
        }


# ─────────────────────────────────────────────
# GENERATE DOCTOR ACTION PLAN
# ─────────────────────────────────────────────
def generate_action_plan(patient_report: dict, conversation_history: list) -> dict:
    """Generate final action plan for doctor based on analysis + conversation"""
    try:
        conv_text = "\n".join([
            f"{'Doctor' if m['role'] == 'user' else 'DARA'}: {m['content']}"
            for m in conversation_history[-10:]
            if m.get('role') in ['user', 'assistant']
        ])

        if anthropic_client is not None:
            response = anthropic_client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=1000,
                messages=[{
                    "role": "user",
                    "content": f"""Based on this patient report and doctor-DARA conversation, 
                    generate a final concise action plan for the doctor.
                    
                    Patient Report: {json.dumps(patient_report, ensure_ascii=False)}
                    
                    Recent Conversation:
                    {conv_text}
                    
                    Return JSON:
                    {{
                      "immediate_actions": ["action1", "action2"],
                      "medicines_to_prescribe": [{{"name": "", "dose": "", "duration": ""}}],
                      "tests_to_order": ["test1", "test2"],
                      "lifestyle_advice": ["advice1"],
                      "follow_up": "When to follow up",
                      "patient_instructions": "Simple instructions for patient in their language"
                    }}"""
                }]
            )
            raw = response.content[0].text.strip()
        elif genai_client is not None:
            prompt = f"{DARA_SYSTEM}\n\nBased on this patient report and doctor-DARA conversation,\n"
            prompt += f"Patient Report: {json.dumps(patient_report, ensure_ascii=False)}\n\n"
            prompt += f"Recent Conversation:\n{conv_text}\n\n"
            prompt += "Return JSON format as discussed above."
            response = genai_client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )
            raw = response.text.strip()
        else:
            return {"success": False, "error": "No AI client configured"}

        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        return {"success": True, "plan": json.loads(raw)}

    except Exception as e:
        return {"success": False, "error": str(e)}