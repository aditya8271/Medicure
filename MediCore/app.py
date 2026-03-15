from flask import Flask, render_template, redirect, url_for, request, jsonify, session
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'medicure-secret-key-change-in-production')

# ── Import all 3 agents ──────────────────────────────────────────
from agents.aria import run_aria, generate_summary
from agents.dara import run_dara, analyze_patient, generate_action_plan, load_patient_report
from agents.nova import generate_soap, load_patient_records, load_latest_soap, get_medicine_history

# ─────────────────────────────────────────────
# PATIENT PAGE ROUTES
# ─────────────────────────────────────────────

@app.route('/')
@app.route('/main')
@app.route('/dashboard')
def main():
    return render_template('main.html')

@app.route('/login')
def login():
    return render_template('login.html')

@app.route('/profile')
def profile():
    return render_template('profile.html')

@app.route('/logout')
def logout():
    session.clear()
    resp = redirect(url_for('main'))
    resp.set_cookie('user', '', expires=0)
    return resp

@app.route('/callback')
def callback():
    token = request.args.get('token', '')
    if token:
        session['firebase_token'] = token
    redirect_to = request.args.get('redirect', url_for('main'))
    return redirect(redirect_to)

# ─────────────────────────────────────────────
# DOCTOR PAGE ROUTES
# ─────────────────────────────────────────────

@app.route('/doctor-login')
def doctor_login():
    return render_template('doctor_login.html')

@app.route('/doctor')
@app.route('/doctor/dashboard')
def doctor_dashboard():
    return render_template('dara.html')

# ─────────────────────────────────────────────
# AI AGENT PAGE ROUTES
# ─────────────────────────────────────────────

@app.route('/aria')
def aria():
    return render_template('aria.html')

@app.route('/dara')
def dara():
    return render_template('dara.html')

@app.route('/nova')
def nova():
    return render_template('nova.html')

# ─────────────────────────────────────────────
# AGENT 1 — ARIA API
# ─────────────────────────────────────────────

@app.route('/api/aria', methods=['POST'])
def api_aria():
    """ARIA: Patient intake chat"""
    try:
        data = request.get_json()
        message  = data.get('message', '').strip()
        history  = data.get('history', [])

        if not message:
            return jsonify({'success': False, 'error': 'No message provided'}), 400

        result = run_aria(history, message)
        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/aria/summary', methods=['POST'])
def api_aria_summary():
    """ARIA: Generate patient summary from conversation"""
    try:
        data    = request.get_json()
        history = data.get('history', [])

        if not history:
            return jsonify({'success': False, 'error': 'No conversation history'}), 400

        result = generate_summary(history)
        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ─────────────────────────────────────────────
# AGENT 2 — DARA API
# ─────────────────────────────────────────────

@app.route('/api/dara', methods=['POST'])
def api_dara():
    """DARA: Doctor advisory chat"""
    try:
        data           = request.get_json()
        message        = data.get('message', '').strip()
        history        = data.get('history', [])
        patient_report = data.get('patient_report', None)

        if not message:
            return jsonify({'success': False, 'error': 'No message provided'}), 400

        if not patient_report:
            patient_report = load_patient_report()

        result = run_dara(history, message, patient_report)
        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dara/analyze', methods=['POST'])
def api_dara_analyze():
    """DARA: Deep initial patient analysis"""
    try:
        data           = request.get_json()
        patient_report = data.get('patient_report', None)

        if not patient_report:
            patient_report = load_patient_report()

        if not patient_report:
            return jsonify({'success': False, 'error': 'No patient report found'}), 404

        result = analyze_patient(patient_report)
        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dara/load-report', methods=['GET'])
def api_dara_load_report():
    """DARA: Load saved ARIA patient report"""
    try:
        report = load_patient_report()
        if report and 'error' not in report:
            return jsonify({'success': True, 'report': report})
        return jsonify({'success': False, 'error': 'No report found'}), 404

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/dara/action-plan', methods=['POST'])
def api_dara_action_plan():
    """DARA: Generate final doctor action plan"""
    try:
        data           = request.get_json()
        patient_report = data.get('patient_report', None)
        history        = data.get('history', [])

        if not patient_report:
            patient_report = load_patient_report()

        result = generate_action_plan(patient_report or {}, history)
        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ─────────────────────────────────────────────
# AGENT 3 — NOVA API
# ─────────────────────────────────────────────

@app.route('/api/nova/generate', methods=['POST'])
def api_nova_generate():
    """NOVA: Generate SOAP note from voice transcription"""
    try:
        data           = request.get_json()
        transcription  = data.get('transcription', '').strip()
        patient_context = data.get('patient_context', None)

        if not transcription:
            return jsonify({'success': False, 'error': 'No transcription provided'}), 400

        result = generate_soap(transcription, patient_context)
        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/nova/save', methods=['POST'])
def api_nova_save():
    """NOVA: Confirm SOAP note is saved"""
    try:
        latest = load_latest_soap()
        if latest:
            return jsonify({'success': True, 'message': 'Note saved successfully', 'record': latest})
        return jsonify({'success': False, 'error': 'No note found to save'}), 404

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/nova/records', methods=['GET'])
def api_nova_records():
    """NOVA: Get all patient consultation records"""
    try:
        records = load_patient_records()
        return jsonify({'success': True, 'records': records, 'total': len(records)})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/nova/medicines', methods=['GET'])
def api_nova_medicines():
    """NOVA: Get full medicine prescription history"""
    try:
        medicines = get_medicine_history()
        return jsonify({'success': True, 'medicines': medicines, 'total': len(medicines)})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ─────────────────────────────────────────────
# DASHBOARD DATA API
# ─────────────────────────────────────────────

@app.route('/api/records/latest', methods=['GET'])
def api_latest_record():
    """Dashboard: Get latest record + stats for main page"""
    try:
        latest    = load_latest_soap()
        records   = load_patient_records()
        medicines = get_medicine_history()

        return jsonify({
            'success': True,
            'latest_soap':      latest,
            'total_records':    len(records),
            'active_medicines': len(medicines),
            'medicine_list':    [m['medicine'] for m in medicines[-5:]]
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ─────────────────────────────────────────────
# RUN SERVER
# ─────────────────────────────────────────────

if __name__ == '__main__':
    # Make sure data folder exists
    os.makedirs('data', exist_ok=True)

    print("\n" + "─" * 45)
    print("  🚀  Medicure AI Platform Starting...")
    print("─" * 45)
    print("  📍  Home:   http://localhost:5000")
    print("  🤖  ARIA:   http://localhost:5000/aria")
    print("  🧠  DARA:   http://localhost:5000/dara")
    print("  🎙️   NOVA:   inside DARA page")
    print("─" * 45)
    print("  ✅  Agent 1: ARIA  — Patient Intake")
    print("  ✅  Agent 2: DARA  — Doctor Advisory")
    print("  ✅  Agent 3: NOVA  — Voice Documentation")
    print("─" * 45 + "\n")

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)