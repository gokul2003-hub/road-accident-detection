# ==========================================
# alert_manager.py
# SMART CITY IoT ALERTS & TELEMETRY MANAGER
# (Twilio SMS + MQTT V2X Telemetry Broadcaster)
# ==========================================

import os
import datetime
import json

# ------------------------------------------
# CONFIGURATION FALLBACKS
# ------------------------------------------
TWILIO_ENABLED = False  # Simulated out-of-the-box, can be loaded from env
MQTT_ENABLED = False    # Simulated out-of-the-box, V2X connected grids

INCIDENT_LOG_PATH = os.path.join("alerts", "incident_logs.txt")


def dispatch_emergency_alert(event_type, task_id, risk_score, severity="LOW", details=None):
    """
    Core alert dispatcher routing accident alerts to multiple channels:
    1. Terminal-styled visual alert box
    2. Local file incident log (alerts/incident_logs.txt)
    3. Simulated Twilio SMS notification to city traffic controllers
    4. Simulated MQTT V2I (Vehicle-to-Infrastructure) alert packet
    """
    if details is None:
        details = {}

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # ------------------------------------------
    # 1. VISUAL TERMINAL OUTPUT
    # ------------------------------------------
    print("\n" + "🔥" * 30)
    print(f"🚨 SMART CITY EMERGENCY SYSTEM ALERT: {event_type} DETECTED 🚨")
    print("🔥" * 30)
    print(f"Timestamp   : {timestamp}")
    print(f"Task ID     : {task_id}")
    print(f"Risk level  : {risk_score}%")
    print(f"Severity    : {severity}")
    if details.get("pair"):
        print(f"Vehicles    : ID {details['pair'][0]} & ID {details['pair'][1]}")
    if details.get("deceleration"):
        print(f"Deceleration: {details['deceleration']} m/s^2")
    if details.get("impact_energy"):
        print(f"Impact Force: {details['impact_energy']} kN approx")
    print("🔥" * 30 + "\n", flush=True)

    # ------------------------------------------
    # 2. LOCAL FILE INCIDENT LOGGING
    # ------------------------------------------
    try:
        os.makedirs(os.path.dirname(INCIDENT_LOG_PATH), exist_ok=True)
        log_entry = {
            "timestamp": timestamp,
            "event_type": event_type,
            "task_id": task_id,
            "risk_score": risk_score,
            "severity": severity,
            "details": details
        }
        with open(INCIDENT_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(log_entry) + "\n")
    except Exception as exc:
        print(f"Warning: Failed to write to incident log: {exc}")

    # ------------------------------------------
    # 3. SIMULATED TWILIO SMS ALERTS
    # ------------------------------------------
    _simulate_twilio_sms(event_type, task_id, risk_score, severity, timestamp)

    # ------------------------------------------
    # 4. SIMULATED MQTT V2I BROADCAST
    # ------------------------------------------
    _simulate_mqtt_v2x(event_type, task_id, risk_score, severity, timestamp, details)


def _simulate_twilio_sms(event_type, task_id, risk_score, severity, timestamp):
    """Simulates sending Twilio emergency SMS to traffic management nodes."""
    recipient_phone = os.getenv("EMERGENCY_PHONE_RECIPIENT", "+1 (555) 987-6543")
    
    sms_body = (
        f"[ML-STAD DISPATCH] {event_type} Alert! Task ID: {task_id} at {timestamp}. "
        f"Severity: {severity}. Risk: {risk_score}%. Dispatched emergency vehicle response."
    )
    
    print(f"📲 [Simulated Twilio SMS] Sent to {recipient_phone}:")
    print(f"   \"{sms_body}\"\n", flush=True)


def _simulate_mqtt_v2x(event_type, task_id, risk_score, severity, timestamp, details):
    """Simulates broadcasting MQTT V2X (V2V/V2I) warning packets to connected cars."""
    topic = "smartcity/intersection1/alerts"
    payload = {
        "event": event_type,
        "task_id": task_id,
        "timestamp": timestamp,
        "broadcast_range_meters": 500 if severity == "SEVERE" else 200,
        "warning_message": "CAUTION: COLLISION DETECTED AHEAD. SLOW DOWN IMMEDIATELY.",
        "telemetry": {
            "risk_score": risk_score,
            "severity": severity,
            "impact_vehicles": details.get("pair", [])
        }
    }
    
    print(f"🌐 [Simulated MQTT V2X] Broadcasted to topic '{topic}':")
    print(f"   {json.dumps(payload, indent=2)}\n", flush=True)
