"""Rule-based advisory agents used by the CloudBurst prototype."""

from src.prediction.risk_utils import risk_label


class WeatherMonitoringAgent:
    def run(self, weather):
        rainfall = float(weather["rainfall"])
        if rainfall > 100:
            severity = "Severe"
        elif rainfall > 50:
            severity = "Moderate"
        else:
            severity = "Normal"

        summary = (
            f"Temperature {weather['temperature']}°C, "
            f"Humidity {weather['humidity']}%, "
            f"Pressure {weather['pressure']} hPa, "
            f"Rainfall {rainfall} mm, "
            f"Wind Speed {weather['wind_speed']} m/s."
        )
        recommendation = (
            "Continue checking official weather updates."
            if severity == "Normal"
            else "Review current official updates and local preparedness information."
        )
        return {
            "weather_summary": summary,
            "weather_severity": severity,
            "recommendation": recommendation,
        }


class RiskAssessmentAgent:
    """Apply the dashboard's shared display bands to its uncalibrated score."""

    def run(self, probability, confidence):
        band = risk_label(probability)
        display_names = {
            "LOW": "Low",
            "MODERATE": "Moderate",
            "HIGH": "High",
            "SEVERE": "Severe",
        }
        risk = display_names[band]
        priority_score = round((float(probability) * float(confidence)) / 100, 2)
        return {
            "risk_level": risk,
            "confidence": confidence,
            "reason": (
                f"Prototype model risk index is {float(probability):.1f}/100 "
                f"({risk} display band); this is not a calibrated probability."
            ),
            "priority_score": priority_score,
        }


class EvacuationPlanningAgent:
    """Return non-directive preparedness information, not evacuation decisions."""

    def run(self, risk_level):
        return {
            "evacuation_required": None,
            "decision_status": "NOT_ASSESSED",
            "urgency": "Advisory only",
            "action_plan": [
                "Check current official bulletins from IMD and local disaster-management authorities.",
                "Follow instructions issued by competent local officials.",
                "Keep household emergency contacts and essential items accessible.",
            ],
            "decision_note": (
                "This prototype does not determine whether or where anyone should evacuate."
            ),
        }


class ResourceAllocationAgent:
    """Avoid generating false operational staffing or deployment requirements."""

    def run(self, risk_level):
        return {
            "rescue_teams": None,
            "medical_teams": None,
            "vehicles": None,
            "resource_status": (
                "No operational resource estimate is produced; deployment decisions "
                "require verified local data and authority review."
            ),
        }


class CommunicationAgent:
    """Generate a manually reviewed advisory draft, never an official warning."""

    def run(self, location, risk_level):
        message = (
            f"Model-generated advisory for {location}: model band {risk_level}. "
            "This is not an official warning and does not issue evacuation instructions. "
            "Check current IMD bulletins and instructions from your State/District "
            "Disaster Management Authority. Do not use model outputs to choose routes "
            "or decide whether to evacuate."
        )
        return {
            "sms_alert": message,
            "email_alert": message,
            "dashboard_alert": message,
            "advisory_only": True,
        }


class CoordinatorAgent:
    def __init__(self):
        self.weather_agent = WeatherMonitoringAgent()
        self.risk_agent = RiskAssessmentAgent()
        self.evac_agent = EvacuationPlanningAgent()
        self.resource_agent = ResourceAllocationAgent()
        self.comm_agent = CommunicationAgent()

    def execute(
        self,
        location,
        latitude,
        longitude,
        temperature,
        humidity,
        pressure,
        wind_speed,
        rainfall,
        probability,
        confidence,
    ):
        weather_data = {
            "temperature": temperature,
            "humidity": humidity,
            "pressure": pressure,
            "wind_speed": wind_speed,
            "rainfall": rainfall,
        }
        weather_result = self.weather_agent.run(weather_data)
        risk_result = self.risk_agent.run(probability, confidence)
        evac_result = self.evac_agent.run(risk_result["risk_level"])
        resource_result = self.resource_agent.run(risk_result["risk_level"])
        comm_result = self.comm_agent.run(location, risk_result["risk_level"])

        final_summary = (
            f"{risk_result['risk_level']} model-score band for {location}. "
            "Advisory only; not an official warning or evacuation decision."
        )
        return {
            "weather_agent": weather_result,
            "risk_agent": risk_result,
            "evacuation_agent": evac_result,
            "resource_agent": resource_result,
            "communication_agent": comm_result,
            "final_summary": final_summary,
        }
