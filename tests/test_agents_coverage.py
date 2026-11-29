import pytest

from src.prediction.agents import (
	CoordinatorAgent,
	ResourceAllocationAgent,
	RiskAssessmentAgent,
	WeatherMonitoringAgent,
)


def test_weather_severity_is_normal_at_50_rainfall():
	agent = WeatherMonitoringAgent()

	result = agent.run({
		"rainfall": 50,
		"temperature": 30,
		"humidity": 60,
		"pressure": 1000,
		"wind_speed": 5,
	})

	assert result["weather_severity"] == "Normal"


@pytest.mark.parametrize(
	("rainfall", "expected_severity"),
	[
		(50.01, "Moderate"),
		(100, "Moderate"),
		(100.01, "Severe"),
	],
)
def test_weather_severity_boundaries(rainfall, expected_severity):
	agent = WeatherMonitoringAgent()

	result = agent.run({
		"rainfall": rainfall,
		"temperature": 30,
		"humidity": 60,
		"pressure": 1000,
		"wind_speed": 5,
	})

	assert result["weather_severity"] == expected_severity


def test_weather_recommendations():
	agent = WeatherMonitoringAgent()
	normal_result = agent.run({
		"rainfall": 50,
		"temperature": 30,
		"humidity": 60,
		"pressure": 1000,
		"wind_speed": 5,
	})
	severe_result = agent.run({
		"rainfall": 100.01,
		"temperature": 30,
		"humidity": 60,
		"pressure": 1000,
		"wind_speed": 5,
	})

	assert normal_result["recommendation"] == "Continue checking official weather updates."
	assert severe_result["recommendation"] == "Review current official updates and local preparedness information."


def test_risk_assessment_priority_score():
	agent = RiskAssessmentAgent()

	first_result = agent.run(80, 75)
	second_result = agent.run(33, 33)

	assert first_result["priority_score"] == 60.0
	assert first_result["confidence"] == 75
	assert second_result["priority_score"] == 10.89


def test_resource_allocation_returns_no_operational_resources():
	result = ResourceAllocationAgent().run("Severe")

	assert result["rescue_teams"] is None
	assert result["medical_teams"] is None
	assert result["vehicles"] is None


def test_coordinator_execute():
	result = CoordinatorAgent().execute(
		"Dehradun",
		30.3165,
		78.0322,
		30,
		60,
		1000,
		5,
		120,
		90,
		80,
	)

	assert result["weather_agent"]["weather_severity"] == "Severe"
	assert result["risk_agent"]["risk_level"] == "Severe"
	assert result["communication_agent"]["advisory_only"] is True
	assert "Dehradun" in result["final_summary"]
