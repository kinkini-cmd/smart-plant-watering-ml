import sys
sys.path.insert(0, 'src')

from smart_watering.control.safety import validate_sensor_reading, SafetyResult

reading = {"humidity": 150.0, "temperature": 25.0}
result = validate_sensor_reading(reading)
print(f"result.safe = {result.safe!r}")
print(f"result.reason = {result.reason!r}")
print(f"result.failed_checks = {result.failed_checks!r}")
print(f"type(safe) = {type(result.safe)}")
print(f"safe is False: {result.safe is False}")
print(f"safe == False: {result.safe == False}")
print(f"bool(safe) = {bool(result.safe)}")
