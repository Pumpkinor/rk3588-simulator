"""Fake wiringpi module used by the simulator runtime.

The real app calls wiringPiSetup/pinMode/digitalRead/digitalWrite.  Pin states
are kept in a JSON file so the simulator console can inject trigger/light
events without changing the application.
"""
import json
import os
import threading

_STATE = os.environ.get("SIM_GPIO_STATE", "/run/sim/gpio.json")
_LOCK = threading.Lock()
_INPUT_PINS = {0, 1, 2, 8}
_OUTPUT_PINS = {5, 7}


def _load():
    try:
        with open(_STATE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save(data):
    try:
        os.makedirs(os.path.dirname(_STATE), exist_ok=True)
        with open(_STATE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def wiringPiSetup():
    return 0


def pinMode(pin, mode):
    return 0


def digitalRead(pin):
    with _LOCK:
        data = _load()
        # Default high: the GPIO trigger loop sees no active trigger.
        return int(data.get("inputs", {}).get(str(pin), 1))


def digitalWrite(pin, value):
    with _LOCK:
        data = _load()
        data.setdefault("outputs", {})[str(pin)] = int(value)
        _save(data)
    return 0


def wiringPiSetupGpio():
    return 0


def wiringPiSetupPhys():
    return 0


def delay(ms):
    return 0


def delayMicroseconds(us):
    return 0
