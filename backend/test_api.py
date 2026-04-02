import requests
import json

url = "http://localhost:8000/analyze/text"

test_cases = [
    "I am so happy today, everything is wonderful!", # Expect joy (Primary OR Fallback)
    "Hello.", # Ambiguous English
    "मैं आज बहुत खुश हूँ", # Hindi text -> should work now
]

for text in test_cases:
    print(f"\n--- Testing: '{text}' ---")
    data = {"text": text}
    try:
        response = requests.post(url, json=data)
        print(f"Status Code: {response.status_code}")
        print(json.dumps(response.json(), indent=2))
    except Exception as e:
        print(f"Request failed: {e}")
