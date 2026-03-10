import requests
import json

url = "http://127.0.0.1:5000/predict"
headers = {"Content-Type": "application/json"}

data = {
    "customer_id": 100002,
    "age": 27,
    "gender": "Male",
    "subscription_type": "Premium",
    "watch_hours": 124,
    "last_login_days": 3,
    "region": "Asia",
    "device": "TV",
    "monthly_fee": 699,
    "payment_method": "Credit Card",
    "number_of_profiles": 3,
    "avg_watch_time_per_day": 2.7,
    "favorite_genre": "Action"
}




response = requests.post(url, headers=headers, data=json.dumps(data))
print("Status Code:", response.status_code)
print("Response:", response.json())
