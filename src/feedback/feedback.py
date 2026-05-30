import json
import os
import sys
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
import config


def save_feedback(question, answer, score):
    folder = config.good_response_dir if score == 1 else config.bad_response_dir
    os.makedirs(folder, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    record = {"timestamp": timestamp, "question": question, "answer": answer}
    with open(os.path.join(folder, f"{timestamp}.json"), "w") as f:
        json.dump(record, f, indent=2)
