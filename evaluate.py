import json
import requests
import nltk
import os
import time

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from pycocoevalcap.cider.cider import Cider

# -------- DOWNLOADS --------
nltk.download('punkt')

# -------- CONFIG --------
INPUT_FILE = "/home/iitb/kk/wxz/_bot/data/test_rules1.json"
OUTPUT_FILE = "/home/iitb/kk/wxz/_bot/evaluation/evaluation_results_rules1.json"
CHATBOT_URL = "http://127.0.0.1:8080/get"

# -------- METRICS --------
smooth = SmoothingFunction().method1
rouge = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
cider_scorer = Cider()

# -------- HELPER FUNCTIONS --------

def get_chatbot_response(question):
    for attempt in range(3):  # retry mechanism
        try:
            response = requests.post(
                CHATBOT_URL,
                data={"msg": question},
                timeout=20
            )

            if response.status_code != 200:
                print(f"❌ Bad status code: {response.status_code}")
                continue

            return response.text.strip()

        except Exception as e:
            print(f"⚠️ Retry {attempt+1} failed:", e)
            time.sleep(2)

    return ""  # fallback if all retries fail


def compute_bleu(expected, predicted):
    ref = [nltk.word_tokenize(expected.lower())]
    hyp = nltk.word_tokenize(predicted.lower())

    if len(hyp) == 0:
        return 0, 0

    bleu1 = sentence_bleu(ref, hyp, weights=(1, 0, 0, 0), smoothing_function=smooth)
    bleu4 = sentence_bleu(ref, hyp, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

    return bleu1 * 100, bleu4 * 100


def compute_rouge(expected, predicted):
    if predicted.strip() == "":
        return 0, 0

    scores = rouge.score(expected, predicted)
    return scores['rouge1'].fmeasure * 100, scores['rougeL'].fmeasure * 100


def compute_cider(expected, predicted):
    if predicted.strip() == "":
        return 0

    try:
        gts = {0: [expected]}
        res = {0: [predicted]}
        score, _ = cider_scorer.compute_score(gts, res)
        return score * 100
    except Exception as e:
        print("⚠️ CIDEr error:", e)
        return 0


def clamp(x):
    return max(0, min(100, x))


# -------- LOAD INPUT --------
with open(INPUT_FILE, "r") as f:
    data = json.load(f)

# -------- LOAD EXISTING OUTPUT (for resume) --------
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE, "r") as f:
        results = json.load(f)
else:
    results = {}

# -------- MAIN LOOP --------
for topic, qa_list in data.items():
    print(f"\n🔹 Evaluating topic: {topic}")

    if topic not in results:
        results[topic] = []

    completed_ids = set(item["id"] for item in results[topic])

    for qa in qa_list:
        qid = qa["id"]

        if qid in completed_ids:
            print(f"⏩ Skipping {topic}-{qid} (already done)")
            continue

        question = qa["question"]
        expected = qa["expected_answer"]

        print(f"▶ Running {topic} - {qid}")

        chatbot_answer = get_chatbot_response(question)

        if chatbot_answer == "":
            print(f"⚠️ Empty response for {topic}-{qid}")

        # -------- METRICS --------
        bleu1, bleu4 = compute_bleu(expected, chatbot_answer)
        rouge1, rougeL = compute_rouge(expected, chatbot_answer)
        cider = compute_cider(expected, chatbot_answer)

        result_entry = {
            "id": qid,
            "question": question,
            "expected_answer": expected,
            "chatbot_answer": chatbot_answer,
            "Bleu1Score": round(clamp(bleu1), 2),
            "Bleu4Score": round(clamp(bleu4), 2),
            "Rouge1Score": round(clamp(rouge1), 2),
            "RougeLScore": round(clamp(rougeL), 2),
            # "CiderDScore": round(clamp(cider), 2)
        }

        results[topic].append(result_entry)

        # -------- SAVE AFTER EACH QUERY --------
        with open(OUTPUT_FILE, "w") as f:
            json.dump(results, f, indent=4)

        print(f"✅ Saved {topic}-{qid}")

        # -------- OPTIONAL DELAY --------
        time.sleep(1)  # prevents overload

print("\n🎉 Evaluation completed safely. Results saved.")