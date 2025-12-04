import os
import uuid
import re
import json
from datetime import datetime

from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from flask_cors import CORS

# FILE PARSING
import PyPDF2
import docx

# ML MODEL
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# -----------------------------------------------------------
#                APP INITIALIZATION
# -----------------------------------------------------------
app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
UPLOAD_DB = os.path.join(BASE_DIR, "uploads.json")
MODEL_DIR = os.path.join(BASE_DIR, "legal-model-final")

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -----------------------------------------------------------
#                LOAD/STORE PERSISTENT UPLOAD DB
# -----------------------------------------------------------

def load_db():
    if os.path.exists(UPLOAD_DB):
        try:
            with open(UPLOAD_DB, "r") as f:
                return json.load(f)
        except:
            return []
    return []

def save_db():
    try:
        with open(UPLOAD_DB, "w") as f:
            json.dump(uploads, f, indent=2)
    except Exception as e:
        print("DB Write Error:", e)

uploads = load_db()

# -----------------------------------------------------------
#                LOAD MODEL (SAFE, NO AUTO-RELOAD)
# -----------------------------------------------------------

os.environ["TOKENIZERS_PARALLELISM"] = "false"

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
    device = 0 if torch.cuda.is_available() else -1

    nlp = pipeline(
        "token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device
    )

    print("Model loaded on:", "GPU" if device == 0 else "CPU")

except Exception as e:
    print("Model failed to load:", e)
    nlp = None


# -----------------------------------------------------------
#         MODEL CLAUSE EXTRACTION WITH CHUNKING
# -----------------------------------------------------------
def extract_model_clauses(text: str, chunk_size=4000, stride=500):

    if not nlp or not text:
        return []

    text_len = len(text)
    results = []

    if chunk_size <= stride:
        chunk_size = stride + 200

    for chunk_start in range(0, text_len, chunk_size - stride):
        chunk_end = min(chunk_start + chunk_size, text_len)
        chunk = text[chunk_start:chunk_end]

        try:
            preds = nlp(chunk)
        except Exception as e:
            print("Model error:", e)
            continue

        for p in preds:
            s = p.get("start", -1)
            e = p.get("end", -1)
            if s < 0 or e < s:
                continue

            global_s = chunk_start + s
            global_e = chunk_start + e
            label = p.get("entity_group") or p.get("entity") or p.get("label", "")

            results.append({
                "label": label,
                "score": float(p.get("score", 0)),
                "start": int(global_s),
                "end": int(global_e),
                "text": text[global_s:global_e]
            })

        if chunk_end >= text_len:
            break

    # dedupe + merge
    seen = set()
    unique = []

    for r in sorted(results, key=lambda x: (x["start"], x["end"], x["label"])):
        key = (r["label"], r["start"], r["end"])
        if key not in seen:
            seen.add(key)
            unique.append(r)

    merged = []
    for span in unique:
        if not merged:
            merged.append(span)
            continue

        prev = merged[-1]

        if span["label"] == prev["label"] and span["start"] <= prev["end"] + 1:
            merged[-1] = {
                "label": prev["label"],
                "score": max(prev["score"], span["score"]),
                "start": prev["start"],
                "end": max(prev["end"], span["end"]),
                "text": text[prev["start"]:max(prev["end"], span["end"])]
            }
        else:
            merged.append(span)

    return merged


# -----------------------------------------------------------
#                       TEXT EXTRACTION
# -----------------------------------------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_text(path, ext):
    try:
        if ext == "pdf":
            text = ""
            with open(path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() or ""
            return text

        elif ext == "docx":
            doc = docx.Document(path)
            return "\n".join(p.text for p in doc.paragraphs)

        elif ext == "txt":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

    except Exception as e:
        print("Extraction error:", e)
        return None


def extract_key_data(text):
    parties_match = re.search(r'between\s+(.+?)\s+and\s+(.+?)[\.,\n]', text, re.IGNORECASE)
    contract_date = re.search(r'(?:date|dated)[\s:]*([\w\d, ]{6,30})', text, re.IGNORECASE)
    expiry_date = re.search(r'(?:expires?|expiry)[\s:]*([\w\d, ]{6,30})', text, re.IGNORECASE)

    clause_lines = re.findall(
        r'^.*?(shall|must|agree|terminate|warrant|liability).*$', text,
        re.IGNORECASE | re.MULTILINE
    )

    parties = []
    if parties_match:
        parties = [
            parties_match.group(1).strip(),
            parties_match.group(2).strip()
        ]

    return {
        "parties": parties,
        "contractDate": contract_date.group(1).strip() if contract_date else None,
        "expiryDate": expiry_date.group(1).strip() if expiry_date else None,
        "keyClauses": clause_lines[:5]
    }


# -----------------------------------------------------------
#                         ROUTES
# -----------------------------------------------------------

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "time": datetime.now().isoformat()
    })


@app.route("/api/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "No file found"}), 400

    file = request.files["file"]

    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    file_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)
    ext = filename.rsplit(".", 1)[1].lower()

    stored_name = file_id + "." + ext
    path = os.path.join(UPLOAD_FOLDER, stored_name)
    file.save(path)

    text = extract_text(path, ext)
    if not text:
        return jsonify({"error": "Failed to read file"}), 415

    extracted = extract_key_data(text)

    try:
        ml_spans = extract_model_clauses(text)
        extracted["modelClauses"] = ml_spans
    except Exception as e:
        print("ML Error:", e)
        extracted["modelClauses"] = []

    meta = {
        "id": file_id,
        "originalName": filename,
        "storedName": stored_name,
        "createdAt": datetime.now().isoformat(),
        "extracted": extracted
    }

    uploads.append(meta)
    save_db()

    return jsonify({
        "id": file_id,
        "originalName": filename,
        "extracted": extracted
    })


@app.route("/api/uploads")
def list_uploads():
    return jsonify([
        {
            "id": u["id"],
            "originalName": u["originalName"],
            "createdAt": u["createdAt"]
        }
        for u in uploads
    ])


@app.route("/api/file/<file_id>")
def download_file(file_id):
    meta = next((u for u in uploads if u["id"] == file_id), None)
    if not meta:
        return jsonify({"error": "File not found"}), 404

    return send_from_directory(
        UPLOAD_FOLDER,
        meta["storedName"],
        as_attachment=True,
        download_name=meta["originalName"]
    )


@app.route("/api/delete/<file_id>", methods=["DELETE"])
def delete_file(file_id):
    global uploads

    meta = next((u for u in uploads if u["id"] == file_id), None)
    if not meta:
        return jsonify({"error": "Not found"}), 404

    path = os.path.join(UPLOAD_FOLDER, meta["storedName"])
    if os.path.exists(path):
        os.remove(path)

    uploads = [u for u in uploads if u["id"] != file_id]
    save_db()

    return jsonify({"message": "Deleted"})


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    prompt = data.get("prompt", "").strip().lower()
    ctx_id = data.get("contextId")

    if not prompt:
        return jsonify({"response": "Please enter a question."})

    if not ctx_id:
        return jsonify({"response": f"You asked: '{prompt}'. Please select a contract for analysis."})

    meta = next((u for u in uploads if u["id"] == ctx_id), None)
    if not meta:
        return jsonify({"response": "Contract not found."})

    extracted = meta["extracted"]
    parties = extracted.get("parties", [])
    contract_date = extracted.get("contractDate")
    expiry_date = extracted.get("expiryDate")
    regex_clauses = extracted.get("keyClauses", [])
    ml_clauses = [c.get("text", "") for c in extracted.get("modelClauses", [])]

    answer_parts = []

    # parties
    if "party" in prompt or "who" in prompt:
        answer_parts.append(
            f"Party A: {parties[0] if len(parties)>0 else 'N/A'}\n"
            f"Party B: {parties[1] if len(parties)>1 else 'N/A'}"
        )

    # dates
    if "date" in prompt or "effective" in prompt:
        answer_parts.append(f"Contract Date: {contract_date or 'Not detected'}")

    if "expire" in prompt or "deadline" in prompt or "end" in prompt:
        answer_parts.append(f"Expiry / Deadline: {expiry_date or 'Not detected'}")

    # termination
    if "terminate" in prompt or "termination" in prompt:
        hits = [c for c in ml_clauses if "terminate" in c.lower()]
        answer_parts.append(
            "Termination clauses:\n- " + "\n- ".join(hits)
            if hits else "No termination clause detected."
        )

    # obligations
    if any(k in prompt for k in ["obligation", "duty", "responsibility"]):
        hits = [c for c in ml_clauses if "shall" in c.lower() or "must" in c.lower()]
        answer_parts.append(
            "Obligations:\n- " + "\n- ".join(hits)
            if hits else "No explicit obligations detected."
        )

    # general keyword search
    keywords = prompt.split()
    matched = [t for t in ml_clauses + regex_clauses if any(k in t.lower() for k in keywords)]

    if matched:
        answer_parts.append("Relevant clauses:\n- " + "\n- ".join(set(matched)))

    if not answer_parts:
        answer_parts.append(
            "I couldn't identify an exact answer.\n"
            "Try asking about: parties, obligations, deadlines, termination, risks."
        )

    final_answer = "\n\n".join(answer_parts)
    return jsonify({"response": final_answer})


# -----------------------------------------------------------
#                       RUN SERVER
# -----------------------------------------------------------
if __name__ == "__main__":
    app.run(port=4000, debug=False, use_reloader=False)
