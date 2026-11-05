# Flask server for retrieval evaluation using the retrieval_eval module.
# Will be used from n8n workflow to trigger evaluation and get results.
from flask import Flask, jsonify, request
from retrieval_eval import METHODS, run_eval

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "OK"})    

@app.route("/eval", methods=["POST"])
def evaluate():
    data = request.get_json(silent=True) or {}
    method = data.get("method", "qwen3-embedding:4b")
    note = data.get("note", "")

    if method not in METHODS:
        return jsonify({"error": "Invalid method"}), 400

    result = run_eval(method, note=note)
    return jsonify({k: result[k] for k in ("method", "overall", "by_category")})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)