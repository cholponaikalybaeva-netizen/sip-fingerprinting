from flask import Flask, request, jsonify
import imagehash
from PIL import Image
import requests
import replicate
import os
from io import BytesIO

app = Flask(__name__)

REPLICATE_API_TOKEN = os.environ.get("REPLICATE_API_TOKEN")


def download_image(url):
    """Download image from URL and return as PIL Image."""
    headers = {"User-Agent": "SIP-Fingerprinting/1.0"}
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    return Image.open(BytesIO(response.content)).convert("RGB")


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "Style Identity Platform fingerprinting service is running"})


@app.route("/fingerprint", methods=["POST"])
def fingerprint():
    """
    Accepts: { "image_url": "https://..." }
    Returns: { "dhash": "abc123...", "clip_embedding": [...768 floats...] }
    """
    data = request.get_json()

    if not data or "image_url" not in data:
        return jsonify({"error": "Missing image_url in request body"}), 400

    image_url = data["image_url"]

    try:
        # --- Step 1: Download the image ---
        img = download_image(image_url)

        # --- Step 2: Compute perceptual hash (dHash) ---
        dhash_value = str(imagehash.dhash(img, hash_size=8))
        # This produces a 16-character hex string representing the 64-bit hash

        # --- Step 3: Get CLIP embedding via Replicate ---
        # Model: andreasjansson/clip-features
        # Returns a 512-float embedding vector for the image
        output = replicate.run(
            "andreasjansson/clip-features:75b33f253f7714a281ad3e9b28f63e3232d583716ef6718f2e46641077ea040a",
            input={"inputs": image_url}
        )

        # Replicate returns a list with one item — the embedding dict
        clip_embedding = output[0]["embedding"] if output else []

        return jsonify({
            "dhash": dhash_value,
            "clip_embedding": clip_embedding,
            "image_url": image_url,
            "status": "success"
        })

    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Could not download image: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500


@app.route("/dhash-only", methods=["POST"])
def dhash_only():
    """
    Simpler endpoint — just dHash, no Replicate needed.
    Use this first to test the service before adding CLIP.
    Accepts: { "image_url": "https://..." }
    Returns: { "dhash": "abc123..." }
    """
    data = request.get_json()

    if not data or "image_url" not in data:
        return jsonify({"error": "Missing image_url"}), 400

    try:
        img = download_image(data["image_url"])
        dhash_value = str(imagehash.dhash(img, hash_size=8))
        return jsonify({"dhash": dhash_value, "status": "success"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
