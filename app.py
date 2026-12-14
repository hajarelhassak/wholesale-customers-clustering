"""API Flask et application locale de regroupement des clients."""

from __future__ import annotations

from pathlib import Path
from threading import RLock, Timer
import socket
import webbrowser

from flask import Flask, jsonify, render_template, request

import ml

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
MODEL_REGISTRY: dict[str, dict] = {}
REGISTRY_LOCK = RLock()


def _load_data():
    return ml.load_dataset(ml.DEFAULT_DATA_PATH)


def _json_error(message: str, status: int = 400):
    return jsonify({"error": message}), status


def _payload():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ValueError("Corps JSON invalide ou absent.")
    return data


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/eda")
def api_eda():
    try:
        return jsonify(ml.get_eda_data(_load_data()))
    except FileNotFoundError as exc:
        return _json_error(str(exc), 503)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), 422)


@app.post("/api/preprocessing")
def api_preprocessing():
    try:
        payload = _payload()
        return jsonify(ml.transform_preview(_load_data(), ml.PREPROCESSING_METHOD))
    except FileNotFoundError as exc:
        return _json_error(str(exc), 503)
    except (ValueError, KeyError) as exc:
        return _json_error(str(exc), 422)


@app.post("/api/experiment")
def api_experiment():
    try:
        payload = _payload()
        algorithm = payload.get("algorithm", "kmeans")
        k_value = payload.get("k", 2)
        if isinstance(k_value, bool):
            raise ValueError("K doit être un entier compris entre 2 et 6.")
        k = int(k_value)
        with REGISTRY_LOCK:
            result = ml.run_experiment(_load_data(), algorithm, k, ml.PREPROCESSING_METHOD, MODEL_REGISTRY)
        return jsonify(result)
    except FileNotFoundError as exc:
        return _json_error(str(exc), 503)
    except (ValueError, TypeError, KeyError) as exc:
        return _json_error(str(exc), 422)


@app.post("/api/compare")
def api_compare():
    try:
        payload = _payload()
        algorithms = payload.get("algorithms", ml.ALGORITHMS)
        if not isinstance(algorithms, list):
            raise ValueError("La sélection des algorithmes doit être une liste.")
        result = ml.compare_experiments(_load_data(), algorithms, ml.PREPROCESSING_METHOD)
        return jsonify(result)
    except FileNotFoundError as exc:
        return _json_error(str(exc), 503)
    except (ValueError, TypeError, KeyError) as exc:
        return _json_error(str(exc), 422)


@app.post("/api/kmeans-animation")
def api_kmeans_animation():
    try:
        payload = _payload()
        k = int(payload.get("k", 3))
        result = ml.create_kmeans_animation(_load_data(), k, ml.PREPROCESSING_METHOD)
        return jsonify(result)
    except FileNotFoundError as exc:
        return _json_error(str(exc), 503)
    except (ValueError, TypeError, KeyError) as exc:
        return _json_error(str(exc), 422)


@app.post("/api/assign")
def api_assign():
    try:
        payload = _payload()
        model_id = payload.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("Sélectionnez un modèle entraîné.")
        customer_values = payload.get("customer")
        with REGISTRY_LOCK:
            result = ml.assign_new_customer(customer_values, model_id, MODEL_REGISTRY)
        return jsonify(result)
    except ValueError as exc:
        return _json_error(str(exc), 422)


@app.get("/api/health")
def api_health():
    return jsonify({"status": "ok", "dataset_available": ml.DEFAULT_DATA_PATH.exists(), "models_in_memory": len(MODEL_REGISTRY)})


def _available_local_port(start: int = 5000, attempts: int = 20) -> int:
    """Recherche un port local libre pour éviter les conflits avec un autre service."""
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Aucun port libre trouvé entre {start} et {start + attempts - 1}.")


if __name__ == "__main__":
    port = _available_local_port()
    url = f"http://127.0.0.1:{port}"
    print(f"\nL’application de segmentation est disponible à l’adresse : {url}")
    Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
