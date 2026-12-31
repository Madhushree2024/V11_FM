"""Local advisory review in the isolated V11_FM2 project."""
import csv
import json
import threading

from dino_live import review

from flask import jsonify, send_from_directory, url_for


def install_reviews(app, root, job_directory):
    model_dir = root / "dino"
    review_dir = model_dir / "review"
    lock = threading.Lock()

    @app.get("/dino/<job_id>/<name>")
    def dino_file(job_id, name):
        if not job_directory(job_id) or name != "rim_scores.csv":
            return jsonify(error="Review file not found"), 404
        return send_from_directory(review_dir / job_id, name, as_attachment=True)

    @app.post("/api/dino/<job_id>")
    def dino_review(job_id):
        folder = job_directory(job_id)
        if not folder or not (folder / "result.json").is_file():
            return jsonify(error="Finish the scan before requesting review."), 404
        if not lock.acquire(blocking=False):
            return jsonify(error="A DINOv2 review is already running."), 409
        try:
            result = json.loads((folder / "result.json").read_text(encoding="utf8"))
            items = list(enumerate(result.get("rim_paths") or [], 1))
            if not items:
                raise ValueError("No rim paths")
            values = review((folder / "panorama.jpg").read_bytes(), items, exclude=job_id)
            labels = json.loads((model_dir / "labels.json").read_text(encoding="utf-8-sig"))
            output = review_dir / job_id
            output.mkdir(parents=True, exist_ok=True)
            temporary = output / "rim_scores.tmp"
            lines = []
            with temporary.open("w", newline="", encoding="utf8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Line", "Surface similarity margin", "Review", "Reference label"])
                for (number, _), value in zip(items, values):
                    if value > 0:
                        lines.append(number)
                    writer.writerow([number, round(value, 5),
                                     "Inspect surface" if value > 0 else "Rim candidate",
                                     labels.get(job_id, {}).get(str(number), "")])
            temporary.replace(output / "rim_scores.csv")
            return jsonify(lines=lines, report=url_for("dino_file", job_id=job_id, name="rim_scores.csv"))
        except (OSError, ValueError, TypeError):
            app.logger.exception("DINOv2 review failed")
            return jsonify(error="DINOv2 could not review this scan. A finished panorama with fitted rim paths is required."), 422
        finally:
            lock.release()
