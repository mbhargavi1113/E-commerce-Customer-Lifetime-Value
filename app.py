"""
E-commerce CLV — Web App (Unit 6)
=================================
Enter a customer's purchase history and get:
  - their chance of buying again in the next 12 months
  - their expected 12-month value (chance x average spend of a returning customer)

Run locally:      python app.py        -> http://localhost:5000
Run in production (Render):  gunicorn app:app
"""

from flask import Flask, jsonify, render_template, request

from src.logger import logging
from src.pipeline.predict_pipeline import (
    CHOICE_FIELDS,
    NUMBER_FIELDS,
    CustomData,
    InvalidInput,
    PredictPipeline,
)

app = Flask(__name__)
pipeline = PredictPipeline()


def page(**kwargs):
    return render_template(
        "index.html",
        number_fields=NUMBER_FIELDS,
        choice_fields=CHOICE_FIELDS,
        choices=pipeline.config["choices"],
        avg_value=pipeline.config["avg_value_if_returning"],
        base_rate=pipeline.config["base_rate"],
        **kwargs,
    )


@app.route("/")
def index():
    return page(values={})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return index()
    values = request.form.to_dict()
    try:
        data = CustomData.from_form(values, pipeline.config["choices"])
        result = pipeline.predict(data.get_data_as_dataframe())[0]
        return page(values=values, result=result)
    except InvalidInput as e:
        return page(values=values, errors=e.errors), 400
    except Exception:
        logging.exception("Prediction failed")
        return page(values=values, errors=["Something went wrong. Please check the values and try again."]), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Same prediction as JSON: POST the form fields as a JSON object."""
    values = request.get_json(silent=True)
    if not isinstance(values, dict):
        return jsonify({"errors": ["Send the customer's details as a JSON object."]}), 400
    try:
        data = CustomData.from_form(values, pipeline.config["choices"])
        return jsonify(pipeline.predict(data.get_data_as_dataframe())[0])
    except InvalidInput as e:
        return jsonify({"errors": e.errors}), 400


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
