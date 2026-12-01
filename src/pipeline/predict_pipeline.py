"""
E-commerce CLV — Prediction Pipeline
====================================
STATUS: Placeholder (implemented in Unit 6 — Deployment).

Will:
    A customer's purchase history (form / JSON)
        -> DataFrame with config.FEATURE_COLUMNS
        -> artifacts/preprocessor.pkl  (transform only, never fit)
        -> artifacts/model.pkl         (chance of buying again in the next 12 months)
        -> expected long-term value = chance x average spend of a returning customer
"""

# TODO (Unit 6): CustomData class + PredictPipeline.predict(), then Flask app
