# E-Commerce Customer Lifetime Value Prediction

## 📌 Project Overview

**E-Commerce Customer Lifetime Value Prediction** is a predictive analytics project that aims to analyze customer purchasing behavior and develop a machine learning model to estimate Customer Lifetime Value (CLV).

The project uses the **Brazilian E-Commerce Public Dataset by Olist**, which contains information about customers, orders, order items, and payments. By analyzing historical transaction data, the project seeks to understand customer spending patterns, purchase frequency, and factors associated with customer value.

## 🎯 Objective

The main objective is to develop a predictive model that estimates customer lifetime value using historical e-commerce transaction data.

The analysis seeks to answer:

- How does purchase frequency relate to customer spending?
- How much do customers spend on average?
- Which customers contribute more to total revenue?
- How does customer purchasing behavior vary?
- Which features are useful for predicting customer lifetime value?

## 📊 Predictive Analytics Approach

The project follows a structured predictive analytics workflow:

1. **Data Collection and Ingestion**  
   Load customer, order, order-item, and payment datasets into the project.

2. **Data Preparation**  
   Examine missing values, duplicate records, data types, date formats, and other data quality issues.

3. **Exploratory Data Analysis (EDA)**  
   Analyze order status, payment methods, payment values, customer spending, and purchase frequency using statistical analysis and visualizations.

4. **Feature Engineering**  
   Create customer-level features such as recency, frequency, monetary value, average order value, and customer tenure.

5. **Predictive Modeling**  
   Develop regression models using customer-level features to estimate CLV.

6. **Model Evaluation**  
   Evaluate model performance using appropriate regression metrics, including:
   - Mean Absolute Error (MAE)
   - Mean Squared Error (MSE)
   - Root Mean Squared Error (RMSE)
   - R² Score

7. **Prediction and Interpretation**  
   Use the selected model to estimate CLV for customers and understand the relationship between customer behavior and predicted value.

8. **Deployment**  
   Plan to integrate the trained model into a prediction pipeline and expose predictions through a Flask application.

## 🛠️ Tools & Technologies

- **Python** – Main programming language
- **Pandas** – Data preparation and analysis
- **NumPy** – Numerical calculations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Machine learning and model evaluation
- **Jupyter Notebook** – Exploratory analysis and experimentation
- **Flask** – Planned model deployment
- **Git and GitHub** – Version control and project management

## 📁 Project Structure

```text
E-commerce-Customer-Lifetime-Value/
│
├── data/
│   └── raw/
│       ├── olist_customers_dataset.csv
│       ├── olist_orders_dataset.csv
│       ├── olist_order_items_dataset.csv
│       └── olist_order_payments_dataset.csv
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│   ├── __init__.py
│   ├── logger.py
│   ├── exception.py
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   └── pipeline/
│       ├── train_pipeline.py
│       └── predict_pipeline.py
│
├── artifacts/
├── logs/
├── requirements.txt
├── README.md
├── .gitignore
└── test_ingestion.py
```

## 📈 Expected Results

The project aims to produce a machine learning model that estimates customer lifetime value based on relevant historical purchasing behavior.

The expected outcomes include:

- A better understanding of customer spending and purchasing patterns.
- Identification of useful customer-level predictive features.
- A baseline model for comparison with improved regression models.
- Evaluation of prediction errors using regression metrics.
- A reusable pipeline for generating CLV predictions.

## 🚧 Current Project Status

The following work has been completed:

- Project folder structure and Python environment setup.
- Requirements file and project documentation.
- Git and GitHub version control setup.
- Data ingestion component with logging and custom exception handling.
- Initial exploratory data analysis of the Olist datasets.
- Data quality checks, duplicate checks, and date conversion.
- Visualizations of customer and transaction behavior.
- An initial Linear Regression baseline experiment.
- Documentation of EDA findings and the project data story.

**Current stage:** Developing the data ingestion workflow for the next phase and preparing for feature engineering and a more meaningful CLV prediction model.

## 🔮 Future Improvements

- Engineer meaningful customer-level features.
- Define a future-oriented CLV target to avoid data leakage.
- Compare multiple regression models.
- Tune model hyperparameters.
- Improve model performance and interpretability.
- Save and reuse the selected trained model.
- Build a prediction pipeline.
- Develop a simple Flask application for CLV prediction.
