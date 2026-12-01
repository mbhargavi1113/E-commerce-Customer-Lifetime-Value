from setuptools import find_packages, setup

with open("requirements.txt") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="ecommerce_clv_project",
    version="0.1.0",
    description="Ecommerce CLV Project: Customer Lifetime Value prediction (Olist)",
    author="Bhargavi",
    packages=find_packages(include=["src", "src.*"]),
    install_requires=requirements,
    python_requires=">=3.10",
)
