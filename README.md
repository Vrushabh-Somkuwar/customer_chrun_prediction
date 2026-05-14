# Telco Churn Analysis and Modeling

![Telco Churn Analysis Visualization](https://media.licdn.com/dms/image/D4D12AQHehFjrFpLb-A/article-cover_image-shrink_600_2000/0/1692565495463?e=2147483647&v=beta&t=F8D7OMubiV8KRptPaN-v1UnoGMcsSOEop8RhEKXirTk)

## About the Project
Telco Churn Analysis is a project that analyzes and predicts customer churn rates in the telecommunications sector. This project aims to understand churn tendencies using customer data and develop strategies to prevent them. 

**NEW:** This project now includes a beautiful, interactive User Interface (UI) built with Streamlit, designed to make presenting the findings and predicting new customer churn extremely easy!

---

## 🚀 How to Run the Beautiful UI (Step-by-Step)

Follow these simple steps to start the interactive application on your computer.

### Step 1: Open the Terminal
Open your terminal (Command Prompt or PowerShell on Windows, Terminal on Mac/Linux) and navigate to this project folder. 
For example, if the folder is on your Desktop:
```bash
cd Desktop/Customer-Churn-Analyzer-with-ML
```

### Step 2: Install the Requirements
You need to install the required Python libraries. Run the following command:
```bash
pip install -r requirements.txt
```
*(Wait a few minutes for the installation to complete.)*

### Step 3: Start the Application
Run the Streamlit application using this command:
```bash
streamlit run app.py
```

### Step 4: View the UI!
Once you run the command in Step 3, your default web browser will automatically open a new tab showing the **Telco Customer Churn Analyzer**.
- Explore the **Dashboard (EDA)** tab to see interactive charts of customer data.
- Switch to the **Churn Predictor** tab to enter a dummy customer's details and let the Machine Learning model predict if they will churn!

---

## Technical Details

### Run Scripts
Navigate to the `src` folder and execute the scripts found there. These scripts perform feature engineering and train models behind the scenes.

### Examine Analysis Results
Open and run the Jupyter notebooks located in the `notebooks` folder. These notebooks include topics such as:

* Advanced Exploratory Data Analysis
* Feature Engineering
* Machine Learning Modelling (Specifically, XGBoost, LightGBM, RandomForest, DecisionTreeClassifier, and Stacking Classifier were implemented)

### Data Sets
Data sets used in this project are located in the `data` folder.

## Contribution
If you would like to contribute to the project, please follow these steps:

* Fork the project.
* Add your feature or correction.
* Send a pull request along with your changes.

## License
This project is licensed under MIT License. For more information, see the LICENSE file.
