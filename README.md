# Gym Membership Retention AI

An AI-based machine learning project that predicts gym membership cancellation risk and suggests suitable retention offers.

## Live Application

**Try the project here:**

[Gym Membership Retention AI – Streamlit App](https://gym-membership-retention-ai-rcweu8ckpqpksenylgfcpk.streamlit.app/)

## Project Overview

Gym Membership Retention AI is a machine learning application designed to identify gym members who may be likely to cancel their memberships.

It analyzes member information, predicts cancellation risk and suggests suitable retention offers.

This project is developed as an educational prototype using synthetic gym membership data.

## Project Objectives

- Predict the possibility of gym membership cancellation.
- Identify members with low, medium and high cancellation risk.
- Analyze gym membership patterns.
- Suggest suitable retention offers.
- Display predictions and analysis through a Streamlit web application.

## Dataset

The project uses a synthetic dataset containing **900 gym member records**.

The dataset includes:

- Member ID
- Membership Plan
- Payment Failures
- Monthly Visits
- Days Since Last Visit
- Cancellation Status

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib
- Streamlit
- Google Colab
- VS Code

## Machine Learning Model

**Algorithm: Logistic Regression**

The model analyzes member information to predict the likelihood of membership cancellation.

### Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC Curve
- Confusion Matrix

**Model Accuracy: 81%**

## Risk Classification

The application classifies members into three risk categories:

| Risk Level | Cancellation Probability |
|---|---|
| Low Risk | Below 30% |
| Medium Risk | 30% to below 60% |
| High Risk | 60% and above |

## Retention Offers

Based on the predicted risk category, the application suggests:

- **Low Risk:** Loyalty Reward
- **Medium Risk:** Free Group Fitness Class
- **High Risk:** Personal Training Session

These offers are recommendations and are not automatically sent to members.

## Streamlit Application Features

The application contains two main sections:

### 1. Member Risk Scorer
- Enter gym member details.
- Predict cancellation probability.
- Display cancellation risk level.
- Suggest a suitable retention offer.

### 2. All Members Analysis
- View overall membership statistics.
- Analyze cancellation distribution.
- Explore gym membership patterns through visualizations.

## Project Visualizations

The project includes:

- Cancellation Distribution
- Gym Visits Analysis
- ROC Curve
- Confusion Matrix

## Project Structure

```text
Gym-Membership-Retention-AI/
│
├── app.py
├── gym_cancellation_model.pkl
├── gym_members_dataset.csv
├── requirements.txt
├── README.md
└── Gym Membership Cancellation final.ipynb
```

*The notebook should be uploaded to GitHub if you want it included in this repository structure.*

## How to Run the Project Locally

**Step 1:** Clone the repository.

```bash
git clone https://github.com/Anjalipatil2407/Gym-Membership-Retention-AI.git
```

**Step 2:** Open the project folder.

```bash
cd Gym-Membership-Retention-AI
```

**Step 3:** Install the required libraries.

```bash
pip install -r requirements.txt
```

**Step 4:** Run the Streamlit application.

```bash
streamlit run app.py
```

## Project Limitations

- The dataset contains synthetic records, not real gym member information.
- Predictions depend on the data used to train the model.
- Retention offers are recommendations and require human action.

## Future Scope

- Integration with real gym management systems.
- Use of larger real-world datasets.
- Improved prediction models.
- Automated membership engagement and retention tracking.

## Author

**Anjali Patil**

B.Tech – Computer Science and Engineering

ITM Skills University
