# AI-Powered Phishing Detection System

A machine learning application that analyzes email content to determine whether it is a phishing attempt or a legitimate message. The project combines Natural Language Processing (NLP) with supervised machine learning to provide quick and reliable email classification through an interactive Streamlit interface.

---

## Overview

Phishing emails remain one of the most common cyber threats, often attempting to steal personal information by impersonating trusted organizations. This project was developed to demonstrate how NLP techniques and machine learning models can be used to automatically identify suspicious email content.

The application processes the text, extracts useful patterns, and predicts whether an email is likely to be **Safe** or **Phishing**.

---

## Key Features

- Email content classification using machine learning
- Natural Language Processing for text preprocessing
- URL feature analysis
- Real-time prediction
- Confidence score for each prediction
- Risk level indicator
- Interactive Streamlit dashboard
- Support for retraining the model with a custom dataset

---

## Tech Stack

- Python
- Streamlit
- scikit-learn
- NLTK
- Pandas
- NumPy
- Joblib

---

## Project Workflow

```
Email Input
      │
      ▼
Text Cleaning
      │
      ▼
Tokenization & Preprocessing
      │
      ▼
Feature Extraction
      │
      ├── Email Text Features
      └── URL Features
      │
      ▼
Machine Learning Model
      │
      ▼
Prediction
      │
      ▼
Safe or Phishing
```

---

## Project Structure

```
PhishingDetectorAI/
│
├── main.py
├── requirements.txt
├── model/
├── dataset/
├── utils/
├── assets/
└── README.md
```

---

## Getting Started

### Clone the repository

```bash
git clone https://github.com/deepsurude0902/PhishingDetectorAI
```

Move into the project directory.

```bash
cd PhishingDetectorAI
```

---

### Create a virtual environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

---

### Install the required packages

```bash
pip install -r requirements.txt
```

---

### Launch the application

```bash
streamlit run main.py
```

The application will open in your default browser.

---

## Model Training

The application allows you to train the classifier using your own dataset.

Your CSV file should contain the following columns:

| Column | Description |
|---------|-------------|
| email_body | Email text |
| label | 0 for Safe, 1 for Phishing |

Once the dataset is uploaded, the model can be trained directly from the application interface.

---

## How It Works

1. Start the Streamlit application.
2. (Optional) Upload a dataset to train the model.
3. Enter or paste an email into the input box.
4. Run the prediction.
5. Review the generated results including:
   - Predicted class
   - Confidence score
   - Risk assessment

---

## Sample Input

### Example 1

```
Subject: Account Verification Required

Your account has been temporarily restricted.

Please verify your information immediately using the link below.

Failure to complete verification may result in account suspension.
```

Expected Result:

```
Phishing
```

---

### Example 2

```
Subject: Project Meeting

Hello Team,

This is a reminder that our weekly project meeting will be held tomorrow at 10:00 AM.

Regards,
Project Manager
```

Expected Result:

```
Safe
```

---

## Output

For every prediction, the application provides:

- Classification result
- Prediction confidence
- Estimated risk level
- Recent prediction history

---

## Future Enhancements

Some planned improvements include:

- TF-IDF feature extraction
- Transformer-based models such as BERT
- Email attachment analysis
- Integration with URL reputation services
- Explainable AI using SHAP or LIME
- Multi-language phishing detection
- Improved feature engineering for higher accuracy

---

## Contributing

Contributions are always welcome.

If you would like to improve the project:

1. Fork the repository.
2. Create a new feature branch.
3. Make your changes.
4. Commit your work.
5. Submit a Pull Request.

---

## Acknowledgements

This project was developed using several open-source Python libraries, including:

- Streamlit
- scikit-learn
- NLTK
- Pandas
- NumPy
- Joblib

---

## Project Lead

**Deep Surude**

Email: **deepsurude0@gmail.com**

---

If you find this project helpful or interesting, consider giving it a ⭐ on GitHub.