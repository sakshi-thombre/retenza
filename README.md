# Retenza

[Explore the live prototype ↗](https://sakshi-thombre.github.io/retenza/)

Retenza is a customer retention and revenue intelligence prototype. This interactive demo explores customer churn scores, model explanations, score-weighted monthly charges, suggested retention actions, and intervention outcomes.

## Try it

Open `index.html` in a modern browser, or host this folder on any static hosting service. No build step or server is required.

## What is implemented

- Sample dashboard with 180 historical held-out customer records from IBM's Telco Customer Churn sample.
- Browser-side inference using a logistic regression model trained on the Telco dataset.
- Customer filtering, model explanations, and rules-based review prompts.
- CSV input, processed in the browser with the supported schema shown in the app.
- Intervention records in local browser storage.

## Limitations

This is a static prototype, not a production SaaS application. It has no authentication, server, database, or organization isolation. Do not use real customer data. Uploaded CSVs disappear on refresh; intervention records remain in the current browser storage. The Telco model is a proof of concept, not validated for SaaS businesses, and has no established prediction horizon. Weighted charge exposure is illustrative, not actual or forecast loss. SHAP-style linear contributions explain model output in log-odds and do not establish causation. Recommendations are rules for human review, not estimates of intervention effectiveness.

## Data attribution

The sample is derived from [IBM's Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d). The upstream repository contains an Apache 2.0 license; verify terms for the dataset and any further redistribution independently.

## Reproduce the model

Use Python 3.12 and install the dependencies in `ml/requirements.txt`. Download the CSV from the linked IBM repository, then run `python ml/train.py path/to/Telco-Customer-Churn.csv --output retenza-model.json`. The script retrains the logistic regression and exports coefficients, evaluation results, and 180 held-out demo rows. Package versions are not locked; results may differ across environments. The website embeds an existing exported model; the training script does not automatically update `index.html`.
