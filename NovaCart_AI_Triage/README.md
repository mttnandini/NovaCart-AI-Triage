# NovaCart — AI Customer Complaint Triage

A **working local prototype** using the uploaded `feedback.csv` (5,263 actual customer feedback records). This is **not** a production-ready or independently validated classifier.

## Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The demo loads the shipped `model.joblib`. Open the local URL shown in the terminal (usually http://localhost:8501). For tests, install `requirements-dev.txt` with pip and run `python -m pytest -q`.

## What it does
- Analyzes a typed complaint and returns category, urgency, reason and proposed support action.
- Shows real feedback record counts, draft category chart and a feedback preview. In Explore customer feedback, select a Gold feedback ID to view the complaint alongside order and delivery details, then click Analyze.
- Exports weak draft labels for human review.
- Uses TF-IDF + Logistic Regression trained on **real text with keyword-generated weak labels**, not on ground-truth categories.
- Uses transparent rules for urgency and support recommendations.

## Limits and next steps
- **Do not describe training labels as human verified or quote accuracy.** A high predicted probability is not evidence of true accuracy.
- Labels and urgency rules need manual review, validation, and a held-out human-labeled test set.
- The feedback explorer uses `feedback_with_orders.csv` when present. Training still uses `feedback.csv`. Analysis receives only the complaint text. Order and delivery details are displayed for context.
- Suggested actions are prototype policies; team needs to approve actual support operations.
- Do not use to automatically deny refunds or make final decisions about customers.


## Category definitions

| Category | Definition | Default priority |
| --- | --- | --- |
| Missing Package | Lost or stolen shipment, or a package marked delivered that the customer cannot locate | High |
| Late Delivery | Shipment delayed or past its promised date | Medium |
| Tracking / Updates | Missing or stale shipping updates, or a request for shipment status | Medium |
| Damaged / Wrong Item | Broken, defective, wrong, or otherwise incorrect item | Medium |
| Refund / Return | Refund, return, exchange, cancellation, or related request | Medium |
| Billing / Promotion | Charge, payment, price, checkout, coupon, or discount issue | Medium |
| General Feedback | No specific complaint category applies | Low |

For multiple keyword matches, the category with the most matching patterns wins. The tie order is Missing Package, Refund / Return, Damaged / Wrong Item, Late Delivery, Tracking / Updates, then Billing / Promotion. When no category matches, the shipped model can supply a category at a top probability of 48% or greater. With a loaded model below that threshold, the triage result is **Needs Human Review**. That is a routing outcome. Reviewers still label the record with one of the seven categories using their best judgment and flag ambiguity for adjudication. If the model is unavailable, the pipeline falls back to keyword categorization and displays confidence as unavailable.

The shipped model predicts six classes. The keyword rules provide Missing Package. Displayed confidence is the model's uncalibrated top-class probability, which can refer to a different category when keywords determine the displayed result.

## Urgency rules

Priority starts at the selected category's default. The existing text rules raise it to High for recognized overdue phrases (three through seven days, ?multiple days,? or ?several days? late, overdue, or behind), repeated or unresolved contact, or explicit urgency. Missing Package starts at High. The explanation lists matched escalation reasons or the default reason. **Needs Human Review** is assigned Medium and routed to an agent even if the text also matches an escalation phrase. These are literal text rules. Review borderline wording and escalation policy before operational use.

## Verification and human evaluation

```bash
python verify_baseline.py
python evaluate_triage.py export review_sample.csv --size 100 --seed 42
python evaluate_triage.py evaluate review_sample.csv
```

The baseline verifier checks the shipped model, feedback alignment, and valid end-to-end outputs. Before running the evaluation command, have reviewers read each complaint without model predictions or delivery outcomes and fill in `reviewer_category` and `reviewer_priority` using the definitions above and Low, Medium, or High. Resolve ambiguous cases with a second reviewer and keep the original complaint text. The evaluator reports agreement with the submitted human labels for baseline model category, final triage category, and triage priority, including per-class precision, recall, F1, and support.

The Gold feedback rows overlap the source used for training. Use human-reviewed Gold records for error analysis. For a held-out estimate, supply a separately collected review CSV with the same columns and verify its provenance. The evaluator separates known source overlaps by feedback ID or normalized text. That check cannot establish independent provenance.
## Deploy to Streamlit Community Cloud

The deployable checkout includes the existing trained `model.joblib` and seven fictional
records in `data/demo/feedback_with_orders.csv`. The original customer CSVs stay local
and are ignored by Git. If present locally, the app opens the original Gold CSV first,
then the original feedback CSV. On a clean checkout, it opens the synthetic demo CSV.
Evaluation and baseline verification against the original records require the local datasets.

1. Sign in to GitHub and create an empty **private** repository named
   `novacart-ai-triage`. Leave the README, license, and .gitignore options unchecked.
2. Open PowerShell in the NovaCart project folder. Replace `YOUR_GITHUB_OWNER` with
   your GitHub username or organization. Run the commands below through
   `git diff --cached --name-only` first.

   ```powershell
   git init -b main
   git add -- .gitignore .streamlit/config.toml app.py triage.py train_model.py model.joblib requirements.txt requirements-dev.txt README.md PROJECT_STATUS.md verify_baseline.py evaluate_triage.py tests data/demo/feedback_with_orders.csv
   git diff --cached --name-only
   ```

3. Confirm the only staged CSV is `data/demo/feedback_with_orders.csv` and
   `model.joblib` is staged. Then commit and push.

   ```powershell
   git commit -m "Prepare NovaCart Streamlit demo for deployment"
   git remote add origin https://github.com/YOUR_GITHUB_OWNER/novacart-ai-triage.git
   git push -u origin main
   ```

4. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
   Authorize access to the private repository if prompted. Select **Create app** and
   **Yup, I have an app**, then use these settings.

   | Setting | Value |
   | --- | --- |
   | Repository | `YOUR_GITHUB_OWNER/novacart-ai-triage` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL | Optional. Use `novacart-ai-triage` if available. |
   | Advanced settings > Python version | **3.12** |
   | Advanced settings > Secrets | Leave blank. |

5. Save the advanced settings and click **Deploy** when you are ready. Open
   **Explore customer feedback**, select `DEMO-F001`, and click **Analyze**.
   Confirm that it shows **Late Delivery**, **High** priority, and a numeric confidence.
   The dataset card should identify the records as synthetic.

See [Adding locally hosted code to GitHub](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
and [Deploy your app on Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
