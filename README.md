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
- In Complaint Explorer, search for a record and select its ID to see customer feedback, order context, and triage results. In AI Triage, you can run the same analysis manually, on a selected record, or in a CSV batch.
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
## Command Center

| Module | What it shows or does |
| --- | --- |
| Executive Dashboard | Responsive Plotly charts and counts for feedback, unique orders, triage priorities, categories, regions, carriers, trends, delivery outcomes, and ratings. |
| Complaint Explorer | Literal, case-insensitive search across feedback IDs, customer IDs, available names, order IDs, and text. Choose a record to inspect its context and predicted triage. |
| Urgent Response Center | A High-first queue with urgency reasons and suggested actions. Priority is rule-based and does not verify an SLA breach. |
| AI Triage | Analyze typed feedback, a selected record, or UTF-8 CSV batches with a `text` column. A score below 48%, unavailable confidence, or an explicit review outcome flags a record for human review. |
| Ask NovaCart Analytics | Select a sample question or type a supported equivalent. Reports use the active data and sidebar filters. The parser matches known intents and rejects unsupported questions. It runs no user-supplied Python or SQL. |
| Data Management | Replace the active dataset with one or more feedback CSVs and optional order CSVs, inspect validation notices and the last successful upload time, or restore the default dataset. |

### Uploads and metric scope

- Upload at least one UTF-8 feedback CSV with `feedback_id` and `text`. Use `order_id`
  to link feedback to order context. Optional columns include `customer_id`,
  `customer_name`, `type`, `feedback_date`, `shipping_region` (or `region`),
  `carrier`, and `rating`. Order CSVs require `order_id`. Use ISO date strings
  where possible.
- Session replacement files are combined by feedback ID and order ID. Later nonblank
  fields win. Dedicated order files take precedence for delivery context. Rows missing
  their required ID are skipped and reported. Blank feedback stays visible as
  unclassified and is flagged for review. Missing dimensions and outcomes remain unknown.
- The unfiltered order count combines unique IDs from the order files and feedback.
  Under any sidebar filter, order reports use only order IDs linked to matching feedback.
  Ratings use values from 1 through 5. Delivery outcomes use the recorded outcome when
  available, or compare promised and delivered dates when an outcome is not explicitly
  unknown. Region charts use shipping region. Categories and priority counts include
  both support tickets and reviews.
- The original source CSVs stay intact. Uploads are scoped to the current browser
  session and are not durable or real-time. The app does not enforce a separate
  administrator role. Restrict app access and upload only approved data. The demo
  does not track resolution status, validate SLA breaches, or independently validate
  model quality. Batch analysis supports up to 10,000 rows. CSV uploads are limited
  to 20 MB combined per action.

## Deploy to Streamlit Community Cloud

The deployable checkout includes the existing trained `model.joblib` and seven fictional
records in `data/demo/feedback_with_orders.csv`. The original customer CSVs stay local
and are ignored by Git. The app opens the joined Gold feedback first, then the original
feedback CSV, then the synthetic demo. With local Gold data, it also loads
`data/orders_analysis.csv` as the dedicated order file. Keep the alternate dispatch dataset
outside the upload set unless you intend to reconcile it with the order snapshot.
Evaluation and baseline verification against the original records require the local datasets.

1. Sign in to GitHub and create an empty **private** repository named
   `novacart-ai-triage`. Leave the README, license, and .gitignore options unchecked.
2. Open PowerShell in the NovaCart project folder. Replace `YOUR_GITHUB_OWNER` with
   your GitHub username or organization. Run the commands below through
   `git diff --cached --name-only` first.

   ```powershell
   git init -b main
   git add -- .gitignore .streamlit/config.toml app.py operations.py triage.py train_model.py model.joblib requirements.txt requirements-dev.txt README.md PROJECT_STATUS.md verify_baseline.py evaluate_triage.py tests data/demo/feedback_with_orders.csv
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
   **AI Triage**, select `DEMO-F001` under **Analyze a feedback record**, and click **Analyze**.
   Confirm **Late Delivery**, **High** priority, and a numeric confidence. The sidebar
   should identify the dataset as **Synthetic demo**.

See [Adding locally hosted code to GitHub](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
and [Deploy your app on Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

### Update an existing GitHub deployment

Use the existing clone and its deployment branch. If the working folder has no
`.git` directory, clone the existing repository first, then copy the named deployment files
from this workspace into that clone. The actual Gold CSVs are local-only.

```powershell
git switch main
git pull --ff-only origin main
git add -- .gitignore app.py operations.py requirements.txt README.md PROJECT_STATUS.md tests/test_demo.py tests/test_operations.py data/demo/feedback_with_orders.csv
git diff --cached --name-only
git diff --cached --check
git commit -m "Add NovaCart operations command center"
git push origin main
```

Confirm the staged list contains no secrets or original customer CSVs before committing.
Use the deployed branch if it differs from `main`. The existing Cloud entrypoint
remains `app.py` with Python 3.12 and no required secrets. Cloud picks up pushes to
the deployment branch. Check the app logs and run the synthetic-record smoke check
after the dependency update.
