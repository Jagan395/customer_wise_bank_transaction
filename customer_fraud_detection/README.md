# Customer-specific anomaly detection for Indian banking transactions

Each of 650 customers has their own models, trained only on their own history. Four unsupervised algorithms were trained and compared. **Isolation Forest** was selected for live scoring; the other three stay available. No fraud labels are used anywhere.

An alert means "unusual for this customer". It is not a fraud probability. The data is synthetic and real-world performance is unverified: see `artifacts/reports/GENERALIZATION_REPORT.md`.

## Start here

```
pip install -r requirements.txt
python main.py predict --json examples/transaction.json
```

| You want to | Run |
|---|---|
| Inspect all files and build features | `python main.py inspect` |
| Study settings for one algorithm | `python main.py tune --algorithm isolation_forest` |
| Train one algorithm for everyone | `python main.py train --algorithm isolation_forest` |
| Train one algorithm for some customers | `python main.py train --algorithm autoencoder --customers customer_0009` |
| Compare, rank and select | `python main.py compare` |
| Create figures | `python main.py plots` |
| Refresh a customer's model safely | `python main.py refresh --customer customer_0009` |
| Run the tests | `python -m unittest` |

Algorithms: `isolation_forest`, `autoencoder`, `local_outlier_factor`, `one_class_svm`. Each trains, saves, loads and scores without the others. The full rebuild takes about 30 minutes on 6 processes; the autoencoder is about half of it.

Notebooks: `notebooks/00_full_pipeline.ipynb` has the nine separate cells. Notebooks 03 to 06 each cover one algorithm. They use three customers by default and do not overwrite the trained models.

## How it works

1. **Validate.** Every problem is counted and reported, nothing is dropped silently.
2. **Replay.** Transactions are read in time order. Features are calculated first, and only then is the transaction added to the customer's memory. Live scoring uses the same code.
3. **Split by time.** A warm-up of at least 100 rows, then 70% training, 15% validation, 15% test.
4. **Train.** Scaling and models see training rows only.
5. **Calibrate.** Thresholds come from validation scores: MODERATE 3%, HIGH 1% and EXTREME 0.2% of a customer's own normal activity. Change `ALERT_RATES` in `src/utils/config.py`.
6. **Score and explain.** Each aspect is reset to normal in turn to see how much it drives the score.

34 features cover amount, timing, frequency, channel, beneficiary and combinations. Month is stored but not modelled, because two years give only two examples of each. Mean and standard deviation are in the customer's profile; the model uses the median-based version, which one large purchase cannot distort. Device and location cannot be learned because the data has none. The service accepts them and says so.

## Large but legitimate purchases

Large amounts are never suppressed and new shops are never whitelisted. The score uses the whole context. When only the amount is unusual, the suggested action is `CONFIRM_WITH_CUSTOMER`; when other things are unusual too, it is `REVIEW` or `HOLD_AND_REVIEW`. In synthetic tests this helps but is not a clean separation: 43% of legitimate large purchases at a new shop were still flagged HIGH or above.

## Controlled baseline updates

- Every transaction counts towards recent activity.
- Only NORMAL and MODERATE ones teach the baseline. HIGH and EXTREME ones wait in quarantine until `service.review(customer, transaction, legitimate=True)`.
- `refresh` retrains without the unusual rows and replaces the model only if it still agrees with the old one. The old one is kept in `artifacts/previous_models`.
- **Known gap:** a slow attack that starts small is learned like normal behaviour. Add limits on total payments to new beneficiaries.

## Use from Python

```python
from src.inference.prediction_service import PredictionService
service = PredictionService()
result = service.predict(message)                        # commit=False for a what-if
service.review("customer_0009", "TXN10001", legitimate=True)
```

Required: `customer_id`, `transaction_id`, `transaction_amount_inr`, `transaction_type`, `transaction_timestamp`. Strongly recommended: `counterparty`, `counterparty_type`, `merchant_category` or `mcc`, `direction`, `balance_before_inr`. Without a counterparty, new beneficiaries cannot be noticed.

## Where things are

| Folder | Content |
|---|---|
| `artifacts/customer_models/<algorithm>/` | 650 models per algorithm |
| `artifacts/preprocessors/`, `artifacts/thresholds/` | Fitted scaling and thresholds per customer and algorithm |
| `artifacts/reports/` | Ranking report, data quality, tuning, comparison CSV |
| `artifacts/plots/` | Figures |
| `artifacts/logs/` | Training logs |
| `artifacts/states/`, `artifacts/live_states/` | Customer memory after the history, and after live scoring |

## Limits for production

Customer memory is kept in local files behind a single-process lock. A bank deployment needs a database, access control, encryption, monitoring and an audit trail. Model files use Python's pickle format, so load only files you created.
