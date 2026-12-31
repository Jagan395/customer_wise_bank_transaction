# 650 customers: the first 250 plus 400 more

Synthetic Indian transactions (FIH26), not real bank customers. 1,598,863 transactions, 17 columns, one file per customer in `customers/`.

- **How the 400 were chosen:** from the 1,224 customers that passed every quality rule but were not in the first 250. Same scores, rules and behaviour groups, with extra credit for differing from customers already chosen. No fraud or mule labels were used.
- **`customer_list_650.csv`:** each customer's batch (`first_250` or `added_400`), suitability, group and scores.
- **Suitability:** 403 High, 229 Medium, 18 Low. This rates the data and does not guarantee results on real transactions.
- **Changes to the originals:** six columns removed (category_derived, device_id, device_os, latitude, longitude, auth_method). No row or value was changed.

| | First 250 | Added 400 |
|---|---|---|
| High / Medium / Low | 171 / 72 / 7 | 232 / 157 / 11 |
| Average score | 91.1 | 88.8 |
| Average artifact score (lower is better) | 4.7 | 4.9 |
| Median transactions | 2,386 | 2,137 |

**Limits**
- Only 27 of the 400 additions come from the cash, high-value and trader-like groups, because few of those customers passed the quality rules.
- UPI payments to people are too small: 84% are Rs 500 or less, against about 59% published.
- 768 of 1,488 RTGS payments are below the Rs 2 lakh minimum, so RTGS amounts are unreliable.
- Most customers follow nearly the same daily clock.

**Labels, checked only after selection**
- Flagged as mule accounts (13): customer_0100, 0639, 0765, 0835, 0876, 1231, 1367, 1458, 1646, 1760, 2301, 2470, 2642
- Contain a reported fraud transaction (10): customer_0292, 0561, 0752, 1144, 1303, 1659, 1868, 2549, 2984, 2996
