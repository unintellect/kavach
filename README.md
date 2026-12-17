# Kavach v1

Finds and masks personal data in Indian text.

Model: [huggingface.co/unintellect/kavach-v1](https://huggingface.co/unintellect/kavach-v1)

[Product page](https://unintellect.com/kavach)

![Kavach: introduction and use cases](assets/kavach.gif)

## Run

Copy and paste into a terminal:

```bash
git clone https://github.com/unintellect/kavach.git
cd kavach
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python redact.py "Rahul Verma, Aadhaar 2345 6789 0124"
```

You will see:

```text
[PERSON_1], Aadhaar [AADHAAR_1]
```

- This runs the **8-bit ONNX** model. It is downloaded on the first run.
- On Windows, use `.venv\Scripts\activate` in place of the `source` line.

### Full precision

Add `--full` to run the full-precision model:

```bash
pip install torch transformers
python redact.py --full "Rahul Verma, Aadhaar 2345 6789 0124"
```

## Use in your code

Add the `Redactor` class to your code:

```python
from pii_redact import Redactor

r = Redactor()
out = r.redact("Rahul Verma, Aadhaar 2345 6789 0124")
print(out["redacted"])
```

## Settings

Pass these as `config` in your code:

```python
r = Redactor(config={
    "min_score": 0.5,
    "labels": {"AADHAAR": {"mode": "partial", "keep_last": 4}},
})
```

| Setting | Values |
|---|---|
| `min_score` | ignore finds below this confidence, from 0 to 1; `0.8`. Use `0` to mask every find |
| `labels` | per label, `mode`: `tag`, `partial`, `full` or `keep`; for `partial` also `keep_last`, `keep_first`, `mask_char` |
| `default` | mode for labels not listed; `tag` |
| `aliases` | rename labels, for example `{"PERSON": "NAME"}` |

Dates, amounts and ages stay visible unless you set a mode for them.

## Labels

| Group | Labels |
|---|---|
| Person and contact | `PERSON` `PHONE` `EMAIL` `ADDRESS` `USERNAME` `AGE` `RELIGION` |
| Dates and money | `DATE_OF_BIRTH` `PERSONAL_DATE` `DATE` `PERSONAL_AMOUNT` `AMOUNT` `CREDIT_SCORE` |
| National IDs | `AADHAAR` `PAN` `TAX_ID` `VOTER_ID` `PASSPORT` `PASSPORT_MRZ` `DRIVING_LICENSE` `VEHICLE_REG` `RATION_CARD` `NATIONAL_ID` |
| Bank and payment | `BANK_ACCOUNT` `IFSC` `UPI_ID` `PAYMENT_CARD` `CARD_EXPIRY` |
| Record numbers | `REFERENCE_ID` |
| Digital | `SECRET` `URL` `IP_ADDRESS` `DEVICE_ID` `GPS` |
| Other | `ORGANIZATION` |

## License

[Apache 2.0](LICENSE). Third-party notice in [NOTICE](NOTICE).
