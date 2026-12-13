"""Generate the two synthetic datasets for the Decision Tree lab.

All records are artificial. They are built to behave like real banking and
hospital data: skewed incomes, missing values, mixed categories, rare outliers,
an ID column, a date column and one column that leaks the answer.

Run:  python generate_datasets.py
"""
import numpy as np
import pandas as pd

SEED = 2026


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibrate(score, target_rate, rng):
    """Shift a risk score so the share of positives is close to target_rate."""
    lo, hi = -20.0, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(score + mid).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    return (rng.random(len(score)) < sigmoid(score + mid)).astype(int)


def bank_loans(n=18_000):
    rng = np.random.default_rng(SEED)
    age = rng.integers(21, 71, n)
    education = rng.choice(["High School", "Bachelor", "Master", "PhD"], n, p=[0.38, 0.40, 0.18, 0.04])
    employment_type = rng.choice(
        ["Salaried", "Self-Employed", "Business Owner", "Contract", "Unemployed"], n,
        p=[0.55, 0.15, 0.10, 0.14, 0.06])
    edu_boost = pd.Series(education).map({"High School": 0, "Bachelor": 0.25, "Master": 0.45, "PhD": 0.6}).to_numpy()
    income = np.exp(rng.normal(10.6 + edu_boost + 0.008 * (age - 21), 0.45))
    income[employment_type == "Unemployed"] *= 0.35
    rich = rng.random(n) < 0.004                       # a few very high earners (outliers)
    income[rich] *= rng.uniform(5, 12, rich.sum())
    employment_years = np.clip(rng.normal((age - 21) * 0.45, 4), 0, 45).round(0)
    employment_years[employment_type == "Unemployed"] = 0

    credit_score = np.clip(rng.normal(680, 70, n) + 0.0004 * (income - income.mean()), 300, 850).round(0)
    late_payments = rng.poisson(np.where(credit_score < 600, 2.2, np.where(credit_score < 680, 0.8, 0.25)))
    late_payments = np.clip(late_payments, 0, 12)
    existing_loans = np.clip(rng.poisson(1.3, n), 0, 8)
    credit_util = np.clip(rng.normal(np.where(credit_score < 620, 75, 40), 18), 0, 100).round(1)

    loan_purpose = rng.choice(
        ["Debt Consolidation", "Home Improvement", "Car", "Education", "Business", "Medical", "Personal"], n,
        p=[0.30, 0.17, 0.16, 0.08, 0.09, 0.07, 0.13])
    loan_amount = np.exp(rng.normal(np.log(np.clip(income, 8_000, None) * 0.35), 0.5)).round(-2)
    loan_term = rng.choice([12, 24, 36, 48, 60], n, p=[0.08, 0.17, 0.35, 0.15, 0.25])
    interest_rate = np.clip(24 - (credit_score - 300) * 0.026 + rng.normal(0, 1.2, n), 4.5, 29.9).round(2)
    monthly_debt = loan_amount / loan_term + existing_loans * rng.uniform(80, 400, n)
    dti = np.clip(monthly_debt / (income / 12) * 100, 0, 150).round(1)

    home = rng.choice(["Own", "Mortgage", "Rent"], n, p=[0.22, 0.38, 0.40])
    marital = rng.choice(["Single", "Married", "Divorced"], n, p=[0.42, 0.46, 0.12])
    region = rng.choice(["North", "South", "East", "West", "Central"], n, p=[0.21, 0.24, 0.18, 0.2, 0.17])
    guarantor = rng.choice(["Yes", "No"], n, p=[0.18, 0.82])

    risk = (1.3 * (credit_score < 600) + 0.6 * (credit_score < 660) - 0.5 * (credit_score > 760)
            + 0.33 * late_payments + 1.1 * (dti > 45) + 0.5 * (dti > 30)
            + 0.6 * (credit_util > 80) + 0.25 * existing_loans
            + 1.0 * (employment_type == "Unemployed") + 0.35 * (employment_type == "Contract")
            + 0.2 * (employment_type == "Self-Employed")
            - 0.5 * (guarantor == "Yes") - 0.3 * (home == "Own")
            + 0.3 * (loan_term == 60) + 0.25 * (loan_purpose == "Business")
            - 0.25 * (employment_years > 10) + 0.4 * (age < 25)
            + rng.normal(0, 0.6, n))
    default = calibrate(risk, 0.18, rng)

    # Leakage: money recovered by collections AFTER a default. Unknown at application time.
    recovery = np.where(default == 1, (loan_amount * rng.uniform(0.05, 0.6, n)).round(-1), 0.0)

    dates = pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.integers(0, 3 * 365, n), unit="D")
    df = pd.DataFrame({
        "loan_id": [f"LN{100001 + i}" for i in range(n)],
        "application_date": dates.strftime("%Y-%m-%d"),
        "age": age,
        "marital_status": marital,
        "education": education,
        "employment_type": employment_type,
        "employment_years": employment_years,
        "annual_income": income.round(-2),
        "credit_score": credit_score,
        "loan_amount": loan_amount,
        "loan_term_months": loan_term,
        "interest_rate": interest_rate,
        "loan_purpose": loan_purpose,
        "existing_loans": existing_loans,
        "debt_to_income": dti,
        "credit_utilization": credit_util,
        "late_payments_12m": late_payments,
        "home_ownership": home,
        "region": region,
        "has_guarantor": guarantor,
        "recovery_amount": recovery,
        "default": default,
    })
    # Realistic gaps
    for col, rate in [("employment_years", 0.06), ("annual_income", 0.03), ("credit_score", 0.04),
                      ("home_ownership", 0.02)]:
        df.loc[rng.random(n) < rate, col] = np.nan
    return df


def hospital(n=16_000):
    rng = np.random.default_rng(SEED + 1)
    age = np.clip(rng.normal(64, 15, n), 18, 98).round(0)
    sex = rng.choice(["Female", "Male"], n, p=[0.52, 0.48])
    diagnosis = rng.choice(
        ["Heart Failure", "COPD", "Diabetes", "Pneumonia", "Kidney Disease", "Orthopedic", "Other"], n,
        p=[0.16, 0.12, 0.15, 0.14, 0.09, 0.14, 0.20])
    bmi = np.clip(rng.normal(28 + 3 * (diagnosis == "Diabetes"), 5.5), 15, 60).round(1)
    systolic = np.clip(rng.normal(132 + 0.25 * (age - 60), 18), 85, 220).round(0)
    glucose = np.clip(rng.normal(np.where(diagnosis == "Diabetes", 185, 110), np.where(diagnosis == "Diabetes", 55, 22)), 60, 450).round(0)
    hba1c = np.clip(rng.normal(np.where(diagnosis == "Diabetes", 8.4, 5.7), np.where(diagnosis == "Diabetes", 1.5, 0.5)), 4.0, 15.0).round(1)
    comorbidities = np.clip(rng.poisson(1.2 + 0.03 * (age - 50).clip(0)), 0, 9)
    prior_adm = np.clip(rng.poisson(0.4 + 0.25 * comorbidities + 0.6 * np.isin(diagnosis, ["Heart Failure", "COPD"])), 0, 12)
    los = np.clip(rng.gamma(2.0, 2.2 + 0.4 * comorbidities), 1, 60).round(0)
    long_stay = rng.random(n) < 0.005
    los[long_stay] = rng.integers(45, 120, long_stay.sum())   # rare very long stays (outliers)
    meds = np.clip(rng.poisson(4 + 1.3 * comorbidities), 0, 30)
    discharge = rng.choice(["Home", "Home with Care", "Rehab Facility", "Nursing Home", "Left Against Advice"], n,
                           p=[0.60, 0.17, 0.10, 0.10, 0.03])
    smoker = rng.choice(["Never", "Former", "Current"], n, p=[0.48, 0.32, 0.20])
    insurance = rng.choice(["Public", "Private", "Uninsured"], n, p=[0.55, 0.37, 0.08])
    lives_alone = rng.choice(["Yes", "No"], n, p=[0.27, 0.73])
    followup = rng.choice(["Yes", "No"], n, p=[0.68, 0.32])

    risk = (0.45 * prior_adm + 0.9 * np.isin(diagnosis, ["Heart Failure", "COPD"]) + 0.5 * (diagnosis == "Kidney Disease")
            - 0.6 * (diagnosis == "Orthopedic") + 0.18 * comorbidities + 0.5 * (los > 7) + 0.4 * (meds > 10)
            + 1.1 * (discharge == "Left Against Advice") + 0.35 * (discharge == "Nursing Home")
            - 0.6 * (followup == "Yes") + 0.35 * (lives_alone == "Yes") + 0.3 * (insurance == "Uninsured")
            + 0.5 * (hba1c > 9) + 0.25 * (smoker == "Current") + 0.3 * (age > 75)
            + rng.normal(0, 0.6, n))
    readmitted = calibrate(risk, 0.15, rng)

    # Leakage: only known AFTER the patient came back.
    days_to_readmit = np.where(readmitted == 1, rng.integers(1, 31, n), np.nan)

    dates = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 2 * 365, n), unit="D")
    df = pd.DataFrame({
        "patient_id": [f"PT{500001 + i}" for i in range(n)],
        "admission_date": dates.strftime("%Y-%m-%d"),
        "age": age,
        "sex": sex,
        "diagnosis_group": diagnosis,
        "bmi": bmi,
        "systolic_bp": systolic,
        "glucose_mg_dl": glucose,
        "hba1c": hba1c,
        "num_comorbidities": comorbidities,
        "prior_admissions_12m": prior_adm,
        "length_of_stay_days": los,
        "num_medications": meds,
        "discharge_type": discharge,
        "smoker": smoker,
        "insurance_type": insurance,
        "lives_alone": lives_alone,
        "followup_scheduled": followup,
        "days_to_readmission": days_to_readmit,
        "readmitted_30d": readmitted,
    })
    # HbA1c is mostly measured for diabetic patients: missing NOT at random
    not_tested = (df["diagnosis_group"] != "Diabetes") & (rng.random(n) < 0.55)
    df.loc[not_tested, "hba1c"] = np.nan
    for col, rate in [("bmi", 0.05), ("smoker", 0.04), ("systolic_bp", 0.01)]:
        df.loc[rng.random(n) < rate, col] = np.nan
    return df


if __name__ == "__main__":
    bank = bank_loans()
    bank.to_csv("bank_loan_default.csv", index=False)
    health = hospital()
    health.to_csv("hospital_readmission.csv", index=False)
    print("bank_loan_default.csv     ", bank.shape, "default rate", round(bank["default"].mean(), 3))
    print("hospital_readmission.csv  ", health.shape, "readmission rate", round(health["readmitted_30d"].mean(), 3))
