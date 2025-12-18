import pandas as pd


def load_admissions(admissions_path: str) -> pd.DataFrame:
    """
    Load admissions.csv and safely parse dates.
    """
    df = pd.read_csv(admissions_path)

    # Handle multiple date formats safely
    df["AdmissionDate"] = pd.to_datetime(df["AdmissionDate"], errors="coerce")
    df["DischargeDate"] = pd.to_datetime(df["DischargeDate"], errors="coerce")

    return df


def load_vitals(vitals_path: str) -> pd.DataFrame:
    """
    Load vitals.csv and safely parse MeasurementDate.
    """
    df = pd.read_csv(vitals_path)

    df["MeasurementDate"] = pd.to_datetime(
        df["MeasurementDate"], errors="coerce"
    )

    return df


def merge_admissions_vitals(
    admissions_df: pd.DataFrame,
    vitals_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Merge vitals with admissions by PatientID.
    Aggregate vitals per admission window.
    """

    # Merge on PatientID
    merged = vitals_df.merge(
        admissions_df,
        on="PatientID",
        how="inner"
    )

    # Keep vitals within admission window
    merged = merged[
        (merged["MeasurementDate"] >= merged["AdmissionDate"]) &
        (merged["MeasurementDate"] <= merged["DischargeDate"])
    ]

    # Aggregate vitals per admission
    agg = merged.groupby(
        ["PatientID", "AdmissionDate", "DischargeDate", "Age", "Gender", "Readmitted"],
        as_index=False
    ).agg(
        avg_heart_rate=("HeartRate", "mean"),
        avg_systolic_bp=("SystolicBP", "mean")
    )

    return agg