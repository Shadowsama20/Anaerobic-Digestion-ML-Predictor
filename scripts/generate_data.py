"""Generate a synthetic anaerobic digestion dataset and save it to data/waste_metrics.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / "data" / "waste_metrics.csv"
N_ROWS = 200
RANDOM_STATE = 42


def calculate_methane_yield(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Estimate CH4 yield (L/kg VS) from empirical response curves plus noise."""
    # Methanogens peak near neutral pH.
    f_ph = np.exp(-(((df["pH_level"] - 7.2) / 0.6) ** 2))
    # Mesophilic optimum around 37-38 degC.
    f_temp = np.exp(-(((df["temperature_C"] - 38.0) / 8.0) ** 2))
    # Overloading inhibits volatile fatty acid conversion.
    f_olr = np.clip(1.0 - 0.07 * (df["organic_loading_rate"] - 2.0) ** 2, 0.3, 1.0)
    # Longer retention allows more complete degradation.
    f_hrt = 1.0 - np.exp(-df["retention_time_days"] / 12.0)
    base_yield = 420.0 * f_ph * f_temp * f_olr * f_hrt
    noise = rng.normal(0.0, 8.0, size=len(df))
    return np.clip(base_yield + noise, 0.0, None).round(2)


def generate(n_rows: int = N_ROWS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Return a reproducible synthetic dataset of operating conditions and CH4 yield."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "pH_level": rng.uniform(6.5, 8.0, n_rows).round(2),
            "temperature_C": rng.uniform(30.0, 55.0, n_rows).round(1),
            "organic_loading_rate": rng.uniform(1.0, 4.0, n_rows).round(2),
            "retention_time_days": rng.uniform(15.0, 40.0, n_rows).round(1),
        }
    )
    df["methane_yield_L_CH4"] = calculate_methane_yield(df, rng)
    return df


def main(output_path: Path = OUTPUT_PATH) -> None:
    df = generate()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
