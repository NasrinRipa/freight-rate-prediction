"""
Score.py - Validation and Chart Generation for Freight Rate Predictions

This script:
1. Validates the format and content of prediction output
2. Validates December reference data
3. Generates the December prediction chart
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPECTED_ROWS = 12_000
EXPECTED_IDS = {f"TE-{index:06d}" for index in range(1, EXPECTED_ROWS + 1)}
DECEMBER_DATES = pd.date_range("2025-12-01", "2025-12-31", freq="D")
FIXED_PICKUP = "Lexington"
FIXED_DELIVERY = "Fort Wayne"
FIXED_DISTANCE = 360.0
FIXED_EQUIPMENT = "Dry Van"
FIXED_WEIGHT = 32_000.0


def fail(message: str) -> None:
    """Exit with error message"""
    raise SystemExit(f"ERROR: {message}")


def read_csv(path: Path, label: str) -> pd.DataFrame:
    """
    Safely read CSV file
    
    Args:
        path: Path to CSV file
        label: Description label for error messages
        
    Returns:
        DataFrame if successful
    """
    if not path.is_file():
        fail(f"{label} file not found: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        fail(f"could not read {label}: {exc}")


def numeric_series(frame: pd.DataFrame, column: str, label: str) -> pd.Series:
    """
    Validate and convert column to numeric series
    
    Args:
        frame: DataFrame
        column: Column name
        label: Description for error messages
        
    Returns:
        Numeric series
    """
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.isna().any() or not np.isfinite(values).all():
        fail(f"{label} contains invalid {column} values")
    return values.astype(float)


def validate_predictions(predictions: pd.DataFrame) -> None:
    """
    Validate prediction output format and content
    
    Args:
        predictions: DataFrame with predictions
        
    Raises:
        SystemExit if validation fails
    """
    print("Validating predictions...")
    
    # CHECK 1: Exact columns in exact order
    if list(predictions.columns) != ["load_id", "predicted_rate"]:
        fail("predictions must contain exactly two columns in this order: load_id,predicted_rate")
    print("  ✓ Column names and order correct")
    
    # CHECK 2: Exactly 12,000 rows
    if len(predictions) != EXPECTED_ROWS:
        fail(f"predictions must contain exactly {EXPECTED_ROWS:,} rows")
    print(f"  ✓ Row count correct ({EXPECTED_ROWS:,})")
    
    # CHECK 3: No missing or duplicate load_ids
    if predictions["load_id"].isna().any() or predictions["load_id"].duplicated().any():
        fail("predictions contains missing or duplicate load_id values")
    print("  ✓ No missing or duplicate load_ids")
    
    # CHECK 4: load_ids match template exactly
    submitted_ids = set(predictions["load_id"].astype(str))
    missing = EXPECTED_IDS - submitted_ids
    extra = submitted_ids - EXPECTED_IDS
    if missing or extra:
        fail(
            "prediction IDs do not match the validation set "
            f"(missing={len(missing)}, extra={len(extra)})"
        )
    print("  ✓ All load_ids match validation set")
    
    # CHECK 5: All predicted_rates are positive numbers
    predicted_rate = numeric_series(predictions, "predicted_rate", "predictions")
    if (predicted_rate <= 0).any():
        fail("predictions contains non-positive predicted_rate values")
    print("  ✓ All predicted rates are positive")
    
    print("✓ Predictions validation PASSED\n")


def validate_december(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Validate December reference data
    
    Args:
        frame: DataFrame with December predictions
        
    Returns:
        Sorted DataFrame if validation passes
        
    Raises:
        SystemExit if validation fails
    """
    print("Validating December predictions...")
    
    # Expect exactly these columns
    columns = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    if list(frame.columns) != columns:
        fail("December predictions must keep the original seven columns and column order")
    print("  ✓ Columns correct")
    
    # Parse and validate dates
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    if result["date"].isna().any():
        fail("December predictions contains invalid dates")
    print("  ✓ Dates valid")
    
    # Validate numeric columns
    result["distance"] = numeric_series(result, "distance", "December predictions")
    result["weight"] = numeric_series(result, "weight", "December predictions")
    result["predicted_rate"] = numeric_series(result, "predicted_rate", "December predictions")
    print("  ✓ Numeric columns valid")
    
    # CHECK 1: Exactly 31 dates (one per day in December)
    if result["date"].duplicated().any():
        fail("December predictions contains duplicate dates")
    if len(result) != 31 or set(result["date"]) != set(DECEMBER_DATES):
        fail("December predictions must contain one row for every day from 2025-12-01 to 2025-12-31")
    print("  ✓ All 31 December dates present")
    
    # CHECK 2: Fixed route (all same)
    if not result["pickup"].eq(FIXED_PICKUP).all():
        fail(f"December pickup must be {FIXED_PICKUP} for all rows")
    if not result["delivery"].eq(FIXED_DELIVERY).all():
        fail(f"December delivery must be {FIXED_DELIVERY} for all rows")
    print(f"  ✓ Route fixed: {FIXED_PICKUP} → {FIXED_DELIVERY}")
    
    # CHECK 3: Fixed distance and weight (all same)
    if not np.isclose(result["distance"], FIXED_DISTANCE).all():
        fail(f"December distance must be {FIXED_DISTANCE:g} for all rows")
    if not np.isclose(result["weight"], FIXED_WEIGHT).all():
        fail(f"December weight must be {FIXED_WEIGHT:g} for all rows")
    print(f"  ✓ Distance fixed: {FIXED_DISTANCE} miles")
    print(f"  ✓ Weight fixed: {FIXED_WEIGHT:,} lbs")
    
    # CHECK 4: Fixed equipment
    if not result["equipment"].eq(FIXED_EQUIPMENT).all():
        fail(f"December equipment must be {FIXED_EQUIPMENT} for all rows")
    print(f"  ✓ Equipment fixed: {FIXED_EQUIPMENT}")
    
    # CHECK 5: All rates positive
    if (result["predicted_rate"] <= 0).any():
        fail("December predicted_rate values must be positive")
    print("  ✓ All predicted rates positive")
    
    # Return sorted by date
    result = result.sort_values("date")
    print("✓ December validation PASSED\n")
    
    return result


def save_december_chart(december: pd.DataFrame, output: Path) -> None:
    """
    Generate and save December prediction chart
    
    Args:
        december: DataFrame with December data (sorted by date)
        output: Path to save PNG chart
    """
    print(f"Generating December prediction chart...")
    
    figure, axis = plt.subplots(figsize=(10.8, 4.8), dpi=180)
    color = "#064A56"
    
    # Plot line chart with markers
    axis.plot(
        december["date"],
        december["predicted_rate"],
        color=color,
        linewidth=2.6,
        marker="o",
        markersize=3.2,
    )
    
    # Add filled area under curve
    floor = float(december["predicted_rate"].min())
    axis.fill_between(
        december["date"],
        december["predicted_rate"],
        floor - max(10.0, floor * 0.02),
        color=color,
        alpha=0.08,
    )
    
    # Formatting
    axis.set_title(
        "Candidate: December 2025 Predicted Load Rate",
        loc="left",
        fontsize=15,
        fontweight="bold",
        pad=12
    )
    axis.set_ylabel("Predicted rate ($)")
    axis.grid(axis="y", color="#D9E2E4", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9DAFB3")
    axis.tick_params(axis="x", rotation=35)
    
    # Add explanatory text
    axis.text(
        0,
        -0.40,
        "Fixed inputs: Lexington to Fort Wayne | 360 miles | Dry Van | 32,000 lb | only date changes",
        transform=axis.transAxes,
        fontsize=9.5,
        color="#455A60",
    )
    
    # Save to file
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)
    
    print(f"✓ Chart saved: {output}\n")


def main() -> None:
    """
    Main entry point
    
    Parses arguments, validates files, and generates chart
    """
    parser = argparse.ArgumentParser(
        description="Validate candidate output files and generate the fixed December chart."
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="CSV with load_id,predicted_rate"
    )
    parser.add_argument(
        "--december-predictions",
        required=True,
        help="Completed data/december_chart_inputs.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="scorer_results",
        help="Output directory for chart"
    )
    args = parser.parse_args()

    print("="*80)
    print("  FREIGHT RATE PREDICTION - SCORER VALIDATION")
    print("="*80 + "\n")
    
    # Validate predictions
    validate_predictions(read_csv(Path(args.predictions), "predictions"))
    
    # Validate December data
    december = validate_december(read_csv(Path(args.december_predictions), "December predictions"))
    
    # Create output directory
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    
    # Generate chart
    chart = output / "candidate_december.png"
    save_december_chart(december, chart)

    # Success message
    print("="*80)
    print("  VALIDATION SUMMARY")
    print("="*80)
    print(f"Validated {EXPECTED_ROWS:,} final predictions.")
    print("Validated 31 fixed December predictions.")
    print(f"Created chart: {chart}")
    print("\nFinal validation metrics are calculated by Spotter after submission.")
    print("="*80)


if __name__ == "__main__":
    main()