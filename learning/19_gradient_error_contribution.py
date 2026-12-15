
import json
import os

INPUT_PATH = "runs/adamw_difference_diagnosis.json"

print("=" * 65)
print("19. Gradient Error Contribution Analysis")
print("=" * 65)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(INPUT_PATH)

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

global_data = data["global"]
bins = global_data["gradient_magnitude_bins"]

total_error_sq = global_data["update_difference_squared_norm"]
total_coordinates = global_data["parameter_coordinates"]

results = []

for name, item in bins.items():
    n = item["coordinates"]
    rms = item["rms_update_difference"]

    # Recover squared update error in this gradient interval
    error_sq = (rms ** 2) * n if n else 0.0

    error_ratio = (
        error_sq / total_error_sq * 100
        if total_error_sq > 0 else 0.0
    )

    coordinate_ratio = (
        n / total_coordinates * 100
        if total_coordinates > 0 else 0.0
    )

    results.append({
        "gradient_range": name,
        "coordinates": n,
        "coordinate_ratio": coordinate_ratio,
        "rms_difference": rms,
        "error_squared": error_sq,
        "error_contribution": error_ratio,
    })

print("\n[1] Gradient Interval Contributions")

print(
    f"{'Gradient Range':30s}"
    f"{'Coordinates':>14s}"
    f"{'Coord %':>10s}"
    f"{'Error %':>12s}"
)

for x in results:
    print(
        f"{x['gradient_range']:30s}"
        f"{x['coordinates']:14,d}"
        f"{x['coordinate_ratio']:9.4f}%"
        f"{x['error_contribution']:11.4f}%"
    )

print("\n[2] Verification")

reconstructed_error = sum(
    x["error_squared"] for x in results
)

print("Global error squared:", total_error_sq)
print("Reconstructed error:", reconstructed_error)

relative_error = abs(
    reconstructed_error - total_error_sq
) / max(total_error_sq, 1e-30)

print("Reconstruction relative error:", relative_error)

print("\n[3] Small Gradient Contribution")

small_groups = results[:2]

small_error = sum(
    x["error_squared"] for x in small_groups
)

small_ratio = (
    small_error / total_error_sq * 100
    if total_error_sq > 0 else 0
)

small_coordinates = sum(
    x["coordinates"] for x in small_groups
)

small_coordinate_ratio = (
    small_coordinates / total_coordinates * 100
)

print("Small-gradient coordinates:", small_coordinates)
print(f"Coordinate proportion: {small_coordinate_ratio:.4f}%")
print(f"Error contribution: {small_ratio:.4f}%")

print("\n[4] Final Summary")

largest = max(
    results,
    key=lambda x: x["error_contribution"]
)

print("Largest error contributor:", largest["gradient_range"])
print(f"Contribution: {largest['error_contribution']:.4f}%")

print("\nAnalysis completed!")
