"""Recheck the two device receipts without imaging data."""

import json
from pathlib import Path
from statistics import median


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "before": "2a595044ff31a6497df5efcdeb5df7fe5a651c89a00f629dd819105707e40ebb",
        "after": "24eb2b8e0fba22c986df0423c2b26c44f1a2809f75fbc218864fa78609fef96a",
    }
    if report["source"] != expected:
        raise ValueError("Unexpected source version")
    cases = report["cases"]
    if sorted(row["case"] for row in cases) != list(range(1, 11)):
        raise ValueError("Expected ten paired rows")
    for row in cases:
        target = row["reference"]
        if len(target) != 8:
            raise ValueError("Eight official mask counts are required")
        for version in ("before", "after"):
            record = row[version]
            total = sum(abs(record["counts"][k] - value) for k, value in target.items())
            if total != record["count_abs_error"] or len(record["thresholds"]) != 4:
                raise ValueError("Report does not reproduce the saved reference")
            if not record["seconds_four_thresholds"] > 0:
                raise ValueError("Invalid time")
    print(report["device"])
    for version in ("before", "after"):
        hits = sum(row[version]["count_abs_error"] == 0 for row in cases)
        matched = sum(
            row[version]["counts"][k] == v
            for row in cases
            for k, v in row["reference"].items()
        )
        seconds = median(row[version]["seconds_four_thresholds"] for row in cases)
        print(
            f"{version}: {hits}/10 complete, {matched}/80 mask counts, {seconds * 1000:.4f} ms"
        )
        if "gm_max_abs" in cases[0][version]:
            for tissue in ["gm", "csf"]:
                largest = max(row[version][tissue + "_max_abs"] for row in cases)
                print(f"{tissue}: peak response error {largest:.6g}")
    maximum = max(row["direct_sum_max_abs"] for row in cases)
    probes = [
        row["independent_mask_mismatch"]
        for row in cases
        if "independent_mask_mismatch" in row
    ]
    print(
        f"40 thresholds: direct-sum error {maximum:.8g}, separate mask mismatches {probes}"
    )
    if len(probes) != 1:
        raise ValueError("Expected one independent voxel-wise mask check")
    return {row["case"]: row for row in cases}


if __name__ == "__main__":
    directory = Path(__file__).parent
    cpu, gpu = (
        read_report(directory / ("threshold_" + tag + ".json"))
        for tag in ["cpu", "gpu"]
    )
    for index in cpu:
        if cpu[index]["reference"] != gpu[index]["reference"]:
            raise ValueError("Different reference counts")
    delta = max(
        abs(a - b)
        for i in cpu
        for a, b in zip(cpu[i]["after"]["thresholds"], gpu[i]["after"]["thresholds"])
    )
    print(f"Peak CPU/GPU threshold difference: {delta:.8g}")
