"""Measure data dimensions and chronological splits for Table 1 and extensions."""

import csv
from pathlib import Path
from zipfile import ZipFile

from numpy.lib import format as npy_format
import pandas as pd

import campaign


# Variables, timesteps and sampling interval in Table 1 of the AAAI paper.
TABLE_ONE = {
    "electricity": (321, 26304, 60), "weather": (21, 52696, 10),
    "etth1": (7, 17420, 60), "etth2": (7, 17420, 60),
    "ettm1": (7, 69680, 15), "ettm2": (7, 69680, 15), "traffic": (862, 17544, 60),
    "crop": (8, 8914, 5), "409215": (7, 103827, 15), "425012": (7, 77336, 15),
    "gtd_n": (16, 38593, 60), "gtd_s": (16, 28727, 60),
}
OUTPUT = campaign.PROJECT / "reports/paper-tables/table-1-data.csv"


def csv_data(path, target):
    with path.open(encoding="utf-8-sig", newline="") as source:
        columns = next(csv.reader(source))
    if "date" not in columns or target not in columns:
        raise ValueError(f"Missing date or target column: {path}")
    dates = pd.to_datetime(pd.read_csv(path, usecols=["date"])["date"], format="mixed")
    intervals = dates.diff().dt.total_seconds().dropna().div(60)
    usual = float(intervals.mode().iloc[0])
    return dict(channels=len(columns) - 1, time_steps=len(dates), usual_minutes=usual,
                first_time=str(dates.iloc[0]), last_time=str(dates.iloc[-1]),
                off_interval_steps=int(intervals.ne(usual).sum()), raw_shape="")


def pems_data(path):
    with ZipFile(path) as archive, archive.open("data.npy") as source:
        version = npy_format.read_magic(source)
        reader = {(1, 0): npy_format.read_array_header_1_0,
                  (2, 0): npy_format.read_array_header_2_0}[version]
        shape, _, _ = reader(source)
    steps, channels, _ = shape
    return dict(channels=channels, time_steps=steps, usual_minutes=5, first_time="", last_time="",
                off_interval_steps="", raw_shape=" × ".join(map(str, shape)))


def splits(rows, dataset):
    if dataset in ("ETTh1", "ETTh2", "ETTm1", "ETTm2"):
        per_day = 96 if dataset.startswith("ETTm") else 24
        return 360 * per_day, 120 * per_day, 120 * per_day
    if dataset.lower() == "pems":
        train, end_validation = int(rows * .6), int(rows * (.6 + .2))
        return train, end_validation - train, rows - end_validation
    train, test = int(rows * .7), int(rows * .2)
    return train, rows - train - test, test


def main():
    rows = []
    scenarios = campaign.load_manifest()["scenarios"].values()
    for data_file in dict.fromkeys(setup["data_path"] for setup in scenarios):
        settings = [setup for setup in scenarios if setup["data_path"] == data_file]
        setup = settings[0]
        name, config = setup["dataset"], setup["args"]
        path = campaign.WORKSPACE / data_file
        measured = pems_data(path) if path.suffix == ".npz" else csv_data(path, config["target"])
        expected = TABLE_ONE.get(name)
        if expected and tuple(measured[key] for key in ("channels", "time_steps", "usual_minutes")) != expected:
            raise ValueError(f"Table 1 differs for {name}: {measured}")
        if any(row["args"]["enc_in"] != measured["channels"] for row in settings):
            raise ValueError(f"Recipe channel count differs for {name}: {measured}")
        train, val, test = splits(measured["time_steps"], config["data"])
        rows.append(dict(dataset=name, scope="Table 1" if expected else "Supplement",
                         data_file=data_file, data_sha256=campaign.sha256(path), **measured,
                         split_train=train, split_val=val, split_test=test,
                         trailing_rows_excluded=measured["time_steps"] - train - val - test,
                         checked_training_settings=len(settings)))
        if any(row["data_sha256"] != rows[-1]["data_sha256"] for row in settings):
            raise ValueError(f"Data fingerprint differs: {path}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} data files and {sum(row['checked_training_settings'] for row in rows)} settings: {OUTPUT}")


if __name__ == "__main__":
    main()
