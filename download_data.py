"""Download the public computational inputs and verify their original byte digests."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
INPUTS = {
    "pampa_ncats.tab": (
        "https://dataverse.harvard.edu/api/access/datafile/6695858",
        "18b0ae755310cad7e4b6c3cdbe4a3c9190609995103c92536d41a4536511d854",
    ),
    "approved_pampa_ncats.tab": (
        "https://dataverse.harvard.edu/api/access/datafile/6695857",
        "2b1f7275a768da97cc01c0187958e2350f40beddc5f20ade0eb6317cdaa2262c",
    ),
    "pubchem_AID1508612.csv": (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/1508612/CSV",
        "d5f4dad829f4a2972aa9a08a8cfbb74618d4ad7e9d5600b0e5c1f2df6fd381e6",
    ),
    "pubchem_AID624339.csv": (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/624339/CSV",
        "989fafe7a645c396d8f8000093762c76df7b158e31e5fb93cdbefa10c61426d5",
    ),
}
HISTORICAL_INPUT = {
    "pampa_ncats_release72.csv": (
        "https://dataverse.harvard.edu/api/access/datafile/6580521",
        "08e78ff09d62b61e76f431c248b786b6d52e234e2a7f4c0ca860aff4aa8f0395",
    ),
}


def ensure_inputs(root=ROOT, inputs=INPUTS):
    folder = Path(root) / "data" / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in inputs.items():
        target = folder / name
        if target.is_file():
            if sha256(target.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Input digest mismatch: {target}")
            print(f"Verified input {name}", flush=True)
            continue
        print(f"Downloading {name}", flush=True)
        for attempt in range(3):
            try:
                request = Request(url, headers={"User-Agent": "batch-screening-reproduction"})
                with urlopen(request, timeout=30) as response:
                    content = response.read()
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
        observed = sha256(content).hexdigest()
        if observed != expected:
            raise RuntimeError(f"Provider response changed for {name}: expected {expected}, got {observed}")
        pending = target.with_name(target.name + ".download")
        pending.write_bytes(content)
        pending.replace(target)
        print(f"Downloaded and verified {name}", flush=True)


def compare_releases(root=ROOT):
    """Compare ordered IDs, structure strings and binary labels in both releases."""
    ensure_inputs(root, {**HISTORICAL_INPUT, "pampa_ncats.tab": INPUTS["pampa_ncats.tab"]})
    raw = root / "data" / "raw"
    with (raw / "pampa_ncats_release72.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader) != ["Drug ID", "Drug", "Y"]:
            raise ValueError("Unexpected release 72 header")
        # Each original data row is itself quoted as one CSV field.
        earlier = [next(csv.reader([record])) for record, in reader]
    with (raw / "pampa_ncats.tab").open(encoding="utf-8", newline="") as stream:
        later = [(row["Drug_ID"], row["Drug"], row["Y"]) for row in csv.DictReader(stream, delimiter="\t")]
    if len(earlier) != len(later) or any(tuple(a[:2]) != b[:2] for a, b in zip(earlier, later)):
        raise ValueError("Ordered IDs or structures differ between releases")
    labels = [(int(a[2]), int(b[2])) for a, b in zip(earlier, later)]
    return {"matched_rows": len(labels), "distinct_cids": len({b[0] for b in later}),
            "flipped_binary_labels": sum({old, new} == {0, 1} for old, new in labels),
            "release72_ones": sum(old for old, _ in labels), "release73_ones": sum(new for _, new in labels)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-history", action="store_true", help="Verify the archived label inversion")
    if parser.parse_args().label_history:
        print(json.dumps(compare_releases(), indent=2))
    else:
        ensure_inputs()
