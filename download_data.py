"""Download the public computational inputs and verify their original byte digests."""
from hashlib import sha256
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


def ensure_inputs(root=ROOT):
    folder = Path(root) / "data" / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in INPUTS.items():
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


if __name__ == "__main__":
    ensure_inputs()
