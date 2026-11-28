"""List exact full-InChIKey matches across the two public NCATS input files."""
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def records(filename, series):
    frame = pd.read_csv(RAW / filename, sep="\t")
    frame["full_inchikey"] = [
        Chem.MolToInchiKey(Chem.MolFromSmiles(smiles)) for smiles in frame.Drug
    ]
    return frame.rename(columns={
        "Drug_ID": series + "_cid", "Y": series + "_label", "Drug": series + "_smiles"
    })


if __name__ == "__main__":
    RDLogger.DisableLog("rdApp.*")
    matches = records("pampa_ncats.tab", "main").merge(
        records("approved_pampa_ncats.tab", "companion"), on="full_inchikey"
    ).sort_values("main_cid")
    matches["label_agreement"] = matches.main_label == matches.companion_label
    assert len(matches) == 4 and matches.label_agreement.sum() == 1
    folder = ROOT / "results" / "validation"
    folder.mkdir(parents=True, exist_ok=True)
    matches.to_csv(folder / "structure_overlaps.csv", index=False)
