import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm


def _inspect_patient(args: Tuple[str, str, str]) -> dict:
    """Recense les fichiers disponibles et le statut lesionnel d'un patient."""
    domain, subject_id, root_dir = args
    sitk.ProcessObject.SetGlobalWarningDisplay(False)

    sdir = os.path.join(root_dir, domain, subject_id)
    files = sorted(os.listdir(sdir))
    files_lower = {f.lower(): f for f in files}

    pet_files = [f for f in files if f.lower().startswith("pet") and f.endswith((".nii", ".nii.gz"))]
    pet_file = pet_files[0] if pet_files else ""

    has_earl = any("earl" in f.lower() and "pseudo" not in f.lower() and f.endswith((".nii", ".nii.gz")) for f in files)
    has_liver = "liver.nii.gz" in files_lower
    has_spleen = "spleen.nii.gz" in files_lower
    has_lung = "lung.nii.gz" in files_lower
    has_brain = "brain.nii.gz" in files_lower
    has_bladder = "urinary_bladder.nii.gz" in files_lower

    lesion_voxels = 0
    lesion_path = os.path.join(sdir, "lesion.nii.gz")
    if os.path.exists(lesion_path):
        mask_img = sitk.ReadImage(lesion_path)
        mask_arr = sitk.GetArrayFromImage(mask_img)
        lesion_voxels = int(np.count_nonzero(mask_arr > 0))

    return {
        "domain": domain,
        "subject_id": subject_id,
        "pet_file": pet_file,
        "has_lesion": lesion_voxels > 0,
        "lesion_voxels": lesion_voxels,
        "has_earl": has_earl,
        "has_liver": has_liver,
        "has_spleen": has_spleen,
        "has_lung": has_lung,
        "has_brain": has_brain,
        "has_bladder": has_bladder,
    }


def main():
    parser = argparse.ArgumentParser(description="Recensement global de la base PET-EARL -> dataset_catalog.csv")
    parser.add_argument("--root-dir", type=str, default="./data/PET-EARL/")
    parser.add_argument("-o", "--output", type=str, default="./data/dataset_catalog.csv")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    if not os.path.isdir(args.root_dir):
        raise FileNotFoundError(f"Dossier racine introuvable : {args.root_dir}")

    domains = sorted([d for d in os.listdir(args.root_dir) if os.path.isdir(os.path.join(args.root_dir, d))])
    tasks = []
    for dom in domains:
        dom_dir = os.path.join(args.root_dir, dom)
        for subj in sorted(os.listdir(dom_dir)):
            if os.path.isdir(os.path.join(dom_dir, subj)):
                tasks.append((dom, subj, args.root_dir))

    rows = []
    workers = min(args.workers, max(1, os.cpu_count() or 1))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_inspect_patient, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(tasks), desc="Recensement dataset", unit="patient"):
            rows.append(fut.result())

    df = pd.DataFrame(rows).sort_values(["domain", "subject_id"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"\n=== Catalogue global sauvegarde : {args.output} ({len(df)} patients) ===")
    summary = df.groupby("domain").agg(
        total=("subject_id", "count"),
        pet_ok=("pet_file", lambda s: int((s != "").sum())),
        lesion=("has_lesion", "sum"),
        no_lesion=("has_lesion", lambda s: int((~s).sum())),
        earl=("has_earl", "sum"),
        liver=("has_liver", "sum"),
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
