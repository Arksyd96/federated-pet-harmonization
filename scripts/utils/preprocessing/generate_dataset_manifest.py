import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm


def _split_lesions(
    n_les: int,
    n_train: int,
    n_test: int,
    mode: str = "balanced50",
) -> Tuple[int, int]:
    """
    Repartit n_les patients avec lesion entre train (capacite n_train) et test (capacite n_test).
    - balanced50   : partage 50/50 entre test et train, borne aux capacites [max(0, n_les - n_train), n_test].
                     Ex: n_train=50, n_test=10, n_les=6  -> 3 test, 3 train (jamais 0 en test).
                     Ex: n_train=50, n_test=15, n_les=34 -> 15 test (plafond), 19 train.
    - proportional : proportionnel a n_test / (n_train + n_test), borne aux capacites.
    """
    if n_les == 0 or (n_train + n_test) == 0:
        return 0, 0
    if n_train == 0:
        return 0, min(n_les, n_test)
    if n_test == 0:
        return min(n_les, n_train), 0

    if mode == "balanced50":
        target_test = (n_les + 1) // 2
    elif mode == "proportional":
        target_test = int(round(n_les * n_test / (n_train + n_test)))
    else:
        raise ValueError(f"Mode lesion-split inconnu : {mode} (attendu: balanced50 ou proportional)")

    min_test = max(0, n_les - n_train)
    n_test_les = min(n_test, max(min_test, target_test))
    n_train_les = n_les - n_test_les
    return n_train_les, n_test_les


def build_manifest_from_catalog(
    catalog_df: pd.DataFrame,
    domain_counts: Dict[str, Tuple[int, Optional[int]]],
    lesion_split: str = "balanced50",
    seed: int = 101,
) -> pd.DataFrame:
    """
    Genere un manifeste (train / test uniquement) a partir du catalogue global :
      - Contrôle strict : erreur si n_train + n_test > patients disponibles.
      - Priorite absolue aux patients avec lesion dans les (n_train + n_test) retenus.
      - Repartition des lesions entre train et test selon lesion_split (balanced50 ou proportional).
    """
    required = {"domain", "subject_id", "pet_file", "has_lesion"}
    missing = required - set(catalog_df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le catalogue : {missing}")

    rng = np.random.RandomState(seed)
    rows = []

    for domain in sorted(domain_counts.keys()):
        n_train, n_test_req = domain_counts[domain]
        dom_df = catalog_df[(catalog_df["domain"] == domain) & (catalog_df["pet_file"].astype(str) != "")].copy()
        total_avail = len(dom_df)

        if total_avail == 0:
            raise ValueError(f"Aucun patient valide trouve dans le catalogue pour le domaine '{domain}'.")

        n_test = (total_avail - n_train) if n_test_req is None else int(n_test_req)
        if n_train < 0 or n_test < 0:
            raise ValueError(f"Effectifs negatifs invalides pour '{domain}' : train={n_train}, test={n_test}.")
        if n_train + n_test > total_avail:
            raise ValueError(
                f"Domaine '{domain}' : demande train={n_train} + test={n_test} = {n_train + n_test}, "
                f"mais seulement {total_avail} patients disponibles dans le catalogue."
            )

        pet_map = dict(zip(dom_df["subject_id"].astype(str), dom_df["pet_file"].astype(str)))
        les_ids = sorted(dom_df[dom_df["has_lesion"].astype(bool)]["subject_id"].astype(str).tolist())
        clean_ids = sorted(dom_df[~dom_df["has_lesion"].astype(bool)]["subject_id"].astype(str).tolist())
        rng.shuffle(les_ids)
        rng.shuffle(clean_ids)

        # 1. Priorite aux patients avec lesion dans le budget total (n_train + n_test)
        total_needed = n_train + n_test
        selected_les = les_ids[: min(len(les_ids), total_needed)]
        selected_clean = clean_ids[: (total_needed - len(selected_les))]

        # 2. Repartition des lesions entre train et test
        n_train_les, n_test_les = _split_lesions(len(selected_les), n_train, n_test, mode=lesion_split)
        train_les = selected_les[:n_train_les]
        test_les = selected_les[n_train_les : n_train_les + n_test_les]

        # 3. Completion avec les patients sans lesion
        n_train_clean = n_train - n_train_les
        n_test_clean = n_test - n_test_les
        train_clean = selected_clean[:n_train_clean]
        test_clean = selected_clean[n_train_clean : n_train_clean + n_test_clean]

        train_ids = train_les + train_clean
        test_ids = test_les + test_clean
        rng.shuffle(train_ids)
        rng.shuffle(test_ids)

        les_set = set(selected_les)
        for sid in train_ids:
            rows.append({
                "domain": domain,
                "subject_id": sid,
                "split": "train",
                "has_lesion": sid in les_set,
                "pet_file": pet_map[sid],
                "cache_file": "",
            })
        for sid in test_ids:
            rows.append({
                "domain": domain,
                "subject_id": sid,
                "split": "test",
                "has_lesion": sid in les_set,
                "pet_file": pet_map[sid],
                "cache_file": "",
            })

    return pd.DataFrame(rows)


def _export_one_npy(args: Tuple[str, str, str, str, str, float, int, int, bool]) -> Tuple[str, str, str, float]:
    """
    Charge un volume PET NIfTI en orientation canonique RAS, recadre a la boite englobante
    de (pet > body_threshold) + marge d'air (SANS jamais multiplier par un masque),
    et sauvegarde 1 unique fichier .npy en float16.
    """
    domain, subject_id, pet_path, out_path, rel_path, body_threshold, bbox_margin, min_crop_size, overwrite = args

    if os.path.exists(out_path) and not overwrite:
        mb = os.path.getsize(out_path) / (1024 * 1024)
        return domain, subject_id, rel_path, mb

    img = nib.as_closest_canonical(nib.load(pet_path))
    vol = np.asarray(img.dataobj, dtype=np.float32)
    shape = vol.shape

    # Boite englobante calculee directement sur pet > body_threshold (sans charger body.nii.gz)
    mask = vol > body_threshold
    if np.any(mask):
        # Projection sur chaque axe (beaucoup plus rapide que np.argwhere sur 60M voxels)
        x_idx = np.flatnonzero(mask.any(axis=(1, 2)))
        y_idx = np.flatnonzero(mask.any(axis=(0, 2)))
        z_idx = np.flatnonzero(mask.any(axis=(0, 1)))
        bounds = [(int(x_idx[0]), int(x_idx[-1]) + 1), (int(y_idx[0]), int(y_idx[-1]) + 1), (int(z_idx[0]), int(z_idx[-1]) + 1)]
    else:
        bounds = [(0, shape[0]), (0, shape[1]), (0, shape[2])]

    slices = []
    for dim_i, (lo, hi) in enumerate(bounds):
        lo = max(0, lo - bbox_margin)
        hi = min(shape[dim_i], hi + bbox_margin)
        # Garantit une taille minimale >= min_crop_size (ex: 64 pour patchs 16x64x64 ou 64^3)
        if (hi - lo) < min_crop_size and shape[dim_i] >= min_crop_size:
            deficit = min_crop_size - (hi - lo)
            lo = max(0, lo - deficit // 2)
            hi = min(shape[dim_i], lo + min_crop_size)
            lo = max(0, hi - min_crop_size)
        slices.append(slice(lo, hi))

    cropped = np.ascontiguousarray(vol[slices[0], slices[1], slices[2]], dtype=np.float16)
    np.save(out_path, cropped)
    mb = os.path.getsize(out_path) / (1024 * 1024)
    return domain, subject_id, rel_path, mb


def create_npy_cache(
    manifest_df: pd.DataFrame,
    root_dir: str,
    cache_dir: str,
    zero_shot_domains: List[str],
    body_threshold: float = 0.2,
    bbox_margin: int = 24,
    min_crop_size: int = 64,
    workers: int = 32,
    overwrite: bool = False,
    prune: bool = False,
) -> pd.DataFrame:
    """Genere 1 fichier .npy float16 par patient des domaines d'entrainement (train + test)."""
    os.makedirs(cache_dir, exist_ok=True)
    zero_shot_set = set(zero_shot_domains)

    tasks = []
    expected_files = set()
    for row in manifest_df.itertuples(index=False):
        if row.domain in zero_shot_set:
            continue
        pet_path = os.path.join(root_dir, row.domain, str(row.subject_id), row.pet_file)
        fname = f"{row.domain}__{row.subject_id}.npy"
        expected_files.add(fname)
        out_path = os.path.join(cache_dir, fname)
        rel_path = os.path.join(cache_dir, fname)
        tasks.append((
            row.domain, str(row.subject_id), pet_path, out_path, rel_path,
            body_threshold, bbox_margin, min_crop_size, overwrite,
        ))

    if prune:
        removed = 0
        for existing in os.listdir(cache_dir):
            if existing.endswith(".npy") and existing not in expected_files:
                os.remove(os.path.join(cache_dir, existing))
                removed += 1
        if removed > 0:
            print(f"Nettoyage du cache : {removed} ancien(s) fichier(s) .npy orphelin(s) supprime(s).")

    cache_map: Dict[Tuple[str, str], str] = {}
    total_mb = 0.0
    n_workers = min(workers, max(1, os.cpu_count() or 1))

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(_export_one_npy, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(tasks), desc="Export cache .npy (float16)", unit="vol"):
            dom, sid, rel_path, mb = fut.result()
            cache_map[(dom, sid)] = rel_path
            total_mb += mb

    out_df = manifest_df.copy()
    out_df["cache_file"] = [
        cache_map.get((r.domain, str(r.subject_id)), "")
        for r in out_df.itertuples(index=False)
    ]
    print(f"\nCache .npy pret dans {cache_dir} : {len(cache_map)} fichiers ({total_mb / 1024:.2f} Go en float16).")
    return out_df


def print_summary(manifest_df: pd.DataFrame, out_path: str, lesion_split: str, seed: int) -> None:
    print(f"\n=== Manifest (seed={seed}, lesion_split={lesion_split}) -> {out_path} ===")
    for dom, g in manifest_df.groupby("domain", sort=True):
        tr = g[g["split"] == "train"]
        te = g[g["split"] == "test"]
        n_cached = int((g["cache_file"].astype(str) != "").sum())
        print(
            f"  {dom:12s} | Train={len(tr):3d} (lesion={int(tr['has_lesion'].sum()):2d}, sain={int((~tr['has_lesion']).sum()):2d}) | "
            f"Test={len(te):3d} (lesion={int(te['has_lesion'].sum()):2d}, sain={int((~te['has_lesion']).sum()):2d}) | "
            f"Cache={n_cached:3d}"
        )
    tr_all = manifest_df[manifest_df["split"] == "train"]
    te_all = manifest_df[manifest_df["split"] == "test"]
    print(
        f"  {'TOTAL':12s} | Train={len(tr_all):3d} (lesion={int(tr_all['has_lesion'].sum()):3d}) | "
        f"Test={len(te_all):3d} (lesion={int(te_all['has_lesion'].sum()):3d}) | "
        f"Cache={int((manifest_df['cache_file'].astype(str) != '').sum()):3d}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Genere manifest.csv (train/test stratifie) depuis dataset_catalog.csv + cache .npy optionnel."
    )
    parser.add_argument("--catalog", type=str, default="./data/dataset_catalog.csv", help="Catalogue global pre-genere")
    parser.add_argument("--root-dir", type=str, default="./data/PET-EARL/", help="Racine des NIfTI (requis avec --create-cache)")
    parser.add_argument("-o", "--output", type=str, default="./data/manifest.csv")
    parser.add_argument("--train", type=int, default=35, help="Nombre X de patients train par domaine actif")
    parser.add_argument("--test", type=int, default=35, help="Nombre Y de patients test par domaine actif")
    parser.add_argument("--domains", type=str, nargs="+", default=None, help="Domaines d'entrainement (defaut: tous sauf zero-shot)")
    parser.add_argument("--zero-shot-domains", type=str, nargs="*", default=["curie"], help="Domaines 100%% test (0 train, non caches)")
    parser.add_argument("--lesion-split", type=str, choices=["balanced50", "proportional"], default="balanced50")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--create-cache", "--create-npy", dest="create_cache", action="store_true", help="Exporte 1 .npy float16 par patient")
    parser.add_argument("--cache-dir", type=str, default="./data/cache_npy", help="Dossier de sortie des .npy")
    parser.add_argument("--body-threshold", type=float, default=0.2, help="Seuil SUV pour la boite englobante")
    parser.add_argument("--bbox-margin", type=int, default=24, help="Marge d'air (en voxels) autour du corps")
    parser.add_argument("--min-crop-size", type=int, default=64, help="Taille minimale par axe apres recadrage")
    parser.add_argument("--overwrite-cache", action="store_true", help="Reecrit les .npy existants")
    parser.add_argument("--prune-cache", action="store_true", help="Supprime les .npy orphelins hors du manifeste")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    if not os.path.exists(args.catalog):
        raise FileNotFoundError(
            f"Catalogue introuvable : {args.catalog}. "
            f"Creez-le d'abord avec scripts/utils/preprocessing/build_dataset_catalog.py."
        )

    catalog_df = pd.read_csv(args.catalog, dtype={"domain": str, "subject_id": str, "pet_file": str})
    zero_shot = list(args.zero_shot_domains or [])

    if args.domains is not None:
        train_domains = list(args.domains)
    else:
        all_domains = sorted(catalog_df["domain"].unique().tolist())
        train_domains = [d for d in all_domains if d not in set(zero_shot)]

    domain_counts: Dict[str, Tuple[int, Optional[int]]] = {d: (args.train, args.test) for d in train_domains}
    for zs in zero_shot:
        if zs in catalog_df["domain"].values:
            domain_counts[zs] = (0, None)

    manifest_df = build_manifest_from_catalog(
        catalog_df=catalog_df,
        domain_counts=domain_counts,
        lesion_split=args.lesion_split,
        seed=args.seed,
    )

    if args.create_cache:
        manifest_df = create_npy_cache(
            manifest_df=manifest_df,
            root_dir=args.root_dir,
            cache_dir=args.cache_dir,
            zero_shot_domains=zero_shot,
            body_threshold=args.body_threshold,
            bbox_margin=args.bbox_margin,
            min_crop_size=args.min_crop_size,
            workers=args.workers,
            overwrite=args.overwrite_cache,
            prune=args.prune_cache,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    manifest_df.to_csv(args.output, index=False)
    print_summary(manifest_df, args.output, args.lesion_split, args.seed)


if __name__ == "__main__":
    main()
