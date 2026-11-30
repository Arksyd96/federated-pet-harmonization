import multiprocessing
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torchio as tio
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader


class Float32Lambda:
    def __init__(self):
        pass

    def __call__(self, subject):
        for image in subject.get_images(intensity_only=True):
            image.data = image.data.float()
        return subject

# Définition des types pour plus de clarté
SplitConfigType = Union[
    float, 
    Tuple[int, int], 
    List[Union[float, Tuple[int, int]]]
]

# class Float32Lambda:
#     def __call__(self, sample):
#         return sample
    
class CropToVOI(tio.Transform):
    def __init__(self, min_shape, **kwargs):
        super().__init__(**kwargs)
        self.min_shape = min_shape

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:
        if 'voi' not in subject:
            return subject
        
        # Récupération des données du masque (Shape: C, W, H, D)
        mask_data = subject[ 'voi' ].data
        nonzero = torch.nonzero(mask_data > 0)
        
        if nonzero.numel() == 0:
            return subject  # Masque vide, on renvoie le volume entier
        
        # Les dimensions spatiales sont aux index 1, 2, 3 du tenseur nonzero
        min_w, max_w = nonzero[:, 1].min().item(), nonzero[ :, 1 ].max().item()
        min_h, max_h = nonzero[:, 2].min().item(), nonzero[ :, 2 ].max().item()
        min_d, max_d = nonzero[:, 3].min().item(), nonzero[ :, 3 ].max().item()
        
        # Récupération des dimensions max de l'image
        w, h, d = subject[ 'source' ].spatial_shape
        target_w, target_h, target_d = self.min_shape

        # Fonction interne pour étendre la Bounding Box de manière sécurisée
        def expand_dim(c_min, c_max, max_limit, target_size):
            size = c_max - c_min + 1
            if size < target_size:
                diff = target_size - size
                pad_before = diff // 2
                pad_after = diff - pad_before
                
                c_min -= pad_before
                c_max += pad_after
                
                # Si on déborde à gauche/en bas (ex: lésion près de la peau)
                if c_min < 0:
                    c_max += abs(c_min)
                    c_min = 0
                # Si on déborde à droite/en haut (ex: sommet du crâne)
                if c_max >= max_limit:
                    excess = c_max - max_limit + 1
                    c_min -= excess
                    c_max = max_limit - 1
                    
                # Sécurité ultime si l'image entière est plus petite que target_size
                c_min = max(0, c_min)
                c_max = min(max_limit - 1, c_max)
                
            return c_min, c_max

        # 🎯 Élargissement dynamique pour atteindre la taille minimum
        min_w, max_w = expand_dim(min_w, max_w, w, target_w)
        min_h, max_h = expand_dim(min_h, max_h, h, target_h)
        min_d, max_d = expand_dim(min_d, max_d, d, target_d)
        
        # Calcul du nombre de voxels à supprimer sur chaque face (6-tuple requis par TorchIO)
        crop_left = min_w
        crop_right = w - (max_w + 1)
        crop_top = min_h
        crop_bottom = h - (max_h + 1)
        crop_front = min_d
        crop_back = d - (max_d + 1)
        
        # Application du recadrage physique (met à jour la matrice affine !)
        cropper = tio.Crop((crop_left, crop_right, crop_top, crop_bottom, crop_front, crop_back))
        cropped_subject = cropper(subject)
        
        return cropped_subject


class MultiDomainUnlearningDataModule(LightningDataModule):
    def __init__(
        self, 
        root_dir: str, 
        split_config: SplitConfigType = 0.8, 
        batch_size: int = 4, 
        patch_size: tuple = (64, 64, 64),
        num_workers: int = 8,
        queue_max_length: int = 600,      
        samples_per_volume: int = 4,
        voi_filename: Optional[str] = None, # pour le recadrage à la VOI si besoin en inférence
        seed: int = 42, # Ajout d'une seed pour garantir la reproductibilité du split
        manifest_csv: Optional[str] = None,
        active_domains: Optional[List[str]] = None,
        eval_splits: Union[str, Sequence[str]] = ("test",),
        max_val_per_domain: Optional[int] = None,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split_config = split_config
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.num_workers = num_workers
        self.queue_max_length = queue_max_length
        self.samples_per_volume = samples_per_volume
        self.voi_filename = voi_filename
        self.seed = seed
        self.manifest_csv = manifest_csv
        self.active_domains = list(active_domains) if active_domains is not None else None
        self.eval_splits = [eval_splits] if isinstance(eval_splits, str) else list(eval_splits)
        self.max_val_per_domain = max_val_per_domain
        
        self.domain_to_id = {}
        self.train_subjects = []
        self.val_subjects = []
        self.test_subjects = []

    def get_pet_body_files(self, files: List[str]):
        """Filtre les fichiers PET et body mask selon la nomenclature os."""
        pet_files = [f for f in files if f.lower().startswith('pet') and (f.endswith('.nii') or f.endswith('.nii.gz'))]
        body_files = [f for f in files if f.lower().startswith('body') and (f.endswith('.nii') or f.endswith('.nii.gz'))]
        
        pet_file = pet_files[0] if len(pet_files) > 0 else None
        body_file = body_files[0] if len(body_files) > 0 else None
        
        return pet_file, body_file

    def _create_tio_subjects(self, subj_names: List[str], domain_path: str, domain_name: str, domain_id: int) -> List[tio.Subject]:
        """Fonction utilitaire pour charger une liste de sujets en objets TorchIO."""
        tio_subjects = []
        for subj_name in subj_names:
            subj_path = os.path.join(domain_path, subj_name)
            files = os.listdir(subj_path)
            
            pet_file, body_file = self.get_pet_body_files(files)
            if pet_file and body_file:
                # Configuration de base du sujet
                subject_kwargs = {
                    "source": tio.Image(os.path.join(subj_path, pet_file), type=tio.INTENSITY),
                    "sampling_map": tio.Image(os.path.join(subj_path, body_file), type=tio.LABEL),
                    "domain_id": torch.tensor(domain_id).long(),
                    "subject_name": subj_name,
                    "domain_name": domain_name,
                    "subject_path": subj_path
                }
                
                if self.voi_filename:
                    # Recherche exacte ou partielle du fichier spécifié
                    matched_voi = next(f for f in files if f == self.voi_filename or f == f"{self.voi_filename}.nii.gz")
                    if matched_voi:
                        subject_kwargs["voi"] = tio.Image(os.path.join(subj_path, matched_voi), type=tio.LABEL)
                    else:
                        print(f"[{subj_name}] Masque VOI '{self.voi_filename}' introuvable.")
                
                subject = tio.Subject(**subject_kwargs)
                tio_subjects.append(subject)
        return tio_subjects

    def _setup_from_manifest(self):
        """Charge train_subjects et val_subjects (test) depuis un fichier CSV fige."""
        if not os.path.exists(self.manifest_csv):
            raise FileNotFoundError(f"Manifeste CSV introuvable : {self.manifest_csv}")

        df = pd.read_csv(self.manifest_csv, dtype={"domain": str, "subject_id": str, "split": str})
        required_cols = {"domain", "subject_id", "split"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"Colonnes manquantes dans {self.manifest_csv} : {missing_cols}")

        if self.active_domains is not None:
            domain_names = sorted(self.active_domains)
        else:
            domain_names = sorted(df["domain"].unique().tolist())

        for d in domain_names:
            d_path = os.path.join(self.root_dir, d)
            if not os.path.isdir(d_path):
                raise FileNotFoundError(f"Domaine actif '{d}' introuvable dans {self.root_dir}")

        self.domain_to_id = {name: i for i, name in enumerate(domain_names)}
        print(f"Mapping Domaines Actifs (Manifest) : {self.domain_to_id} | eval_splits={self.eval_splits}")

        self.train_subjects = []
        self.val_subjects = []
        self.test_subjects = []
        val_by_domain = []
        rng = np.random.RandomState(self.seed)

        for domain_name in domain_names:
            domain_id = self.domain_to_id[domain_name]
            domain_path = os.path.join(self.root_dir, domain_name)
            sub_df = df[df["domain"] == domain_name]

            train_names = sub_df[sub_df["split"] == "train"]["subject_id"].tolist()
            eval_names = sub_df[sub_df["split"].isin(self.eval_splits)]["subject_id"].tolist()

            train_subjs = self._create_tio_subjects(train_names, domain_path, domain_name, domain_id)
            eval_subjs = self._create_tio_subjects(eval_names, domain_path, domain_name, domain_id)

            self.train_subjects.extend(train_subjs)
            self.test_subjects.extend(eval_subjs)

            # Équilibrage optionnel de la validation (évite la domination d'un centre comme chb sur val/domain_acc)
            val_subjs = list(eval_subjs)
            rng.shuffle(val_subjs)
            if self.max_val_per_domain is not None:
                val_subjs = val_subjs[: self.max_val_per_domain]
            val_by_domain.append(val_subjs)

            print(
                f"Domaine {domain_name:12} -> ID: {domain_id}, "
                f"Train: {len(train_subjs):3d}, Val: {len(val_subjs):3d}, Eval({','.join(self.eval_splits)}): {len(eval_subjs):3d}"
            )

        # Entrelacement round-robin par domaine pour garantir une balance exacte même avec limit_val_batches
        max_len = max((len(v) for v in val_by_domain), default=0)
        for k in range(max_len):
            for dom_list in val_by_domain:
                if k < len(dom_list):
                    self.val_subjects.append(dom_list[k])

        rng.shuffle(self.train_subjects)

    def setup(self, stage=None):
        if not os.path.exists(self.root_dir):
            raise FileNotFoundError(f"Le dossier racine {self.root_dir} n'existe pas.")

        if self.manifest_csv is not None:
            self._setup_from_manifest()
            print(f"\n[TorchIO] Total Global (Manifest) : {len(self.train_subjects)} Train, {len(self.val_subjects)} Val/Test.")
            self.train_transform = tio.Compose([
                Float32Lambda(),
                tio.RandomFlip(axes=(0, 1, 2), p=0.5),
            ])
            self.val_transform = tio.Compose([Float32Lambda()])
            self.transform = self.train_transform
            return

        all_domain_names = sorted([d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))])
        
        domain_names = []
        active_split_configs = []
        
        for i, domain_name in enumerate(all_domain_names):
            if isinstance(self.split_config, list):
                if len(self.split_config) != len(all_domain_names):
                    raise ValueError(f"La liste split_config ({len(self.split_config)}) doit correspondre au nombre de domaines trouvés ({len(all_domain_names)}).")
                
                current_config = self.split_config[i]
                
                # Si le domaine a [0, 0], on l'ignore (il n'aura pas d'ID et ne sera pas chargé)
                if isinstance(current_config, (tuple, list)) and len(current_config) == 2 and current_config[0] == 0 and current_config[1] == 0:
                    print(f"⚠️ Domaine '{domain_name}' ignoré (configuré avec [0, 0]).")
                    continue
                
                active_split_configs.append(current_config)
            domain_names.append(domain_name)
            
        if not isinstance(self.split_config, list):
            active_split_configs = self.split_config

        self.domain_to_id = {name: i for i, name in enumerate(domain_names)}
        print(f"Mapping Domaines Actifs: {self.domain_to_id}")

        self.train_subjects = []
        self.val_subjects = []
        
        rng = np.random.RandomState(self.seed) # Générateur aléatoire isolé

        for i, domain_name in enumerate(domain_names):
            domain_id = self.domain_to_id[domain_name]
            domain_path = os.path.join(self.root_dir, domain_name)
            
            # Lister et mélanger les sujets du domaine
            subjects_in_domain = sorted([s for s in os.listdir(domain_path) if os.path.isdir(os.path.join(domain_path, s))])
            rng.shuffle(subjects_in_domain)
            total_subj = len(subjects_in_domain)

            # 3. Déterminer la configuration de split pour CE domaine actif (utilise la nouvelle liste filtrée)
            if isinstance(active_split_configs, list):
                current_config = active_split_configs[i]
            else:
                current_config = active_split_configs

            # 4. Calculer les index de coupure (train_count et test_count)
            if isinstance(current_config, float):
                # Cas 1 : Pourcentage
                train_count = int(total_subj * current_config)
                test_count = total_subj - train_count
            elif isinstance(current_config, (tuple, list)) and len(current_config) == 2:
                # Cas 2 : Nombre exact (train, test)
                train_count = current_config[0]
                test_count = current_config[1]
                
                # Sécurité si on demande plus de données qu'il n'y en a
                if train_count + test_count > total_subj:
                    print(f"⚠️ Avertissement : Le domaine {domain_name} n'a que {total_subj} patients. " 
                          f"Impossible d'extraire {train_count} train et {test_count} test. Plafonnement appliqué.")
                    train_count = min(train_count, total_subj)
                    test_count = min(test_count, total_subj - train_count)
            else:
                raise TypeError(f"Format de split_config invalide pour le domaine {domain_name}: {current_config}")

            # 5. Découpage
            train_names = subjects_in_domain[:train_count]
            val_names = subjects_in_domain[train_count:train_count + test_count]

            print(f"Domaine {domain_name:12} -> ID: {domain_id}, Train: {len(train_names):3d}, Test: {len(val_names):3d} (Total dispo: {total_subj})")

            # 6. Création des objets TorchIO
            self.train_subjects.extend(self._create_tio_subjects(train_names, domain_path, domain_name, domain_id))
            self.val_subjects.extend(self._create_tio_subjects(val_names, domain_path, domain_name, domain_id))

        # Mélange global final des listes de sujets
        rng.shuffle(self.train_subjects)
        rng.shuffle(self.val_subjects)
        self.test_subjects = list(self.val_subjects)
            
        print(f"\n[TorchIO] Total Global : {len(self.train_subjects)} Train, {len(self.val_subjects)} Val (Test set).")
        
        self.train_transform = tio.Compose([
            Float32Lambda(),
            # tio.ToCanonical(),  # Déjà en RAS sur les centres d'entraînement
            tio.RandomFlip(axes=(0, 1, 2), p=0.5),
        ])
        self.val_transform = tio.Compose([Float32Lambda()])
        self.transform = self.train_transform

    def _create_dataloader(self, subjects: List[tio.Subject], shuffle_subjects: bool, shuffle_patches: bool, is_validation: bool = False):
        if not subjects:
            return None
        
        active_transform = self.val_transform if is_validation else self.train_transform
        dataset = tio.SubjectsDataset(subjects, transform=active_transform)
        
        sampler = tio.LabelSampler(
            patch_size=self.patch_size,
            label_name='sampling_map',
            label_probabilities={
                0: 0.05, 
                1: 0.95
            }
        )
        
        max_length = 1000 if is_validation else self.queue_max_length
        samples_per_volume = 32 if is_validation else self.samples_per_volume
        num_workers = 4 if is_validation else self.num_workers
        
        patches_queue = tio.Queue(
            subjects_dataset=dataset,
            max_length=max_length,
            samples_per_volume=samples_per_volume,
            sampler=sampler,
            num_workers=num_workers,
            shuffle_subjects=shuffle_subjects,
            shuffle_patches=shuffle_patches
        )

        return tio.SubjectsLoader(
            patches_queue, 
            batch_size=self.batch_size, 
            num_workers=0, 
            pin_memory=True
        )

    def train_dataloader(self):
        return self._create_dataloader(self.train_subjects, shuffle_subjects=True, shuffle_patches=True, is_validation=False)

    def val_dataloader(self):
        return self._create_dataloader(self.val_subjects, shuffle_subjects=False, shuffle_patches=True, is_validation=True)
    
    def test_dataloader(self):
        subjects = self.test_subjects if self.test_subjects else self.val_subjects
        if subjects:
            test_dataset = tio.SubjectsDataset(subjects, transform=tio.Compose([Float32Lambda(), tio.ToCanonical()]))
            return tio.SubjectsLoader(
                test_dataset, 
                batch_size=1, 
                num_workers=multiprocessing.cpu_count() // 2, 
                pin_memory=True, 
                shuffle=False
            )
        return None 
    
    def voi_dataloader(self):
        if not self.voi_filename:
            raise ValueError("Impossible d'appeler voi_dataloader sans avoir défini 'voi_filename' à l'initialisation.")
            
        subjects = self.test_subjects if self.test_subjects else self.val_subjects
        if subjects:
            # Construction de la pipeline de transformation dédiée à la VOI (Pas de data augmentation !)
            voi_transform = tio.Compose([
                Float32Lambda(), 
                tio.ToCanonical(),
                CropToVOI(min_shape=self.patch_size) # Application de notre cropper intelligent
            ])
            
            voi_dataset = tio.SubjectsDataset(subjects, transform=voi_transform)
            
            return tio.SubjectsLoader(
                voi_dataset, 
                batch_size=1, 
                num_workers=multiprocessing.cpu_count() // 2, 
                pin_memory=True, 
                shuffle=False
            )
        return None     
    

class CachedPatchDataset(torch.utils.data.Dataset):
    """
    Dataset rapide sur cache .npy (float16) en RAM ou mmap.
    - Tire les patchs par domaine en round-robin (equilibre exact par centre dans chaque mini-lot).
    - Calcule les coordonnees corps (pet > body_threshold) une seule fois a l'initialisation (0 fichier extra).
    - Garde une part (1 - p_body) de tirages libres dans la boite avec marge d'air (fond noir + bruit machine).
    - Flip 3D natif PyTorch en train uniquement ; validation 100% deterministe.
    """

    def __init__(
        self,
        entries_by_domain: List[List[dict]],
        patch_size: Tuple[int, int, int],
        num_samples: int,
        augment: bool = False,
        p_body: float = 0.90,
        coord_stride: int = 4,
        seed: int = 42,
    ):
        self.entries_by_domain = entries_by_domain
        self.num_domains = len(entries_by_domain)
        self.patch_size = tuple(int(p) for p in patch_size)
        self.num_samples = int(num_samples)
        self.augment = augment
        self.p_body = float(p_body)
        self.jitter = max(1, coord_stride // 2)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def _extract_patch(self, entry: dict, rng: Optional[np.random.RandomState]) -> torch.Tensor:
        vol = entry["volume"]  # np.ndarray (X, Y, Z), float16
        sx, sy, sz = vol.shape
        px, py, pz = self.patch_size

        # Securite si le volume recadre est plus petit que patch_size sur un axe
        pad_x = max(0, px - sx)
        pad_y = max(0, py - sy)
        pad_z = max(0, pz - sz)
        if pad_x > 0 or pad_y > 0 or pad_z > 0:
            vol = np.pad(vol, ((0, pad_x), (0, pad_y), (0, pad_z)), mode="constant", constant_values=0.0)
            sx, sy, sz = vol.shape

        mx, my, mz = sx - px, sy - py, sz - pz
        coords = entry["coords"]

        u = float(rng.rand()) if rng is not None else float(torch.rand(1).item())
        if u < self.p_body and len(coords) > 0:
            if rng is not None:
                c_idx = int(rng.randint(0, len(coords)))
                jx = int(rng.randint(-self.jitter, self.jitter + 1))
                jy = int(rng.randint(-self.jitter, self.jitter + 1))
                jz = int(rng.randint(-self.jitter, self.jitter + 1))
            else:
                c_idx = int(torch.randint(0, len(coords), (1,)).item())
                j = torch.randint(-self.jitter, self.jitter + 1, (3,)).tolist()
                jx, jy, jz = j[0], j[1], j[2]
            cx, cy, cz = int(coords[c_idx, 0]) + jx, int(coords[c_idx, 1]) + jy, int(coords[c_idx, 2]) + jz
            x0 = min(max(cx - px // 2, 0), mx)
            y0 = min(max(cy - py // 2, 0), my)
            z0 = min(max(cz - pz // 2, 0), mz)
        else:
            if rng is not None:
                x0 = int(rng.randint(0, mx + 1)) if mx > 0 else 0
                y0 = int(rng.randint(0, my + 1)) if my > 0 else 0
                z0 = int(rng.randint(0, mz + 1)) if mz > 0 else 0
            else:
                x0 = int(torch.randint(0, mx + 1, (1,)).item()) if mx > 0 else 0
                y0 = int(torch.randint(0, my + 1, (1,)).item()) if my > 0 else 0
                z0 = int(torch.randint(0, mz + 1, (1,)).item()) if mz > 0 else 0

        patch_np = np.array(vol[x0 : x0 + px, y0 : y0 + py, z0 : z0 + pz], dtype=np.float32, copy=True)
        patch = torch.from_numpy(patch_np).unsqueeze(0)  # (1, px, py, pz)

        if self.augment:
            flip_dims = [dim for dim in (1, 2, 3) if torch.rand(1).item() < 0.5]
            if flip_dims:
                patch = torch.flip(patch, dims=flip_dims)

        return patch

    def __getitem__(self, idx: int) -> dict:
        dom_idx = idx % self.num_domains
        dom_entries = self.entries_by_domain[dom_idx]

        if self.augment:
            s_idx = int(torch.randint(0, len(dom_entries), (1,)).item())
            rng = None
        else:
            rng = np.random.RandomState(self.seed + idx)
            s_idx = (idx // self.num_domains) % len(dom_entries)

        entry = dom_entries[s_idx]
        patch = self._extract_patch(entry, rng)

        return {
            "source": {tio.DATA: patch},
            "domain_id": entry["domain_id"],
            "subject_name": entry["subject_name"],
            "domain_name": entry["domain_name"],
        }


class CachedUnlearningDataModule(LightningDataModule):
    """
    DataModule rapide sur cache .npy (1 fichier float16 par patient, indexe par manifest.csv).
    - Train / Val : lecture RAM (ou mmap) + coordonnees corps calculees a la volee (<1s) + lots equilibres par centre.
    - Test (inference) : repart toujours des fichiers NIfTI complets d'origine (matrice & affine intactes).
    """

    def __init__(
        self,
        root_dir: str = "./data/PET-EARL/",
        manifest_csv: str = "./data/manifest.csv",
        active_domains: Optional[List[str]] = None,
        eval_splits: Union[str, Sequence[str]] = ("test",),
        batch_size: int = 20,
        patch_size: Tuple[int, int, int] = (16, 64, 64),
        num_workers: int = 8,
        patches_per_epoch: int = 5000,
        val_patches_per_epoch: int = 1000,
        p_body: float = 0.90,
        body_threshold: float = 0.2,
        coord_stride: int = 4,
        in_memory: bool = True,
        seed: int = 42,
        **ignored_kwargs,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.manifest_csv = manifest_csv
        self.active_domains = list(active_domains) if active_domains is not None else None
        self.eval_splits = [eval_splits] if isinstance(eval_splits, str) else list(eval_splits)
        self.batch_size = int(batch_size)
        self.patch_size = tuple(int(p) for p in patch_size)
        self.num_workers = int(num_workers)
        self.patches_per_epoch = int(patches_per_epoch)
        self.val_patches_per_epoch = int(val_patches_per_epoch)
        self.p_body = float(p_body)
        self.body_threshold = float(body_threshold)
        self.coord_stride = int(coord_stride)
        self.in_memory = bool(in_memory)
        self.seed = int(seed)

        self.domain_to_id: Dict[str, int] = {}
        self.train_by_domain: List[List[dict]] = []
        self.val_by_domain: List[List[dict]] = []
        self.test_subjects: List[tio.Subject] = []
        self._cache_loaded = False

    def _load_one_cached(self, row_info: Tuple[str, str, int, str]) -> dict:
        domain, subject_id, domain_id, cache_path = row_info
        if not cache_path or not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Fichier cache .npy introuvable pour {domain}/{subject_id} : '{cache_path}'. "
                f"Generez-le avec generate_dataset_manifest.py --create-cache."
            )
        vol = np.load(cache_path, mmap_mode=None if self.in_memory else "r")
        s = self.coord_stride
        sub = vol[::s, ::s, ::s] > self.body_threshold
        coords = (np.argwhere(sub) * s).astype(np.int16)
        return {
            "volume": vol,
            "coords": coords,
            "domain_id": torch.tensor(domain_id, dtype=torch.long),
            "subject_name": subject_id,
            "domain_name": domain,
        }

    def _build_nifti_test_subjects(self, df: pd.DataFrame, domain_names: List[str]) -> List[tio.Subject]:
        subjects: List[tio.Subject] = []
        for domain in domain_names:
            dom_id = self.domain_to_id[domain]
            sub_df = df[(df["domain"] == domain) & (df["split"].isin(self.eval_splits))]
            for row in sub_df.itertuples(index=False):
                sid = str(row.subject_id)
                subj_path = os.path.join(self.root_dir, domain, sid)
                pet_file = str(getattr(row, "pet_file", "") or "")
                if not pet_file:
                    files = os.listdir(subj_path)
                    pet_files = [f for f in files if f.lower().startswith("pet") and f.endswith((".nii", ".nii.gz"))]
                    pet_file = pet_files[0] if pet_files else ""
                if not pet_file:
                    continue
                subjects.append(
                    tio.Subject(
                        source=tio.Image(os.path.join(subj_path, pet_file), type=tio.INTENSITY),
                        domain_id=torch.tensor(dom_id, dtype=torch.long),
                        subject_name=sid,
                        domain_name=domain,
                        subject_path=subj_path,
                    )
                )
        return subjects

    def setup(self, stage: Optional[str] = None):
        if not os.path.exists(self.manifest_csv):
            raise FileNotFoundError(f"Manifeste CSV introuvable : {self.manifest_csv}")

        df = pd.read_csv(self.manifest_csv, dtype={"domain": str, "subject_id": str, "split": str}, keep_default_na=False)
        if self.active_domains is not None:
            domain_names = sorted(self.active_domains)
        else:
            domain_names = sorted(df[df["split"] == "train"]["domain"].unique().tolist())

        self.domain_to_id = {d: i for i, d in enumerate(domain_names)}
        self.test_subjects = self._build_nifti_test_subjects(df, domain_names)

        # En inference pure (stage == "test"), inutile de charger les .npy en RAM
        if stage == "test" or self._cache_loaded:
            print(f"[CacheData] Stage={stage} | Domaines={self.domain_to_id} | NIfTI inference={len(self.test_subjects)}")
            return

        from concurrent.futures import ThreadPoolExecutor
        import time

        t0 = time.time()
        train_tasks: List[Tuple[str, str, int, str]] = []
        val_tasks: List[Tuple[str, str, int, str]] = []

        for d in domain_names:
            dom_id = self.domain_to_id[d]
            sub_df = df[df["domain"] == d]
            for r in sub_df[sub_df["split"] == "train"].itertuples(index=False):
                train_tasks.append((d, str(r.subject_id), dom_id, str(r.cache_file)))
            for r in sub_df[sub_df["split"].isin(self.eval_splits)].itertuples(index=False):
                val_tasks.append((d, str(r.subject_id), dom_id, str(r.cache_file)))

        n_threads = min(16, max(1, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            train_entries = list(ex.map(self._load_one_cached, train_tasks))
            val_entries = list(ex.map(self._load_one_cached, val_tasks))

        self.train_by_domain = [[] for _ in domain_names]
        self.val_by_domain = [[] for _ in domain_names]
        for e in train_entries:
            self.train_by_domain[int(e["domain_id"].item())].append(e)
        for e in val_entries:
            self.val_by_domain[int(e["domain_id"].item())].append(e)

        self._cache_loaded = True
        dt = time.time() - t0
        ram_gb = sum(e["volume"].nbytes + e["coords"].nbytes for e in train_entries + val_entries) / (1024 ** 3)
        mode_str = "RAM" if self.in_memory else "mmap"
        print(
            f"[CacheData:{mode_str}] Charge en {dt:.2f}s ({ram_gb:.2f} Go) | Domaines={self.domain_to_id} | "
            f"Train={[len(x) for x in self.train_by_domain]} | Val/Test={[len(x) for x in self.val_by_domain]}"
        )

    def train_dataloader(self):
        if not self.train_by_domain or any(len(x) == 0 for x in self.train_by_domain):
            return None
        ds = CachedPatchDataset(
            entries_by_domain=self.train_by_domain,
            patch_size=self.patch_size,
            num_samples=self.patches_per_epoch,
            augment=True,
            p_body=self.p_body,
            coord_stride=self.coord_stride,
            seed=self.seed,
        )
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,  # Equilibre strict round-robin entre domaines ; randomisation dans __getitem__
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        if not self.val_by_domain or any(len(x) == 0 for x in self.val_by_domain):
            return None
        ds = CachedPatchDataset(
            entries_by_domain=self.val_by_domain,
            patch_size=self.patch_size,
            num_samples=self.val_patches_per_epoch,
            augment=False,
            p_body=self.p_body,
            coord_stride=self.coord_stride,
            seed=self.seed + 100000,
        )
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=min(4, self.num_workers),
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self):
        """Volumes NIfTI complets d'origine (matrice & affine intactes) pour l'inference."""
        if not self.test_subjects:
            return None
        test_dataset = tio.SubjectsDataset(self.test_subjects, transform=tio.Compose([Float32Lambda(), tio.ToCanonical()]))
        return tio.SubjectsLoader(
            test_dataset,
            batch_size=1,
            num_workers=min(8, max(1, multiprocessing.cpu_count() // 4)),
            pin_memory=True,
            shuffle=False,
        )
