# Journal de Développement — Harmonisation TEP par Unlearning VAE
**Dernière mise à jour** : 28 Novembre 2026

Ce fichier sert de **mémoire persistante** entre les sessions de travail (changements de poste, changements de modèle IA). Toute nouvelle observation, tentative ou conclusion doit être **ajoutée à la fin** sans supprimer les sections récentes ni les acquis architecturaux.

---

## 0. Contexte & Architecture Active

### A. Objectif
Harmoniser des images TEP (PET) issues de plusieurs centres hospitaliers afin de supprimer la signature propre aux scanners (bruit, reconstruction, textures haute fréquence) tout en préservant l'anatomie et les biomarqueurs quantitatifs (SUV, textures tumorales).
- **Centres d'entraînement (5)** : `a100`, `chb`, `lacassagne`, `nantes`, `rennes`.
- **Cohorte externe exclue de l'entraînement** : `curie` (regroupe des patients multi-centres, utilisée pour la validation externe *zero-shot*).
- **Pistes abandonnées / en pause** : `unet_iffn`, `starganv2`, `pet_earl_translation` (abandonnés) ; `unet_skip` (en pause).

### B. Architecture du Modèle Actif (`UnlearningVAE` — `pet_harmonization/models/unlearning_vae.py`)
- **Encodeur bifurqué (`ContentStyleEncoder`)** : deux branches convolutives **indépendantes dès l'entrée** (`content_*` et `style_*`), `BatchNorm3d`, sans FFT (`use_fft=False`), `latent_channels=64` (`mu_c, logvar_c` spatiaux), `style_channels=256` (`mu_s, logvar_s` 1D après `AdaptiveAvgPool3d(1)`).
- **Goulot & Normalisation** : `content_norm = InstanceNorm3d(64, affine=False)` appliqué avant le décodeur (bloque la triche par *mean-shift* qui faisait exploser la KLD).
- **Décodeur (`StyleConditionedDecoder`)** : blocs résiduels conditionnés par `z_style` via **AdaIN** (`StyleEmbedder`).
- **Pipeline de Dinsdale en 2 phases** :
  - **Stage 1 (Warmup, 40 époques)** : reconstruction (`L1 + 0.1 * SSIM`, poids chauffé linéairement de `0.1` à `1.0`) + KLD (`1e-6`) + entraînement des deux classifieurs de domaine (`content_classifier`, `style_classifier`).
  - **Stage 2 (Unlearning adversarial)** : alternance par batch entre reconstruction + `style_classifier` (Étape A), entraînement des classifieurs sur tenseurs détachés (`k_style_steps=2`, Étape B), et confusion loss sur `z_content` *avant* `content_norm` pour rendre le contenu invariant au centre (Étape C).
  - **Dropout de style (CFG)** en Stage 2 : `cfg_drop_prob=0.10` en mode `"gaussian"` (`z_s = torch.randn_like(z_s)` avec `z_c.detach()`).

---

## 1. Acquis Clés de l'Ablation de Septembre 2026 (Rappel)
- **Détectabilité prouvée** : un `PatchResNet3D` isolé (`scripts/train/train_center_classifier.py`) sépare les centres sans FFT dès les premières itérations (~70–80%+), prouvant que le signal scanner est directement accessible.
- **Causes des échecs initiaux sur le VAE** :
  1. Appliquer `InstanceNorm` puis `AdaptiveAvgPool` produisait un vecteur nul pour le classifieur content → confusion loss résolue en classifiant *avant* `content_norm`.
  2. Un goulot trop étroit (`8–32` canaux) provoquait une compétition destructrice (*gradient starvation*) avec la reconstruction et une instabilité en validation → résolu en élargissant à **`latent_channels=64`**, en séparant les deux branches encodeur et en utilisant `BatchNorm3d`.

---

## 2. Modèle Sandbox du 23 Octobre & Évaluation des Stratégies de Style (Oct. – Nov. 2026)

### A. Checkpoint de Référence & Scripts Actifs
- **Entraînement** : `pet_harmonization/models/unlearning_vae.py` (commit `a53610b`, 23 oct. 2026, dropout Gaussien 10%).
  - Fin Stage 1 : `runs/vae-unlearning/2026_10_23_162550_gaussian/checkpoints/stage1_final_epoch=039-rec=0.1122-style=0.365-content=0.901.ckpt`
  - Fin Stage 2 : `runs/vae-unlearning/2026_10_23_162550_gaussian/checkpoints/2-epoch=127-rec=0.0201-style=0.960-content=0.172.ckpt`
- **Inférence & Extraction de styles** : `scripts/inference/inference_patch_harmonization_sandbox.py` et `scripts/inference/extract_center_styles.py`.
- **Évaluation radiomique** : `notebooks/evaluate_harmonization_radiomics.ipynb` et `notebooks/master_radiomics.csv`.

### B. Comparaison des Modes d'Inférence sur le Foie (`VOI == 'liver'`)
Plusieurs injections de `z_style` ont été testées à l'inférence (50 patients/centre sur les 5 centres vus + `curie` *unseen* = 300 patients) :

1. **Mode `gaussian` (vecteur $\mathcal{N}(0, 1)$ fixe partagé — Meilleur compromis actuel)** :
   - Réduit nettement le biais inter-centres : médiane du $H$ de Kruskal-Wallis sur 208 patients appariés (5 centres) : **`84.6 → 41.2`** (et sur 300 patients / 6 centres : `102.9 → 57.7` ; sur `top20_pet` : `139.2 → 57.6`).
   - Préserve très bien le niveau moyen de SUV du foie (`ratio = 0.998`, corrélation `r_mean = 0.947`).
   - Généralise correctement en *zero-shot* sur `curie` (les points de `curie` se mélangent aux autres centres).
   - Surpasse `EARL1/2` et `ComBat` sur la majorité des features radiomiques dans les comparaisons strictes du notebook.

2. **Styles médians extraits (`style-global-median` et `style-nantes`)** :
   - Mélangent bien les centres entre eux dans l'espace VAE (`H_med ≈ 59` sur 300 patients), mais **décalent fortement les intensités vers le bas** (`firstorder_Mean` sur le foie à `-19.4%` pour `style-nantes` et `-28.2%` pour `style-global-median`).
   - Explication mécanique identifiée : `InstanceNorm3d` sur `z_content` délègue une part de la calibration d'intensité globale à AdaIN (`z_style`), et la médiane coordonnée par coordonnée de `mu_s` sur des milliers de patchs (au lieu d'un échantillon `reparameterize(mu_s, logvar_s)` vu au train) réduit la norme du vecteur de style.
   - Le décalage apparent de `nantes` observé sur une PCA initiale venait du fait que les images `nantes` affichées à droite étaient restées en `PET` brut (hors VAE), alors que le passage dans le VAE déplace globalement tous les centres sur la PCA.

3. **Contrôle négatif `original` (style natif conservé, `alpha = 1.0`) — Preuve contre l'effet purement dégradatif** :
   - Deux effets ont été isolés en comparant `PET Standard` → `VAE Original` → `VAE Gaussien` (sur 300 patients / 6 centres, et 250 / 5 centres entraînés) :
     - *Effet autoencodeur/lissage* : passer dans le VAE, même en gardant le style d'origine, lisse les textures haute fréquence les plus fines (classification LogReg 5 centres sur 93 features : `78.0% → 54.8%`, hasard = `20%`).
     - *Effet réel de `z_style` / unlearning* : avec exactement le **même VAE**, garder le style d'origine maintient un fort biais inter-centres (`H_med = 116.9` sur 5 centres), alors qu'imposer `gaussian` le divise par deux (`H_med = 57.5`) et réduit encore la séparabilité (`54.8% → 40.4%`). L'harmonisation ne vient donc pas uniquement d'un floutage aveugle.

---

## 3. Refactorisation Pipeline Données & Préparation Évaluation Lésions (18 Nov. 2026)

- **Séparation reproductible par manifestes CSV figés (`train` / `test` uniquement)** :
  - Ajout dans `MultiDomainUnlearningDataModule` (`pet_harmonization/data.py`) des paramètres optionnels `manifest_csv`, `active_domains` et `eval_splits` (`("test",)` par défaut, `["train"]` ou `["train", "test"]` possible à l'inférence). `split_config` reste fonctionnel si `manifest_csv=None`.
  - Nouveau script `scripts/utils/preprocessing/generate_dataset_manifest.py` pour générer un manifeste stratifié (`train` fixe incluant un quota contrôlé de patients avec lésions + tout le reste en `test`, `curie` à `0` en `train`).
  - Clarification importante sur les runs passés : `SEED: 101` ne pilotait que les seeds globales (`set_seed`), tandis que `MultiDomainUnlearningDataModule` utilisait sa seed isolée par défaut (`42`). Un manifeste de sauvegarde (`data/manifest_seed42.csv`) reflète ce split historique pour le modèle d'octobre.
- **Extraction VOIs fiabilisée** : `scripts/utils/eval/extract_vois.py` force désormais l'orientation canonique `RAS` sur les masques et images et vérifie la correspondance des grilles avant découpe (corrige les crashs PyRadiomics sur les petites lésions).
- **Évaluation latente prête (en attente)** : `scripts/utils/eval/evaluate_latent_unlearning.py` préparé pour comparer Stage 1 vs Stage 2 directement dans `z_content` / `z_style` sans biais de reconstruction.

---

## 4. Prochains Objectifs

1. **Validation clinique aval sur `curie` (cohorte externe multi-centres)** :
   - Prédire l'ensemble de `curie` en mode `gaussian` (avec le même vecteur fixe), segmenter les lésions (ex. `autoPET3`), extraire `SUVmax` avant vs après harmonisation sur les mêmes masques lésionnels, couper à la médiane et comparer les **courbes de survie (Kaplan-Meier + log-rank)**.
2. **Audit de préservation lésionnelle sur les 4 autres centres** :
   - Ré-extraire les VOIs et radiomiques sur `lesion` (`extract_vois.py` + `extract_radiomics.py`) pour `harmonized-pet-vae-3d-sandbox-gaussian` face à `pet` et `earl1/2` afin de vérifier la fidélité de `SUVmax` / `SUVmean` dans les tumeurs (et tester `sample_posterior=False` à l'inférence si la variance de reparamétrisation dégrade les pics).
3. **Preuve directe de l'unlearning dans l'espace latent (Stage 1 vs Stage 2)** :
   - Exécuter `scripts/utils/eval/evaluate_latent_unlearning.py` sur les checkpoints `epoch=039` vs `epoch=127` (*probing* groupé par patient + PCA/ARI/Kruskal-Wallis sur `z_content_raw`, `z_content_norm` et `z_style`).
4. **Ré-entraînement propre & calibration d'échelle** :
   - Utiliser `./data/manifest.csv` pour les prochains entraînements, et évaluer comment éviter la dépendance d'échelle SUV liée à `InstanceNorm3d` + AdaIN pour permettre aussi une translation fidèle d'un domaine vers un autre.

---

## 5. Segmentation Lésionnelle sur `curie` via LION (20 Nov. 2026)

- **Inférence `curie` achevée** : `harmonized-pet-gaussian.nii.gz` généré sur les 81 patients de `curie` (`scripts/inference/inference_patch_harmonization_sandbox.py`, `manifest_csv="./data/manifest.csv"`).
- **Passage de `autoPET3` à `LION` (`lionz 1.1.0`)** :
  - `MIC-DKFZ/autopet-3-submission` (`Dataset222_AutoPETIII_2024`) écarté car il impose 2 canaux (`_0000` CT + `_0001` PET), alors que les CT ne sont pas disponibles sur `curie`.
  - Remplacé par **LION** (`ENHANCE-PET/LION`, paquet `lionz`, modèle `'fdg'` **PET-only** sans CT) via `scripts/inference/segment_curie_lion.py` : lit `harmonized-pet-gaussian.nii.gz` en `SimpleITK.Image` et sauvegarde `lesion.nii.gz` dans le même dossier (sans seuillage `< 5 SUV` en entrée pour préserver le contexte et la normalisation nnU-Net ; post-filtre optionnel `min_component_suvmax=None` par défaut).
- **Mise à jour de l'environnement `work_p11` (`QUANTIF64`)** :
  - Désinstallation du `nnunetv2` forké d'`autopet-3-submission` et installation de `lionz 1.1.0`.
  - Le wheel PyPI par défaut (`torch 2.13.0+cu130`) étant incompatible avec le driver CUDA 12.2 (`12020`), réinstallation propre avec dépendances de `torch==2.13.0+cu126` et `torchvision==0.28.0` via `--index-url https://download.pytorch.org/whl/cu126` (`CUDA: True` validé).
  - Notes sur les conflits de métadonnées `pip` restants (non bloquants pour Python) : `torchaudio 2.6.0+cu126` vs `torch 2.13.0+cu126`, et `lightning 2.5.0.post0` (`fsspec<2026.0`) vs `lionz 1.1.0` (`fsspec>=2026.6.0`, actuellement `2026.9.0`).
- **Prochaine étape** : dès réception des masques originaux des spécialistes, vérifier la cohérence des masques `lesion.nii.gz` générés post-harmonisation avant l'extraction `SUVmax` et l'analyse de survie.

---

## 6. Réorientation du Programme d'Évaluation Clinique & Règle `< 4 SUV` (20 Nov. 2026)

### A. Nouvel Ordre de Priorité pour l'Évaluation
Le programme d'évaluation clinique sur la cohorte `curie` et les lésions est réorganisé selon les 3 axes suivants :

1. **Priorité N°1 — Préservation du signal biologique tumoral (`curie`, Colonne R)** :
   - Dissocier la cohorte `curie` selon le sous-type histologique dans `data/FEDERATEDPET_V3.0_CURIE.xlsx` (colonne R / index 17 : `Type histologique du cancer du poumon non à petites cellules`) : **`ADENOCARCINOME` (n=51 sur disque) vs `CARCINOME EPIDERMOIDE` (CE, n=23 sur disque)**, en **excluant les patients `AUTRE` (n=7)** pour cette comparaison.
   - Mesurer `SUVmax`, `SUVpeak` et `SUVmean` et tracer en **boxplot** l'écart entre sous-types sur `PET` standard puis sur `harmonized-pet-gaussian` : l'écart biologique présent sur `PET` doit être conservé après harmonisation.
2. **Priorité N°2 — Distance de déplacement ComBat (avant vs après VAE)** :
   - Appliquer ComBat sur les radiomiques des `PET` standards et mesurer l'amplitude du déplacement avant/après ComBat.
   - Répéter ComBat sur les radiomiques extraites après harmonisation VAE (`harmonized-pet-gaussian`) : la distance induite par ComBat doit être nettement réduite puisque les images sont déjà harmonisées en amont.
3. **Priorité N°3 — Analyse de survie (Kaplan-Meier + log-rank) sur `curie`** :
   - Toujours d'actualité mais après les points 1 et 2. Calcul sur `data/FEDERATEDPET_V3.0_CURIE.xlsx` (`Date du premier cycle de traitement` → `Date du décès` / `Date de dernières nouvelles`, `Statut vital` : 55 `DECES`, 26 `VIVANT`, 0 date manquante) en séparant la cohorte selon la **médiane** de `SUVmax` (avec possibilité de `SUVmean` / `SUVpeak`).

### B. Règle de Clip `< 4.0 SUV` Post-Segmentation (à la volée)
- Clarification validée : le seuillage à **4.0 SUV** proposé par l'encadrante s'applique **post-segmentation** (et non pré-segmentation), selon l'**approche voxel-à-voxel (Approche 1)** : tout voxel du masque `lesion` dont la valeur SUV est `< 4.0` est passé de lésion à non-lésion (`0`), afin d'éliminer les activités non tumorales et se rapprocher des annotations expertes.
- **Aucune modification sur disque des masques `lesion.nii.gz` existants** : le clip `< 4.0 SUV` est appliqué à la volée en mémoire lors de l'analyse.
- **Notebook dédié créé** : `notebooks/evaluate_prognostic_harmonization.ipynb` (calcul direct depuis les NIfTI sans passer par `extract_radiomics.py`, avec Kaplan-Meier sur `SUVmax` après drop `< 4.0 SUV` et support `SUVmean`, prêt pour l'ajout ultérieur de `SUVpeak`).

### C. Audit des Radiomiques Lésion & Dette Script Segmentation
- **Audit `outputs/harmonization/*/lesion/mask_radiomics.csv` & `data/master_radiomics.csv`** : 253 patients ont des radiomiques `lesion` (`a100`: 39, `chb`: 81, `nantes`: 74, `rennes`: 58/59), mais uniquement sur `pet`, `earl1/2`, `gaussian-earl1/2` et d'anciens runs (`harmonized-pet-vae` / `harmonized-pet-standard-vae`) — **0 patient** n'a encore `harmonized-pet-gaussian` ni `curie` dans les CSV (bien que 101 patients aient déjà `harmonized-pet-gaussian.nii.gz` croppé dans `lesion/` depuis le 18 nov.). On conserve cet état tel quel pour le moment.
- **À faire ultérieurement** : supprimer `scripts/inference/segment_curie_lion.py` et le remplacer par un script de segmentation LION générique applicable à n'importe quelle cohorte.

---

## 7. Transition de Poste — Travail en Remote-SSH sur `QUANTIF64` (23 Nov. 2026)

- À partir du 23 nov. 2026, le développement, l'exécution des notebooks (`work_p11`) et les échanges Antigravity sont effectués directement sur **`QUANTIF64`** via **VS Code Remote-SSH (Tailscale)** (`/home/aghiles/deeplearning/federated-pet-harmonization`), en reprenant la session Antigravity existante sur le serveur plutôt qu'un poste Windows local séparé.

---

## 8. Évaluation Clinique & Pronostique Aval sur `curie` (24–28 Nov. 2026)

### A. Nettoyage & Consolidations
- **Abandon de `no-reparametrize` (`sample_posterior=False`)** : provoquait de faux hotspots sévères (foie sain jusqu'à `32,7 SUV`, cerveau `102,5 SUV`) à cause de `InstanceNorm3d` amplifiant la variance résiduelle très faible de `mu_c`. Tous les NIfTI correspondants ont été supprimés et `sample_posterior=True` restauré par défaut.
- **Correction d'orientation `RAS`** : 44/81 examens `curie` avaient un décalage `LPS` vs `RAS` entre `PET.nii.gz` et `brain.nii.gz` ; corrigé via `sitk.DICOMOrient(..., "RAS")`.
- **Régénération de `data/master_radiomics.csv`** (26 nov. 2026, 31 697 lignes) : inclut désormais `VOI = 'lesion'` pour `curie` (81 patients, 735 composantes tumorales), `a100`, `chb`, `nantes` et `rennes`.
- **Confirmation multi-scanners intra-`curie`** : les 81 examens `curie` présentent 35 tailles de matrices/FOV distinctes dans leurs en-têtes NIfTI (malgré le rééchantillonnage isotrope 2 mm), confirmant une forte hétérogénéité scanner interne sans étiquettes de machine.

### B. Résultats Cliniques Validés dans `notebooks/evaluate_prognostic_harmonization.ipynb`
Les tests univariés simples (`SUVmax` seul, *Cold Brain* seul, ratios inter-organes bruts) sont restés neutres, mais l'analyse multivariée sur les radiomiques tumorales (`master_radiomics.csv`, `PET Standard` vs `VAE — Gaussian`) a dégagé **2 critères cliniques reproductibles** (codés en cellules 5 et 6) :

1. **Cellule 5 — Signature radiomique multivariée de survie (`RadScore`, Régression de Cox L2, Validation Croisée Stricte sans fuite, `n = 81`, 10 graines aléatoires)** :
   - Deux modes d'agrégation par patient : *lésion la plus hyperintense* (`SUVmax` max) et *lésion la plus volumineuse* ($N_{\text{voxels}} = \text{Energy}/\text{RMS}^2$ max, 100 % indépendante de l'intensité).
   - **Survie Globale (`OS`, 5 blocs, `TOP_K = 10`, `PENALIZER = 5.0`)** :
     - Mode hyperintense : `C-index` par bloc **`0,602 → 0,650` (`+4,8 pts`)**, concaténé **`0,596 → 0,634` (`10/10` graines)**, `p-value` Log-Rank médiane (seuil appris sur *train*) **`0,271 → 0,031`**, exactitude par rapport à la vraie médiane de survie (`27,1 mois`) **`56,2 % → 61,9 %`** (écart médian entre courbes : `+15,8 → +23,2 mois`).
     - Mode volumineux : `C-index` par bloc **`0,565 → 0,613` (`+4,9 pts`)**, concaténé **`0,552 → 0,602` (`10/10` graines)**, Log-Rank **`0,412 → 0,030`**, exactitude **`55,2 % → 63,2 %`** (`+9,8 → +27,6 mois`).
   - En **10 blocs (`TEST_SIZE = 0.10`)** : `C-index` hyperintense jusqu'à **`0,654`**, et en mode volumineux gain concaténé **`+5,5 pts`** (`0,557 → 0,612`, Log-Rank **`p = 0,649 → 0,005`**).
   - **Temps jusqu'à Échec du Traitement (`TTF`, 5 blocs, `TOP_K = 10`)** : hyperintense **`0,578 → 0,627` (`+4,9 pts`, `p = 0,089 → 0,014`)**, volumineux **`0,577 → 0,617` (`p = 0,298 → 0,006`)**.
   - **Vérification univariée systématique** : en `OS`, le VAE améliore **77/93 (82,8 %)** des radiomiques en mode hyperintense (`Wilcoxon p = 4,4e-11`) et **79/93 (84,9 %)** en mode volumineux (`p = 9,8e-14`), dans les 6 familles.
   - *(Note : ComBat retiré de cette tâche car inapplicable rigoureusement sur `curie` seul faute d'étiquettes de scanners par patient.)*

2. **Cellule 6 — Classification histologique `Adénocarcinome (51) vs Carcinome Épidermoïde (23)` (`Leave-One-Out`, `n = 74`, mode lésion la plus chaude)** :
   - Les modèles non linéaires (`RandomForest`, `MLP` même en `tanh` + forte régularisation L2) se sont révélés instables sur `n = 74` → retirés au profit des modèles linéaires équilibrés (`LogReg L2` et `SVM Linéaire`).
   - **6/6 configurations progressent en `ROC-AUC` et `Balanced Accuracy`** :
     - `All_93` : `LogReg L2` (`AUC 0,620 → 0,671`, `+5,1 pts`), `SVM Linéaire` (`0,633 → 0,677`, `+4,4 pts`).
     - `FirstOrder_18` : `LogReg L2` (`0,664 → 0,698`, `BalAcc 57,2 % → 65,5 %`), **`SVM Linéaire` (`AUC 0,653 → 0,712`, `+5,9 pts` ; `BalAcc 59,4 % → 67,7 %`, `+8,3 pts`)**.
     - `Texture_75` : léger gain (`AUC +0,3` à `+1,0 pt`, `BalAcc +2,4` à `+3,9 pts`).

3. **Autres constats clés (pistes de soutien & limites du VAE actuel)** :
   - **Multi-organes 5 centres (250 patients)** : le VAE harmonise fortement le cerveau (`H_med -50,4 %`), le foie (`-28,1 %`), le bruit haute fréquence sur 5/5 organes (`-43 %` à `-66 %`) et les biais FOV intra-`curie` sur le foie (`90/93` features, `H_med 12,64 → 1,82`). En revanche, il **dégrade la dispersion sur la rate (`+14,9 %`) et la vessie (`+35,0 %`)** et perd sur `OS < 24 mois` (`0,691 → 0,644`).
   - **Benchmark multi-centres sur `VOI = 'lesion'`** : le VAE bat `EARL1` sur `77/93` radiomiques (`H_med : PET=3,38, EARL1=3,25, VAE=1,53`) et égale `EARL2` (`0,54 → 0,49`).

---

## 9. Nouvelle Génération d'Architectures — Audit du Code & 12 Pistes UNet / Unlearning / Contrastive / Radiomiques (28 Nov. 2026)

### A. Audit Technique du Dépôt Existant (4 points bloquants identifiés)
1. **Bug d'incohérence dans `pet_harmonization/models/unet_v2_skip.py`** : la reconstruction (`forward_with_features`, L837) passe `proj_x(x) + proj_fft(fft_x)` dans l'encodeur, alors que les étapes B et C (`_encode_features`, L975) ne passent que `fft_x` seul — et `_encoder_parameters()` (L945) omet `proj_x` et `proj_fft`.
2. **Rupture de gradient dans `pet_harmonization/models/fft.py`** (L371–397) : `LearnableFFTHighPassFilter` utilise `min_max_normalization` + `histogram_equalization` via `torch.histc`. Or `torch.histc` est **non-différentiable** (coupe le gradient de la branche haute fréquence du critique dans `scripts/train/train_residual_unet_unlearning.py` L222) et écrase l'amplitude réelle du bruit scanner.
3. **Conflit fondamental dans un UNet + Unlearning non conditionné** : minimiser en même temps `L1(recon, x)` et la confusion de domaine sur les skip connections crée deux objectifs directement opposés (reconstruire `x` à l'identique oblige à conserver la signature scanner de `x`).
4. **Piège d'`InstanceNorm` en TEP quantitative (`pet_harmonization/models/harmonization_vae.py`)** : normaliser chaque patch indépendamment détruit l'échelle absolue `SUV` entre patchs vides, poumons, foie, rate et vessie.

### B. 12 Pistes Architecturales (compatibles contrainte 2D/2.5D → 3D, *sliding window* + agrégation)

#### Niveau 1 — Implémentables rapidement (1–3 jours, ~85 % du code existant réutilisé)
1. **Skip-UNet + Unlearning de Dinsdale corrigé avec *Skip Gating* multi-échelle** *(Dinsdale et al., NeuroImage 2021 ; Rethinking U-Net Skip Connections)* :
   - Corriger `_encode_features` / `_encoder_parameters` dans `unet_v2_skip.py` et retirer `torch.histc`.
   - Ajouter une **porte d'attention légère (*Skip Gate* canal + spatial)** sur chaque skip connection haute résolution avant la concaténation au décodeur.
   - Remplacer la cascade unique par **un classifieur de domaine par échelle** (poids décroissants des couches superficielles vers le bottleneck) afin d'empêcher la fuite du bruit/`PSF` dans les skips hautes.
   - Utilise `GroupNorm` natif (sûr sur les patchs quasi-vides de la fenêtre glissante).
2. **UNet Résiduel (`x_harm = x + alpha * Delta(x)`) + Critique Spectral différentiable + Conservation basse fréquence** *(ResUNet/ResGAN PET ; Focal Frequency Loss, ICCV 2021 ; Spectral Normalization)* :
   - Corriger `scripts/train/train_residual_unet_unlearning.py` : remplacer `fft_filter` par le **spectre de puissance log 2D/3D différentiable** (`log1p(|rFFTN(x_harm)|)`) qui expose directement la `PSF` et le bruit scanner sans couper le gradient.
   - Ajouter une **contrainte de conservation de masse SUV locale** (`||AvgPool_8x8(Delta_x)||_1 -> 0`) : autorise `Delta_x` à harmoniser textures/bruit/`PSF` tout en bloquant toute dérive de `SUVmean` (foie, rate, vessie).
   - Ajouter une **perte de continuité en Z** (`||grad_z(x_harm) - grad_z(x)||_1`) sur les patchs 2.5D (`5x64x64`) ou 3D (`16x64x64`) pour éviter les coutures inter-coupes.
   - Utiliser `nn.utils.spectral_norm` sur un critique *PatchGAN* multi-échelle.
3. ***Wavelet-Residual UNet* (décomposition en ondelettes de Haar 2D/3D)** *(WaveNet / Wavelet PET Harmonization)* :
   - Transformée en ondelettes discrète de Haar (`DWT`, exacte et inversible, ~15 lignes PyTorch) en entrée/sortie du UNet.
   - Forte préservation sur la sous-bande basse fréquence (`LL`/`LLL` = SUV quantitatifs), et unlearning/critique ciblé sur les sous-bandes haute fréquence (`LH, HL, HH` / 7 bandes 3D = bruit et résolution scanner). Résout structurellement le conflit `L1/SSIM` vs harmonisation.
4. ***Disentangled Skip-UNet* (Skip Connections conditionnées par `FiLM` — pont VAE ↔ UNet)** *(CALAMITI, MedIA 2021 ; HACA3/HACA3+, CMIG 2023/2024)* :
   - Encodeur de **Contenu** (UNet avec `GroupNorm` au lieu d'`InstanceNorm`) dont bottleneck et skips subissent l'unlearning + encodeur de **Style** extrayant `z_style`.
   - Décodeur UNet dont les skips sont modulées par **FiLM** (`gamma(z_style) * h + beta(z_style)`).
   - Zéro conflit au train (reconstruction de `x` avec son propre `z_style`) et décodage en inférence avec un `z_style` canonique fixe.

#### Niveau 2 — Complexité moyenne (3–7 jours, radiomiques différentiables & contrastive learning)
5. **UNet + Perte *Radiomiques Différentiables* (*Soft-GLCM* GPU) + Cohérence de Cycle** *(GLCM-MAE, MICCAI / arXiv:2507.10869, juil. 2025 ; Differentiable GLCM Restoration, SPIE 2024 ; STAN-CT/RadiomicGAN, IEEE BIBM 2021)* :
   - Extracteur PyTorch 100 % différentiable (< 2 ms/batch sur GPU) via quantification douce (*soft-binning* gaussien sur 16 niveaux) → **Soft-GLCM** (Contraste, Homogénéité, Énergie, Entropie) + moments du 1er ordre.
   - Évite le conflit avec `L1` en remplaçant `L1` par `SSIM` multi-échelle + `L1` basse fréquence.
   - **Réponse au piège de la cible en inférence** : ne jamais fournir de radiomiques absolues en entrée à l'inférence ; utiliser un `z_style`/ID de domaine cible + **cohérence de cycle** (`x -> x_harm(B) -> x_rec(A)`) où Soft-GLCM vérifie la fidélité sur le cycle et **MMD** (*Maximum Mean Discrepancy*) aligne les distributions de radiomiques différentiables entre centres au train.
6. ***CUT* (*Contrastive Unpaired Translation*) + *PatchNCE* 2.5D/3D sur UNet** *(Park et al., ECCV 2020 ; adaptations TEP/IRM 3D)* :
   - Un seul UNet générateur (pas de CycleGAN double), 2× moins de VRAM.
   - **PatchNCE** maximise l'information mutuelle entre sous-patchs correspondants $(i,j)$ de `x` et `x_harm` (préserve les lésions sans `L1(x_hat, x)`) tandis qu'un *PatchGAN* spectral aligne le style sur le domaine cible. Natif en *sliding window*.
7. **Apprentissage Contrastif par Simulation Physique TEP (*Pseudo-Traveling Subjects* + `SupCon` / `CORAL`)** :
   - Générer à la volée des paires positives exactes $(x_1, x_2)$ du même patch patient en variant artificiellement la **PSF gaussienne (`FWHM` 3–7 mm)** et un **bruit corrélé de Poisson**.
   - Perte contrastive (`InfoNCE`/cosinus) forçant le contenu/skips de $x_1$ et $x_2$ à être identiques + alignement **CORAL/MMD** entre vrais centres dans chaque mini-batch (100 % stable, sans jeu adversarial min-max).
8. **Harmonisation Semi-Supervisée ancrée sur `EARL`** *(Hosseini, Shiri, Zaidi et al., 2024 ; PMC 2025)* :
   - Exploiter les vraies paires `(PET, EARL2)` (`a100`, `nantes`) et `(PET, EARL1)` (`a100`, `chb`, `rennes`) déjà présentes dans `data/PET-EARL/` (en repartant de `TranslationUNet` dans `unet_v2_skip.py`) pour ancrer physiquement les `SUV` et la `PSF`, couplée à une branche non supervisée (Unlearning ou CUT) sur les centres sans EARL (`curie`, `lacassagne`).

#### Niveau 3 — Architectures avancées & cohérence 2D/2.5D → 3D (1–3 semaines)
9. **UNet Pseudo-3D (`Conv(2+1)D`) + Vecteur de Contexte Global Patient** :
   - Convolutions factorisées `Conv3d(1x3x3) + Conv3d(3x1x1)` permettant de grands patchs (`32x96x96` ou `32x128x128`) à VRAM réduite + injection `FiLM` d'un contexte global (volume basse résolution `64^3` ou quantiles `SUV` du patient entier) pour que chaque patch sache situer son intensité par rapport au corps entier.
10. **Consistance Tri-Planaire 2.5D (Axial + Coronal + Sagittal)** :
    - Entraîner le même réseau 2.5D sur les 3 plans orthogonaux et fusionner à l'inférence pour obtenir des textures 3D isotropes (critiques pour `GLRLM`/`GLSZM`/`GLCM` en 26 directions).
11. **Estimation Physique Aveugle (`FWHM` + Bruit) + UNet Conditionné `FiLM`** :
    - Prédire 2 paramètres physiques interprétables (`PSF` et bruit de fond estimés) puis ramener tout scanner (y compris inconnu comme `curie`) vers une cible physique unique (`FWHM` et bruit standardisés).
12. **Pont de Diffusion Résiduel / *Flow Matching* Conditionné** *(CoLa-Diff, MICCAI ; Brownian Bridge Diffusion Model BBDM, CVPR 2023 ; Cascaded 3D PET Diffusion 2024–2025)* :
    - Transport continu direct de `x_source` vers `x_harmonisé` en 4–8 pas seulement (compatible *sliding window*, pas de bruit pur initial, pas d'instabilité GAN).

### C. Plan d'Action Retenu (démarrage session suivante)
- **Étape 1 (priorité immédiate, 1–2 jours)** : démarrer sur la **première approche (Skip-UNet / UNet Résiduel + Unlearning corrigé)** en intégrant les correctifs d'audit (`unet_v2_skip.py`, suppression de `torch.histc`, spectre différentiable ou ondelettes Haar + conservation de masse basse fréquence + `SpectralNorm` + continuité en Z).
- **Étape 2 (3–5 jours)** : **Disentangled Skip-UNet (`GroupNorm` + `FiLM`)** + paires positives physiques simulées (`PSF` + bruit) + `CORAL`.
- **Étape 3 (extension publication)** : ajout de la perte **Soft-GLCM différentiable GPU** ou ancrage **semi-supervisé `EARL2`**.
- **Banc d'évaluation déjà prêt** : chaque nouveau modèle sera comparé directement au `VAE — Gaussian` sur `evaluate_harmonization_radiomics.ipynb` (foie/lésion, `EARL`, `ComBat`, `PCA`) et sur les cellules 5 (`Survie Cox OOF`) et 6 (`Histologie LOOCV`) de `evaluate_prognostic_harmonization.ipynb`.
