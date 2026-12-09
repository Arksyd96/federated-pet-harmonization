# Journal de Développement — Harmonisation TEP par Unlearning VAE
**Dernière mise à jour** : 9 Décembre 2026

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
0. **[PARADIGME ALTERNATIF — A TESTER EN FIN DE FEUILLE DE ROUTE] `OutputUnlearningUNet` : UNet End-to-End comme extracteur global + Unlearning de Dinsdale sur `x_hat`** *(dissocie des briques de regularisation radiomiques incrementales de la Section 10.B ; voir Section 10.C)* :
   - **Principe** : l'integralite du UNet (`GroupNorm` partout, zero `BatchNorm` interne) sert d'extracteur jusqu'a l'image harmonisee finale `x_hat`, et la confusion de Dinsdale s'opere directement entre le **UNet global** et un `PatchResNet3D` externe sur `x_hat` (enrichi ensuite des regularisations radiomiques/invariants valides sur `SkipUNet`).
   - **Statut** : mis de cote pour apres les ablations incrementales de regularisation radiomique/biologique sur `SkipUNet` ; aura ses propres fichiers dedies (`output_unet_unlearning.py` / `output_unet.yaml`).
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

### C. Plan d'Action Retenu (mis a jour le 30 Nov. 2026 — approche strictement incrementale, 100 % PET standard sans EARL1/2)
- **Etape 0 (en cours)** : terminer / evaluer la baseline `SkipUNetUnlearning` multi-echelles (`runs/skip-unet-unlearning-3d/2026_11_30_115858`) sur le banc `35/35` + `curie`.
- **Axe 1 — Briques de regularisation radiomique & invariants biologiques (agnostiques a l'architecture, ajoutees une par une avec ablation)** :
  1. **Increment 1 (priorite immediate)** : Classifieur de domaine sur **radiomiques differentiables haute frequence** (`Grad/Lap/HF-ratio + FFT 3D + Soft-GLCM`, 24 features, sur `x_hat`) + optionnellement transition Stage 2 plus douce (`lr_conf` progressif).
  2. **Increment 2** : **Conservation locale de masse SUV basse frequence** (`L1` apres filtrage Gaussien + preservation `fo_mean` / `fo_log_energy`, sans figer `fo_std`/`fo_soft_entropy`).
  3. **Increment 3** : **Preservation de rang biologique intra-centre** (*pairwise ranking* / `Spearman` differentiable sur `fo_mean`, `fo_p90`, `fo_p99`, `fo_log_energy`, `fo_iqr`).
  4. **En reserve (a evaluer seulement si besoin)** : ratio de contraste local (`p95 / p25`) et isotropie des gradients 3D (`sp_gz ≈ (sp_gx + sp_gy)/2`).
- **Axe 2 — Nouveau paradigme architectural (apres validation des increments de l'Axe 1)** : **`OutputUnlearningUNet`** (UNet global `GroupNorm` + `PatchResNet3D` sur `x_hat`, fichiers dedies, reutilisant les briques validees de l'Axe 1).
- **Banc d'évaluation déjà prêt** : chaque incrément sera comparé directement au `VAE — Gaussian` et au `SkipUNet` de base sur `evaluate_harmonization_radiomics.ipynb` (foie/lésion, `EARL`, `ComBat`, `PCA`) et sur les cellules 5 (`Survie Cox OOF`) et 6 (`Histologie LOOCV`) de `evaluate_prognostic_harmonization.ipynb`.

---

## 10. Refactorisation `SkipUNetUnlearning`, Audit Dinsdale, Feuille de Route Incrementale & `OutputUnlearningUNet` (29–30 Nov. 2026)

### A. Nettoyage du Depot, Manifeste `35/35` et Correctif `SkipUNetUnlearning`
- **Nettoyage & standardisation** : archivage de la branche pseudo-EARL (`pseudo-earl-branch/`), suppression des scripts/modeles obsoletes, consolidation des primitives critiques dans `pet_harmonization/utils.py`, pipeline en 4 fichiers propres pour `vae_unlearning` et `skip_unet_unlearning`, generation du catalogue (`data/dataset_catalog.csv`), du manifeste equilibre `35/35` (`data/manifest.csv`) et du cache rapide `float16` (`data/cache_npy/`, 350 volumes, `CachedUnlearningDataModule`).
- **Diagnostic et correctif `SkipUNetUnlearning`** (apres echec initial plafonnant a `val/domain_acc = 0.216 -> 0.243`) :
  - Normalisation asymetrique : `BatchNorm3d` dans l'encodeur + bottleneck (indispensable pour preserver la signature scanner, confirme aussi sur le depot officiel de Dinsdale et le checkpoint VAE `2026_10_23_162550_gaussian`), `GroupNorm(8)` dans le decodeur.
  - Initialisation Gaussienne `N(0, 0.02)` (`std = 0.1` sur `in_conv` pour eviter `running_var ~ 1e-6`), tete `ScaleDomainClassifier` alignee sur le VAE (`256 -> LN -> SiLU -> 256 -> LN -> SiLU -> 5`) + mini-extracteur 2x`Conv3d`+`GroupNorm` sur `s0`.
  - Stage 1 conjoint sans `.detach()` + warmup progressif `rec_weight` (`0.1 -> 1.0`, `warmup_epochs: 20`) + recalibration cumulative exacte des stats `BatchNorm3d` sur les 25 derniers lots d'entrainement avant chaque validation (`_refresh_bn_stats`).
  - **Resultat observe sur le run en cours (`2026_11_30_115858`)** : Stage 1 atteint `val/domain_acc = 0.896` (`rec = 0.0088`, sonde lineaire fraiche `0.841`), puis Stage 2 descend proprement (`dm = 0.251` a ep 33, sonde lineaire `0.307` des ep 24, `L1 = 0.0054`). Note : pour un futur run, adoucir la transition Stage 1 -> Stage 2 (`lr_conf` progressif `1e-6 -> 1e-5` ou `beta_confusion: 0.1 -> 2.0`).

### B. [AXE 1 — PRIORITE IMMEDIATE, INCREMENTAL] Regularisations Radiomiques & Invariants Biologiques (100 % PET Standard, Agnostiques a l'Architecture)

*Ces briques sont des modules de guidage/regularisation reutilisables indifferemment sur `SkipUNetUnlearning` ou `OutputUnlearningUNet` (sans aucune reference `EARL1`/`EARL2`). Elles doivent etre ajoutees et validees **une par une** par ablation.*

- **Validation empirique CPU sur `44` radiomiques differentiables (`Train=1000`, `Val=500`, `35/35` patients disjoints, hasard `20 %`)** :
  - `First-Order` seul (20 features dans masque corps `SUV > 0.2`) : `24,4 %` (`AUC = 0.549`) — **0 feature dans le Top-12** (domine par la biologie du patient, pas par le scanner).
  - `Grad/Laplacien/HF-ratio` (10 features, `< 1 ms` GPU) : **`66,4 %` (`AUC = 0.871`)** ; `FFT Radial 3D` (8 features, `< 0,5 ms` GPU) : **`57,8 %` (`AUC = 0.841`)** ; `Soft-GLCM 3D` (6 features) : `31,8 %` ; **Total 44 features : `68,6 %` (`AUC = 0.897`)**.
  - Top marqueurs scanner (Kruskal-Wallis `H`) : `sp_hf_ratio` (`266,1`), `sp_lap_abs` (`196,7`), `sp_lap_std` (`190,0`), `fft_band_7` (`144,0`), `sp_gmag_mean` (`87,1`), `sp_gz` (`82,0`), `sp_gx` (`76,4`), `glcm_homog` (`41,5`).
  - *Avant vs Apres (`Val=200`)* : `PET Brut` = `64,0 %` (`MLP`) / `60,0 %` (`RF`) -> `SkipUNet ep 33` = `32,5 % / 31,0 %` (`Spearman rho First-Order = 0.998 - 0.9998`) vs `VAE-Gaussian ep 127` = `23,0 % / 22,5 %` (`Spearman rho = 0.949 - 0.989`).

- **Ordre d'integration strictement incremental** :
  1. **Increment 1 — Classifieur de domaine radiomique differentiable haute frequence sur `x_hat`** :
     - Brancher un MLP (`LayerNorm + SiLU`) sur les **24 features scanner** (`Grad/Lap/HF-ratio + FFT 3D + Soft-GLCM`, extracteur GPU `< 3 ms`) en Stage 1 (`x_hat.detach()`) puis en confusion de Dinsdale en Stage 2 (`beta_rad * Conf(...)`).
     - Ne PAS inclure les features `First-Order` dans la confusion.
  2. **Increment 2 — Invariant physique : conservation locale de masse SUV basse frequence (`SUVmean` / `Energy`)** :
     - Remplacer/completer la `L1` haute frequence en Stage 2 par `L1(Gauss3D(x_hat), Gauss3D(x)) + w_ssim * (1 - SSIM) + w_fo * L1([fo_mean, fo_log_energy](x_hat), [fo_mean, fo_log_energy](x))`.
     - *Nuance critique* : conserver `fo_mean` (`SUVmean`), `fo_log_energy` (`Energy`) et `fo_p50` (physiquement invariants a une PSF normalisee), mais **ne pas figer en L1** `fo_std`, `fo_var`, `fo_kurt` ni `fo_soft_entropy` (gonfles par le bruit scanner).
  3. **Increment 3 — Invariant biologique : preservation de rang intra-centre (`Pairwise Ranking` / `Spearman` differentiable)** :
     - Sur les `8` patchs de chaque centre $c$ du mini-lot, penaliser toute inversion de rang biologique entre $f(x)$ et $f(\hat{x})$ pour `fo_mean`, `fo_p90`, `fo_p99`, `fo_log_energy`, `fo_iqr` (via marge par paires ou `SoftSort` / Blondel ICML 2020). Protege le `C-index` Cox et Kaplan-Meier sans bloquer le recalage entre centres.
  4. **Pistes en reserve (a evaluer seulement si besoin apres Incr. 1–3)** :
     - Ratio de contraste local sans dimension (`p95 / (p25 + eps)`, proxy patch du `TBR`, priorite faible).
     - Isotropie des gradients 3D (`|sp_gz - 0.5 * (sp_gx + sp_gy)|` sur voxels isotropes 2 mm).

### C. [AXE 2 — PARADIGME ARCHITECTURAL DISTINCT, A TESTER EN FIN DE FEUILLE DE ROUTE] `OutputUnlearningUNet`

*Dissocie des regularisations de l'Axe 1 : il s'agit d'un autre paradigme architectural inspire directement du UNet de Dinsdale (`unet_2d_model.py` / `unet_model_multiple_unlearning.py`), a tester une fois les briques de l'Axe 1 validees sur `SkipUNet`.*

- **Fichiers dedies (schema propre en 4 fichiers, separes de `skip_unet` et `vae`)** :
  - `pet_harmonization/models/output_unet_unlearning.py`
  - `configs/unlearning/output_unet.yaml`
  - `scripts/train/train_output_unet_unlearning.py`
  - `scripts/inference/infer_output_unet_unlearning.py`
- **Principe architectural** :
  - **Generateur** : UNet global 3D/2D en **`GroupNorm` partout** (zero `BatchNorm` interne -> zero derive `eval()`/inference, aucune recalibration BN).
  - **Adversaire image externe** : `PatchResNet3D` (`BatchNorm3d`) directement sur l'image reconstruite `x_hat` (et optionnellement `dec1`), rejete a l'inference.
  - **Stage 1 decouple** (`x_hat ≈ x` + `PatchResNet3D(x_hat.detach())`) -> **Stage 2 Dinsdale** (confusion retropropagee dans **tout le UNet** avec `lr_main` abaisse `1e-4 -> 2e-5` et rampe douce de `lr_conf`), en reintegrant les regularisations gagnantes de l'Axe 1 (classifieur radiomique haute frequence, conservation basse frequence, rang intra-centre).
- **Banc comparatif final sur le manifeste unique `35/35` + `curie` zero-shot** :
  - `PET Standard` vs `ComBat` vs `UnlearningVAE` vs `SkipUNetUnlearning` (+ increments Axe 1) vs `OutputUnlearningUNet` sur `evaluate_harmonization_radiomics.ipynb` et `evaluate_prognostic_harmonization.ipynb`.

---

## 11. Bilan V1 / V2 `SkipUNetUnlearning`, Constat d'Évaluation & Réorganisation par Familles d'Approches (2 Déc. 2026)

### A. Historique & Résultats Comparés des Runs `SkipUNetUnlearning` (V0 -> V1 -> V2)
1. **V0 — Baseline `SkipUNet` standalone (`2026_11_30_115858`, arrêté à `ep=33`)** :
   - UNet 3D (`BatchNorm3d` encodeur, `GroupNorm` décodeur, `SkipGate`, 4 classifieurs d'échelles, `L1 voxel + 0.1*SSIM`, recalibration BN avant val).
   - `val/domain_acc = 0.251`, `L1 = 0.0054`, mais les radiomiques haute fréquence gardaient encore un signal scanner (`32.5% / 31.0%` sur 200 patchs Val vs `23.0% / 22.5%` VAE).
2. **V1 — Classifieur radiomique 24 HF + L1 lissée `3x5x5` + SSIM `0.1` (`2026_11_30_150421`, 150 epochs, best `ep=146`)** :
   - Ajout de `DifferentiableHFRadiomicsExtractor` (`24` features : Grad/Lap, FFT 3D, Soft-GLCM — **sans First-Order**) + `L1 lissée 3x5x5` en Stage 2 + rampe `lr_conf`.
   - **PyRadiomics 50 foies test (`10x5`)** : `H_med = 11.02`, `28/93` sig (`p < 0.01`), `65%` améliorées, biais foie `+1.92%` (vs `PET Brut` : `13.08`, `43/93` ; `VAE-Gaussian` : `11.06`, `29/93`, `61%`).
   - **Curie (`n = 81`)** : *Cold Brain* préservé (`p = 0.033`), Histologie LOOCV en hausse sur `6/6` configs (`FirstOrder_18` : `AUC 0.677-0.691`, `Texture_75` : `0.632-0.633` > VAE), **mais** `Cox OS` plat/légèrement négatif (`0.586` vs `0.603` brut, `-0.018`) et overshoot `SUVmax` sur lésions chaudes (`+51.5%`).
3. **V2 — Classifieur radiomique 35 features (+11 First-Order) + Ancres `SUVmean`/`Energy` + `stage2_ssim_weight=0.0` (`2026_12_01_153943`, 150 epochs, best `ep=134`)** :
   - Ajout de 11 features First-Order de dispersion/histogramme/`SUVmax` dans la confusion, ancres `SUVmean`/`Energy`, `L1` lissée en SUV arithmétique (sans biais de Jensen), retrait de la `SSIM` en Stage 2, et 2 groupes de LR (`rad_decoder_lr_scale = 0.25`, `out_conv` exclu de `opt_conf`).
   - **PyRadiomics 50 foies test (`10x5`)** : très forte harmonisation (`H_med = 9.38`, **`7/93` sig `p < 0.01`**, **`81%` améliorées**, seul modèle réduisant les First-Order biaisées du foie ; `0/24` HF sig sur 200 patchs).
   - **Curie (`n = 81`)** : meilleur sur `SUVpeak` histologie (`AUC 0.683`, `BalAcc 64.0%`) et `All_93 BalAcc` (`64.5%`), **mais** chute sur `FirstOrder_18` LOOCV (`AUC 0.629-0.641`, `BalAcc 56.5%` vs `0.677-0.691` en V1 et `0.698-0.712 / 67.7%` VAE), `Cox OS` toujours plat (`0.603` / `0.570` vs `0.642 / 0.620` VAE `10/10` seeds), retour de l'overshoot `SUVmax` en fin de run (`+44.1%` à `ep134`) et dérive à `ep149` (`+8.0%` foie, `51/93` sig).

### B. Leçons Clés (Réunion du 2 Déc. 2026)
1. **Harmoniser les First-Order par confusion adversariale dégrade le signal biologique tumoral** : la chute spécifique de `FirstOrder_18` entre V1 (`0.691`) et V2 (`0.641`) suggère que les First-Order tumorales portent une information discriminante clé (CE vs Adénocarcinome, et probablement Cox) qu'il ne faut pas pousser par confusion.
2. **Trop d'hyperparamètres et de learning rates** : multiplier `lr_main`, `lr_main_stage2`, `lr_dm`, `lr_dm_stage2`, `lr_conf_init`, `lr_conf`, `rad_decoder_lr_scale`, `rad_conf_weight`, ancres multiples crée une usine à gaz difficile à interpréter et instable en fin de run -> **revenir à 1 LR simple par stage (Stage 1 / Stage 2) et un nombre minimal de poids**.
3. **Les métriques superficielles ne suffisent pas** : `V2 (ep134)` bat largement le VAE sur Kruskal-Wallis foie (`7/93` vs `29/93`), mais le VAE le domine nettement en survie Cox (`+0.039 / +0.051`, `10/10` seeds). L'adversarial pur est sous-contraint et variable d'un run à l'autre.

### C. Réorganisation des Pistes par Familles d'Approches (Sans Diverger des Incréments Fixés)

#### Famille 1 — Évaluation Biologique & Pronostique (transverse à toutes les méthodes)
- **Référence Inter-Organes ↑ / Intra-Organes ↓ ancrée sur `EARL`** : mesurer sur nos centres déjà masqués (`liver`, `spleen`, `lung`, `brain`, `urinary_bladder`, `lesion`) le ratio séparation inter-organes / variance intra-organe inter-centres, avec `EARL1/2` comme base de comparaison.
- **Survie & Histologie Curie** : garder Cox OS/TTF continu (10 seeds) + Histologie LOOCV + Cold Brain (en évitant de conclure sur une simple coupure médiane `SUVmax`).
- **Validation multi-cohortes / *Leave-One-Center-Out* (moins prioritaire — en attente de labels)** : dès qu'un autre dataset avec étiquettes cliniques sera disponible, identifier un biomarqueur sur `X` cohortes, montrer son effacement sur 1 cohorte et sa préservation post-harmonisation.
- **Écartés** : fantômes physiques (modèles trop instables dessus) et contamination synthétique PSF/bruit (biais machine réel trop complexe).

#### Famille 2 — `SkipUNetUnlearning` Simplifié *(Priorité active : finir les incréments fixés avant de diverger)*
1. **Nettoyage / Simplification préalable** : revenir à 1 seul LR pour Stage 1 et 1 LR pour Stage 2 (plus un facteur simple si nécessaire), retirer les First-Order de la confusion (`24` features HF uniquement, comme V1), et garder `SSIM = 0` en Stage 2 (ou ablation propre L1 lissée vs L1 classique).
2. **Incrément suivant fixé (Axe 1, Incr. 3)** : **Préservation de rang biologique intra-centre** (*Pairwise Ranking* / `Spearman` différentiable sur `fo_mean`, `fo_p90`, `fo_p99`, `fo_log_energy`, `fo_iqr`) pour protéger directement le classement inter-patients (`C-index` Cox).

#### Famille 3 — `OutputUnlearningUNet` *(Axe 2 déjà fixé, après les incréments Skip-UNet)*
- UNet global 3D en `GroupNorm` partout (zéro `BatchNorm` interne) + `PatchResNet3D` externe sur `x_hat` (détails en Section 10.C).

#### Famille 4 — Paradigme Contrastif Inter-Organes ↑ / Intra-Organes ↓ *(À intercaler en test entre deux évaluations UNet)*
- **Remplacement pur du désapprentissage adversarial sur le UNet actuel** (1 seul optimiseur, 1 seul LR, zéro classifieur de domaine) :
  - Batch mixte : patchs corps entier aléatoires + patchs centrés sur organes connus (`liver`, `spleen`, `lung`, `brain`, `urinary_bladder`, `lesion`).
  - Reconstruction appliquée sur **100% des patchs** (garantit la reconstruction volume entier).
  - Perte contrastive (`SupCon` / prototypes EMA) appliquée **uniquement sur les patchs étiquetés `(organe, centre)`** : positifs = même organe / centres différents ; négatifs = organes différents (y compris du même centre).
  - Deux cibles simples à comparer : sur les **features du UNet** et/ou sur les **radiomiques différentiables locales** de `x_hat` (hors `TMTV`/`TLG`, impossibles par patch).

#### Famille 5 — Pistes Secondaires / En Réserve *(Basse priorité — après avoir creusé le UNet)*
- **VAE + Contrastif** (sans ComBat ; *DeepComBat* écarté car réintroduit les contraintes de ComBat ; *CALAMITI* distinct par son échange de style entre patients A/B + discriminateur, non retenu).
- **Slice 2D / slab fin + Contrastif par centre** (tout en bas du palier : perte de contexte 3D en Z pour les radiomiques et coût mémoire trop lourd en corps entier).
- **Coarse-to-Fine 3D** (écarté : trop complexe pour la physique locale TEP).

---

## 12. Identification & Validation des Biomarqueurs Impactés par la Signature Machine (3 Déc. 2026)

### A. Hétérogénéité Inter-Centres & Interne à Curie (Foie sain `PET brut`, sphère)
- **Profils physiques des 5 centres d'entraînement (`N = 1 444` foies sains)** : `SUVmean` varie peu (`2.36` à `2.54`), mais le bruit et la texture locale varient d'un facteur `1.6x` à `2.25x` (`a100` le plus lisse : `CV = 0.084`, `GLCM_Contrast = 0.517` -> `nantes/rennes` les plus bruités/nets : `CV = 0.114 - 0.134`, `GLCM_Contrast = 1.055 - 1.165`).
- **Curie (`N = 81`) est la cohorte la plus hétérogène en interne** : `CV = 0.103` avec l'`IQR` le plus large des 6 cohortes (`0.036`, contre `0.013` pour `a100` et `0.017` pour `nantes`), s'étendant du profil lisse (`P10 = 0.076`) au profil très bruité (`P90 = 0.143`).

### B. Criblage Univarié (93 Features) : Quelles Features Harmoniser en Priorité ?
En croisant le biais scanner mesuré sur les **1 444 foies sains des 5 centres** (Kruskal-Wallis `H_foie5` : plus `H` est grand et `p` petit, plus le biais machine est fort) avec le pouvoir pronostique **univarié** sur la lésion la plus chaude de **Curie** (`OS` / `TTF` C-index, `Histologie` AUC), une **seule famille physique cohérente** (granularité / homogénéité locale voxel-à-voxel) cumule fort biais machine et fort gain pronostique post-harmonisation (`VAE - Gaussian`) :

| Biomarqueur (tumeur Curie) | Biais scanner 5 centres (`H_foie5`) | `OS` C-index (`PET -> VAE-Gaussian`) | `TTF` C-index (`PET -> VAE-Gaussian`) | Histologie `AUC` (`PET`) |
| :--- | :---: | :---: | :---: | :---: |
| `glrlm_ShortRunEmphasis` | `359.2` | `0.621 -> 0.655 (+0.034)` | `0.614 -> 0.642 (+0.028)` | `0.627` |
| `glrlm_RunPercentage` | `373.7` | `0.618 -> 0.651 (+0.033)` | `0.608 -> 0.635 (+0.027)` | `0.611` |
| `gldm_LargeDependenceEmphasis` | `374.3` | `0.619 -> 0.650 (+0.031)` | `0.608 -> 0.635 (+0.027)` | `0.587` |
| `glszm_LargeAreaLowGrayLevelEmphasis` | `264.9` | `0.608 -> 0.649 (+0.041)` | `0.597 -> 0.638 (+0.041)` | `0.564` |
| `glcm_Idm` (et `glcm_Id`) | `373.0` | `0.609 -> 0.648 (+0.039)` | `0.601 -> 0.634 (+0.033)` | `0.653` |
| `gldm_SmallDependenceEmphasis` | `470.8` | `0.597 -> 0.634 (+0.037)` | `0.594 -> 0.629 (+0.035)` | `0.659` |

- **Histologie (Adénocarcinome vs Épidermoïde, `n = 74`)** : les features à la fois très biaisées et très discriminantes sont `glcm_DifferenceEntropy` (`H = 371.3`, `AUC = 0.719`), `firstorder_Uniformity` (`H = 221.2`, `AUC = 0.731`) et `glrlm_GrayLevelNonUniformityNormalized` (`H = 223.6`, `AUC = 0.732`).
- **Lien avec `Skip-UNet V2 (ep134)`** : `V2` n'améliorait que `GLSZM` (échelle macro : `0.608 -> 0.631`) et laissait plates les 5 features fines (`GLRLM`, `GLCM Idm`, `GLDM` : `0.604 - 0.612`), ce qui explique son absence de gain en survie `Cox OS` par rapport au `VAE - Gaussian`.

### C. Validation Directe de la Fuite Machine : Corrélation `r(Foie sain, Tumeur)`
Chez un même patient, la micro-texture du foie sain ne devrait pas corréler biologiquement avec celle de sa tumeur pulmonaire ; une corrélation de Spearman significative `r(foie, tumeur) > 0` mesure donc directement la **signature machine partagée** qui fuit dans la tumeur (y compris sans connaître l'étiquette scanner).

- **Multi-centre (`a100 + chb + nantes + rennes`, `PET brut`, `N = 253`)** : **`34/93`** features corrèlent entre foie sain et tumeur (`p < 0.05`, dont **`24/93`** à `p < 0.01`), et **les 6 biomarqueurs de survie ci-dessus sont tous significativement touchés** (`r = +0.155` à `+0.242`, `p = 0.0001` à `0.013`). Sur les `N = 97` patients strictement appariés, **`VAE - Gaussian`** réduit les corrélations significatives de **`11/93 -> 3/93`** (`p < 0.05`) et **`3/93 -> 0/93`** (`p < 0.01`).
- **Interne à Curie (apparié `N = 50`)** : **`VAE - Gaussian`** divise par plus de 2 la corrélation médiane `|r(foie, tumeur)|` (**`0.109 -> 0.042`**) et ramène le nombre de features corrélées (`p < 0.05`) de **`12/93 -> 3/93`** (niveau du hasard pur).
- **Conclusion** : ces résultats confirment directement sur vraies données que `GLRLM`, `GLCM Idm`, `GLDM` et `GLSZM` sont contaminées par le bruitage machine dans la tumeur, et que retirer cette fuite révèle le signal pronostique.

> **Règle modèle de référence** : seul **`VAE - Gaussian` (`harmonized-pet-gaussian`)** est conservé comme référence VAE (les anciennes colonnes `harmonized-pet-vae` dans `master_radiomics.csv` sont dépréciées et ignorées).

---

## 13. Bilan des Méthodes Testées (Verdicts), Diagnostic Contraste & Nouvelle Feuille de Route (`OutputUNet v2` -> `OutputVAE`) (4–9 Déc. 2026)

### A. Tableau de Suivi & Verdicts de Toutes les Méthodes Évaluées

*Protocole unifié : `Curie` externe zero-shot (`n = 81` OS/TTF sur 10 graines, `n = 74` Histologie LOOCV régularisée et `C=0.5`) + `240` VOIs multi-organes non vus (`10×4` : `a100`, `chb`, `nantes`, `rennes` × 6 organes), PyRadiomics `binWidth = 0.25` (`configs/pyradiomics_settings.yaml`).*

| Méthode / Run | Scores clés (`OS` / `Hist C=0.5` / `Foie KW` / `Cerveau H` / `6 Org F` / `SUVmax>1.5x`) | Verdict (1–2 phrases : ce qui a marché / échoué) |
| :--- | :--- | :--- |
| **`PET Standard`** *(baseline)* | `OS=0.603` \| `Hist=0.620/0.636` \| `Foie=15.86 (74/93)` \| `Brain=9.45` \| `F=1.601` \| `0/81` | Référence brute fortement biaisée entre scanners (`74/93` features foie `p<0.01`) et fuite foie↔tumeur (`17/93`). |
| **`VAE — Gaussian`** *(réf. VAE, `2026_10_23_162550`)* | **`OS=0.642 (p=0.045)`** \| `Hist=0.671/0.689` \| **`Foie=6.25 (0/93, +1.1%)`** \| **`Brain=2.49`** \| `F=1.793` \| `13/81` | **Meilleur modèle global en survie OS, Foie et Cerveau** grâce à un débruitage sélectif (`Foie Var -33%`, `Lésion Contr -32%`, ratio `38.1×`). **Points faibles** : pics `SUVmax` excessifs (`13/81 > 1.5x`, max `1.99x`), biais cerveau (`-16.8%`), dégradation vessie et histologie en retrait face au UNet. |
| **`Skip-UNet Dinsdale L1 box`** *(`2026_12_03_151204`, ep95)* | `OS=0.590` \| `Hist=0.659/0.648` \| `Foie=14.34 (62/93, +7.0%)` \| `F=1.92–2.03` \| `1/81` | **Écarté** : préserve bien la séparation inter-organes (`F~2.0`), mais sans classifieur radiomique sur `x_hat` l'harmonisation foie reste quasi nulle (`62/93`) et l'OS n'avance pas. |
| **`Skip-UNet Inc1`** *(`2026_12_04_122645`, `Rad27` + `L1-Gauss1.5`, sans contrastif, `inc1_last`)* | `OS=0.606` \| **`Hist=0.738/0.752`** (`Reg 0.701`) \| `Foie=10.76 (40/93, -8.0%)` \| `Brain=9.53` \| `F=1.846` \| **`0/81`** | **Meilleur Skip-UNet en Histologie (+12 pts vs PET) et fidélité SUV (`0/81`, max `1.07x`)**, avec fuite foie↔tumeur éliminée (`0/93`). **Point faible** : harmonisation foie/cerveau encore incomplète (`s0` laisse passer le bruit 2 mm) et `Cox OS` plafonné à `0.606`. |
| **`Skip-UNet Inc2 fort`** *(`2026_12_06_105017`, contrastif fort, `inc2f_ep113`)* | `OS=0.578` \| `Hist=0.639/0.580` \| **`Foie=4.03 (7/93, +2.1%)`** \| `Brain=9.80` \| `F=1.668` \| `2/81` | **Record absolu en Foie KW (`4.03`, bat le VAE `6.25` de 36 %)** et biais SUV très serré sur les 6 organes. **Point faible** : sur-harmonise la biologie tumorale (`Hist`, `Sain/Lés`, `Fisher` et `OS` en baisse). |
| **`Skip-UNet Inc2b Light`** *(`2026_12_06_181932`, contrastif léger ÷4–5×, `inc2b_last` / `ep135`)* | `OS=0.580–0.592` \| `Hist=0.641–0.692` (`Reg 0.682–0.700`) \| `Foie=7.60 (9/93, -2.0%)` \| `Brain=11.58` \| `F=1.801–1.871` \| `0–2/81` | **Meilleur compromis Skip-UNet Foie KW (`7.60`, `9/93`) + biologie (`Foie/Rate 98.8%`, `Lésion H=1.63`)**. **Point faible** : le contrastif sur `Rad27` n'aide pas `Cox OS` (`0.580–0.592`) et laisse `Brain H` élevé (`11.6`). |
| **`Skip-UNet Inc3 (No-s0)`** *(`2026_12_07_130535` -> `2026_12_08_101335`, sans `s0`, sans contrastif)* | `OS=0.579–0.605` \| `Hist=0.518–0.616` \| `Foie=10.72–14.99` \| `Brain=9.4–13.7` \| `F=1.49–1.88` \| `0/81` (`9/81` last) | **Abandonné (ablation décisive)** : couper `s0` sous `L1-Gauss1.5` détruit **`89 %` du contraste lésionnel** (`26.0 -> 2.78`), effondre `corr_PET` (`0.955 -> 0.55`) et l'histologie sous le PET brut, tout en lissant tous les centres uniformément sans réduire l'écart relatif `rennes/a100`. Prouve que `s0` est indispensable au contraste tumoral. |
| **`OutputUnlearningUNet v1`** *(`2026_12_08_154813`, `UNet GN` + `PatchResNet3D[x,10*HF]` + `Rad27` + `L1-Gauss1.5`, `ep41/ep46/ep48`)* | `OS=0.608` (`TTF=0.594`) \| `Hist=0.706/0.720` \| **`Foie=5.53 (5/93)`** / `7.42 (1/93)` \| **`Brain=7.50`** \| **`LOCO 95.8%, F=2.054`** \| **`0/81`** | **Très prometteur sur le paradigme image-level** : bat déjà le VAE en Foie KW (`5.53`), 1er UNet à réduire `Brain H` (`9.45 -> 7.50`), record `6 Org LOCO (95.8%)` / `Foie-Rate (F=0.70)`, bat le VAE en Histologie (`0.720`) et meilleur `OS/TTF` UNet. **Point faible** : `L1-Gauss1.5` seule + `lr_conf` trop fort (`5e-6` vs `1e-5`) provoque un sur-lissage sévère (`Liv Var 0.011`, `Les Contr 2.08`, `SUVmax 0.60`) puis des striures verticales après `ep52`. |

### B. Diagnostic Transverse Clé : Ratio `Contraste Lésion / Bruit Foie`

Le croisement direct des 40 patients test (`10×4`) montre la condition exacte pour gagner simultanément sur `Cox OS`, `Histologie` et `KW` :
- **`PET Brut`** : `Foie Var = 0.073` (`a100=0.038 .. rennes=0.147`) | `Lésion Contr = 26.00` (ratio `32.8×`).
- **`VAE — Gaussian`** : `Foie Var = 0.049` (`-33 %`, aligne `a100/chb/nantes` à `0.04–0.05`) | `Lésion Contr = 17.76` (`-32 %` seulement -> ratio **monte à `38.1×`**) | `corr_PET(OS-tex) = 0.904`.
- **`Inc3` & `Out v1`** : `Lésion Contr` écrasé à `1.16–3.04` (`-89 %` à `-95 %`) à cause de l'espace nul `7.1 mm` de `L1-GaussIso1.5` seule -> `corr_PET` chute (`0.45–0.72`), plafonnant `Cox OS`.
- **Règle d'ingénierie retenue** : ne plus jamais laisser un espace nul de `7 mm` sans contrainte haute fréquence face à un adversaire puissant (`PatchResNet3D`), et protéger explicitement le contraste intra-tumoral (`SUV > 3.5`).

### C. Feuille de Route Réorganisée (Priorité Ordonnée)

#### 1. En cours — `OutputUnlearningUNet v2` (Anti-flou & Anti-striures)
- **Fichiers** : `pet_harmonization/models/output_unet_unlearning.py`, `configs/unlearning/output_unet_v2.yaml`, `scripts/train/train_output_unet_unlearning.py`, `scripts/inference/infer_output_unet_unlearning.py`.
- **Correctifs ciblés** : reprise directe des poids Stage 1 validés (`--init-weights stage1_final_epoch=019`, `rec=0.0049`, `dm=0.904`, `rad=0.626`), reconstruction **`L1-Gauss(sigma=1.0, 4.7 mm) + rappel de netteté (0.30 * L1_voxel + 0.05 * SSIM) + ancres SUV (0.20/0.04)`**, `PatchResNet3D` conservant `hf_sigma=1.5` (`10× HF`), et ratio d'optimisation calmé à **`10:1`** (`lr_main=2e-5`, `lr_conf=2e-6`, rampe 10 époques).
- **Objectif** : conserver les gains d'`Out v1` (`Foie KW ~5–6`, `Brain H < 7.5`, `Hist > 0.72`, `6 Org F ~2.0`) tout en ramenant la netteté/contraste tumoral au niveau du VAE (`Les Contr ~14–18`, `SUVmax ~0.95–1.0`, `corr_PET ~0.90`) pour débloquer `Cox OS >= 0.64`.

#### 2. Axe 3A — `OutputVAE` Classique (1 seul espace latent `z` + Unlearning Image-Level)
- **Principe** : VAE 3D standard (sans branche style, sans skip `s0` ; `GroupNorm` + bottleneck variationnel `z ~ q(z|x)`), qui possède naturellement le biais inductif prouvé du VAE (`Cox OS = 0.642`, `Brain H = 2.49`, fort ratio `Lésion/Foie`), couplé directement à notre pipeline **image-level sur `x_hat`** (`PatchResNet3D[x_hat, 10*HF]` + `Rad27` + ancres SUV `0.20/0.04`).
- **Gain attendu** : éliminer les 3 défauts du VAE d'octobre (`13/81` pics `SUVmax > 1.5x`, biais cerveau `-16.8%`, histologie `0.67`) tout en gardant une architecture simple à 1 espace latent et entraînée proprement sur le manifeste `35/35`.

#### 3. Axe 3B — `OutputVAE` Dual-Decode (`Content + Style` à Double Décodage Simultané)
- **Principe (lève structurellement le conflit reconstruction vs harmonisation)** :
  - L'encodeur bifurqué produit `(z_content, z_style)`, et le décodeur génère **2 images à chaque itération** :
    1. **Branche 1 — Reconstruction fidèle avec style natif** : `x_rec = Dec(z_content, z_style)`
       - Perte de reconstruction **exacte (`L1` voxel + `SSIM`)** `x_rec ≈ x` (zéro conflit, zéro flou).
       - `PatchResNet3D(x_rec)` et `Rad27(x_rec)` **doivent reconnaître le vrai centre** (`CrossEntropy(y)`) -> force la signature scanner à passer par `z_style`.
    2. **Branche 2 — Sortie harmonisée en mode neutre/canonique** : `x_harm = Dec(z_content, z_style_0)` (`z_style_0` fixe `N(0, I)` ou `0`)
       - **Confusion de Dinsdale sur `x_harm`** : `PatchResNet3D(x_harm)` et `Rad27(x_harm)` **ne doivent plus reconnaître le centre** (entropie maximale `1/5`), rétropropagée sur `z_content` + décodeur.
       - **Invariants quantitatifs (`x_harm` vs `x`)** : `L1-Gauss` + ancres `SUVmean`/`Energy` (+ `Hot-L1` optionnel) pour verrouiller l'échelle SUV (évite les dérives `-19%/-28%` des anciens styles médians).
  - **Garde-fou technique critique** : en Étape B, entraîner les classifieurs sur les deux vues (`x_rec.detach()` et `x_harm.detach()`, avec gestion propre des stats BN entre `x_rec` et `x_harm`) afin que `x_harm` ne puisse jamais tromper `PatchResNet3D` par un simple décalage de distribution artificiel.

#### 4. Axe 3C — Incrément Final : Apprentissage Contrastif Ciblé (sur `OutputVAE Dual-Decode` ou `OutputUNet`)
- **Auto-cohérence pairée exacte `(x_rec, x_harm)`** : les deux images représentent exactement le **même patch patient** sous deux styles différents (natif vs neutre) -> cycle léger `Enc_content(x_harm) ≈ z_content.detach()` (ou `InfoNCE` pairé) garantissant l'invariance stricte de `z_content` au changement de style.
- **Contrastif inter-centres / inter-organes intelligent** (appliqué **uniquement sur `x_harm`**, jamais sur `x_rec`, en s'appuyant sur des paires positives anatomiques/organes propres plutôt que sur le `Rad27` global de `Inc2`) pour maximiser le ratio `Inter-Organes ↑ / Intra-Organes ↓` sans éroder les features pronostiques.


