# Semaine 3 - LANGOUL : segmentation d'un symptôme du manioc (SAM) vers un graphe RDF


## 1. Données et provenance

- Image originale : `images/Manioc3.jpeg`
- Source / URL ou référence : https://drive.google.com/file/d/1tNlvN9um9Y1n9OFH6p75YSi-jFh9CnMw/view?usp=drivesdk.
- Auteur / photographe : LANGOUL FADILA MARIAMA MOUNIRA.
- Date et lieu de prise de vue, si disponibles : 2026-12-02.
- Licence et preuve de la licence : https://creativecommons.org/licenses/by-nc/4.0/.
 

## 2. Installation

Créer et activer un environnement virtuel, puis installer les dépendances :

```bash
python3 -m venv venv
# Linux/macOS
source venv/bin/activate
# Windows PowerShell : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Télécharger le checkpoint correspondant exactement au modèle SAM choisi
(`vit_b`, `vit_l` ou `vit_h`) depuis une source officielle. 

- URL vit_b : https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
- Nom du fichier : sam_vit_b_01ec64.pth
- Empreinte : ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912

## 3. Paramètres et segmentation

Compléter `prompts.json` avec le chemin réel de l'image, le modèle SAM, le
checkpoint et les coordonnées en pixels `(x, y)`. Les labels sont `1` pour
un point positif et `0` pour un point négatif, pour le symptôme et le lobe.

Outil d'aide qui affiche l'image avec une grille de coordonnees (x, y) en pixels
et les points de prompts.json (vert = positif, rouge = negatif).

```bash
python outil_points.py --image images/Manioc3.jpeg --pas 100 --prompts prompts.json
```

Exécuter le script en adaptant les chemins :

```bash
python segment.py --image images/Manioc3.jpeg --prompts prompts.json --checkpoint checkpoints/sam_vit_b_01ec64.pth
```

Le script doit produire deux masques distincts (symptôme et lobe), l'image
superposée et les mesures. Documenter les noms exacts des fichiers générés
et toute commande complémentaire. Le résultat doit être reproductible avec
les mêmes paramètres et le même checkpoint.

- masques/image_superposee.png : contient l'image superposée.
- masques/masque_lobe.png : contient le masque du lobe choisi en noir et blanc.
- masqes/masque_symptôme : contient le masque du lobe choisi en noir et blanc.

## 4. Annotation manuelle et mesures

Créer une annotation manuelle indépendante du symptôme et la conserver dans
`masques/`. Comparer cette annotation au masque SAM du symptôme, après avoir
vérifié que les dimensions et l'alignement sont identiques.

- Surface : nombre de pixels appartenant au masque.
- Sévérité (%) : `100 × surface_symptome_px / surface_lobe_px`.
- IoU : `intersection / union`.
- Dice : `2 × intersection / (pixels_SAM + pixels_manuels)`.

Le score retourné par SAM est distinct de IoU et Dice. Reporter les scores SAM
des deux masques, les surfaces, la sévérité, IoU et Dice dans `mesures.csv`.
Ne pas recopier les mesures de la Semaine 2.

```bash
pip install labelme
labelme images/Manioc3.jpeg --output annotations --labels symptome --nodata
```
si une option n'est pas reconnue (les versions varient), relancez sans --nodata

```bash
python json_vers_masque.py --json annotations/Manioc3.json \
    --image images/Manioc3.jpeg --label symptome \
    --sortie masques/annotation_manuelle.png
```

## 5. Graphe RDF et validation

Compléter `semaine3_LANGOUL.ttl` en utilisant les vocabulaires et identifiants
demandés dans les consignes. Déclarer les propriétés spécifiques du projet
avec leurs domaines et portées. Distinguer la maladie (mosaïque du manioc) du
symptôme observé (chlorose). Vérifier sur le site officiel AGROVOC le concept
de la maladie avant d'utiliser son identifiant.

Exécuter la validation SHACL :

```bash
pyshacl -s shapes.ttl -df turtle semaine3_LANGOUL.ttl
```

Enregistrer la sortie réelle de la commande dans `validation_shacl.txt`.
Le résultat attendu est `Conforms: True` si les données respectent les trois
contraintes SHACL.

## 6. Requête SPARQL

Compléter `requete.rq`, puis exécuter la requête sur le graphe RDF. Enregistrer
le résultat obtenu dans `resultat_requete.txt`. Le résultat doit présenter
l'image, le libellé du symptôme en français, le libellé en anglais et la
sévérité. Indiquer ici la commande ou le moyen exact utilisé.

Exécuter la requête :

```bash
python executer_requete.py --graphe semaine3_LANGOUL.ttl --requete requete.rq --sortie resultat_requete.txt
```


## 7. Note scientifique

Ajouter à la racine du dépôt `note_scientifique.pdf` (1 à 2 pages). Justifier
les vocabulaires, distinguer maladie et symptôme, donner le concept AGROVOC de
la maladie après vérification officielle et citer au moins trois références,
dont Kirillov et al., « Segment Anything », ICCV 2023.

## 8. Résultats réels

| Indicateur | Valeur |
| --- | --- |
| Surface du symptôme (pixels) | 5774 |
| Surface du lobe (pixels) | 20070 |
| Sévérité (%) | 28.7693 |
| Score SAM - symptôme | 0.7595 |
| Score SAM - lobe | 0.9417 |
| IoU (SAM vs annotation manuelle) | 0.5076 |
| Dice (SAM vs annotation manuelle) | 0.6734 |
| Nombre de triplets RDF | 399 |
| Validation SHACL | True |

## 9. Limites

Décrire en 3 à 5 lignes les limites observées : qualité et résolution de
l'image, ambiguïtés de segmentation, choix des points, annotation manuelle,
généralisation et limites des mesures. Ne pas présenter une limite supposée
comme un résultat observé. 

Le fichier image fait 756 × 1008 pixels, par conséquent les petits détails sont peu précis. La formule suppose que le symptôme est à l'intérieur du lobe. Si des pixels du symptôme sortent du lobe, le script les signale; la chlorose a des contours diffus qui dépendent de l'annotateur ; les points de prompt sont choisis manuellement et le résultat y est sensible ; 50 pixels du masque du symptôme sortent du masque du lobe, alors que la formule de sévérité suppose le symptôme inclus dans le lobe

## 10. Structure attendue du dépôt

```text
.
├── README.md
├── requirements.txt
├── requirements-freeze.txt
├── segment.py
├── prompts.json
├── json-vers-masque.py
├── annotations/
|	└── Manioc3.json
├── images/
│   └── Manioc3.jpeg
├── masques/
│   ├── masque_symptome.png
│   ├── masque_lobe.png
│   ├── annotation_manuelle.png
│   └── image_superposee.png
├── checkpoints/
│   └── sam_vit_b_01ec64.pth
├── mesures.csv
├── outil-points.py
├── annotation.py
├── construire_graphe.py
├── executer_requete.py
├── semaine3_LANGOUL.ttl
├── shapes.ttl
├── requete.rq
├── resultat_requete.txt
├── validation_shacl.txt
└── note_scientifique.pdf
```


