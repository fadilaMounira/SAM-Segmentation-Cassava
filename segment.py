"""Segmentation d'un symptome du manioc avec SAM, puis mesures.

Le masque du symptome et le masque du lobe viennent de SAM seul
(aucun seuillage de couleur). Tous les parametres (modele, points) sont lus
dans prompts.json : aucune valeur n'est ecrite en dur dans ce script.

Usage :
    python segments.py --image images/manioc3.jpeg --prompts prompts.json \
        --checkpoint checkpoints/sam_vit_b_01ec64.pth
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image, ImageOps

_CACHE = {}  # le modele SAM n'est charge qu'une fois par execution


def charger_prompts(chemin):
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def charger_image(chemin):
    """Charge l'image en RGB en appliquant l'orientation EXIF.

    Une photo de telephone peut etre stockee tournee avec une etiquette
    d'orientation. Sans cette correction, les coordonnees (x, y) lues dans une
    visionneuse ne correspondraient pas au tableau de pixels de Python.
    """
    return np.array(ImageOps.exif_transpose(Image.open(chemin)).convert("RGB"))


def _charger_predictor(modele, checkpoint):
    cle = (modele, checkpoint)
    if cle not in _CACHE:
        import torch
        from segment_anything import SamPredictor, sam_model_registry

        sam = sam_model_registry[modele](checkpoint=checkpoint)
        sam.to(device="cuda" if torch.cuda.is_available() else "cpu")
        _CACHE[cle] = SamPredictor(sam)
    return _CACHE[cle]


def segmenter(image_rgb, points, labels, modele, checkpoint, multimask=False):
    """Retourne (masque booleen, score SAM) pour une liste de points.

    points : [[x, y], ...] en pixels ; labels : 1 = positif, 0 = negatif.

    Choix multimask_output (a justifier dans le README) :
    - False (valeur par defaut ici) : on fournit plusieurs points, qui levent
      deja l'ambiguite (partie, objet ou ensemble) ; SAM renvoie alors un
      seul masque. La documentation de SAM recommande ce mode pour plusieurs
      points.
    - True : SAM renvoie 3 masques ; on garde celui qui a le score le plus
      eleve (np.argmax). A utiliser si un seul point est donne.
    Le score retourne est la confiance estimee par SAM : ce n'est ni l'IoU
    ni le Dice (ceux-ci comparent a l'annotation manuelle).
    """
    predictor = _charger_predictor(modele, checkpoint)
    predictor.set_image(image_rgb)
    masques, scores, _ = predictor.predict(
        point_coords=np.array(points, dtype=np.float32),
        point_labels=np.array(labels, dtype=np.int32),
        multimask_output=multimask,
    )
    i = int(np.argmax(scores))
    return masques[i].astype(bool), float(scores[i])


def iou(a, b):
    """Intersection sur union de deux masques booleens de meme dimension."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Dimensions differentes : {a.shape} et {b.shape}")
    union = np.logical_or(a, b).sum()
    if union == 0:
        raise ValueError("Union vide : les deux masques sont vides.")
    return float(np.logical_and(a, b).sum() / union)


def dice(a, b):
    """Coefficient de Dice : 2 * intersection / (pixels de a + pixels de b)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Dimensions differentes : {a.shape} et {b.shape}")
    total = a.sum() + b.sum()
    if total == 0:
        raise ValueError("Les deux masques sont vides.")
    return float(2 * np.logical_and(a, b).sum() / total)


def sauver_masque(masque, chemin):
    """Enregistre un masque booleen en PNG noir (0) et blanc (255)."""
    Image.fromarray(masque.astype(np.uint8) * 255).save(chemin)


def superposer(image, lobe, symptome):
    """Image avec le lobe (bleu, leger) et le symptome (magenta) superposes."""
    sortie = image.astype(np.float32)
    for masque, couleur, alpha in ((lobe, (0, 120, 255), 0.30),
                                   (symptome, (255, 0, 255), 0.55)):
        sortie[masque] = sortie[masque] * (1 - alpha) + np.array(couleur, np.float32) * alpha
    return sortie.clip(0, 255).astype(np.uint8)


def charger_manuel(chemin, forme):
    """Charge l'annotation manuelle (symptome seul) ; None si le fichier manque."""
    if not os.path.exists(chemin):
        return None
    im = Image.open(chemin)
    if im.mode == "P":                      # PNG a palette (ex. export LabelMe)
        masque = np.array(im) > 0
    else:
        masque = np.array(im.convert("L")) > 127
    if masque.shape != forme:
        raise ValueError(
            f"L'annotation manuelle fait {masque.shape} (hauteur, largeur) mais "
            f"l'image fait {forme} : elles doivent etre alignees sur la meme image."
        )
    return masque


def verifier_prompts(cfg, largeur, hauteur):
    if cfg.get("modele_sam") not in ("vit_b", "vit_l", "vit_h"):
        raise ValueError("prompts.json : modele_sam doit etre vit_b, vit_l ou vit_h.")
    for nom in ("symptome", "lobe"):
        pts = cfg["masques"][nom]["points"]
        lab = cfg["masques"][nom]["labels"]
        if len(pts) != len(lab):
            raise ValueError(f"{nom} : {len(pts)} points mais {len(lab)} labels.")
        if 1 not in lab:
            raise ValueError(f"{nom} : il faut au moins un point positif (label 1).")
        for x, y in pts:
            if [x, y] == [0, 0]:
                raise ValueError(f"{nom} : (0, 0) est la valeur du modele, a remplacer.")
            if not (0 <= x < largeur and 0 <= y < hauteur):
                raise ValueError(f"{nom} : le point ({x}, {y}) est hors de l'image "
                                 f"({largeur} x {hauteur}).")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manuel", default="masques/annotation_manuelle.png")
    p.add_argument("--sortie", default="masques")
    p.add_argument("--mesures", default="mesures.csv")
    args = p.parse_args()

    image = charger_image(args.image)
    hauteur, largeur = image.shape[:2]
    print(f"Image : {args.image} ({largeur} x {hauteur})")
    cfg = charger_prompts(args.prompts)
    verifier_prompts(cfg, largeur, hauteur)
    if os.path.normpath(cfg.get("image", "")) != os.path.normpath(args.image):
        print("ATTENTION : prompts.json indique une autre image que --image.")

    modele = cfg["modele_sam"]
    multimask = bool(cfg.get("multimask_output", False))
    s, l = cfg["masques"]["symptome"], cfg["masques"]["lobe"]

    symptome, score_sym = segmenter(image, s["points"], s["labels"], modele, args.checkpoint, multimask)
    lobe, score_lobe = segmenter(image, l["points"], l["labels"], modele, args.checkpoint, multimask)

    os.makedirs(args.sortie, exist_ok=True)
    sauver_masque(symptome, os.path.join(args.sortie, "masque_symptome.png"))
    sauver_masque(lobe, os.path.join(args.sortie, "masque_lobe.png"))
    Image.fromarray(superposer(image, lobe, symptome)).save(
        os.path.join(args.sortie, "image_superposee.png"))

    surf_sym, surf_lobe = int(symptome.sum()), int(lobe.sum())
    if surf_lobe == 0:
        raise ValueError("Le masque du lobe est vide : revoyez les points du lobe.")
    severite = 100 * surf_sym / surf_lobe
    hors_lobe = int((symptome & ~lobe).sum())
    if hors_lobe:
        print(f"ATTENTION : {hors_lobe} pixels du symptome sont hors du masque du lobe "
              f"({100 * hors_lobe / max(surf_sym, 1):.1f} % du symptome). "
              "La severite suppose un symptome inclus dans le lobe.")

    manuel = charger_manuel(args.manuel, symptome.shape)
    if manuel is None:
        print(f"Annotation manuelle absente ({args.manuel}) : IoU et Dice non calcules.")
        valeur_iou = valeur_dice = ""
    else:
        valeur_iou, valeur_dice = round(iou(symptome, manuel), 4), round(dice(symptome, manuel), 4)

    with open(args.mesures, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image", "modele_sam", "score_sam_symptome", "score_sam_lobe",
                    "surface_symptome_px", "surface_lobe_px", "severite_pourcent", "iou", "dice"])
        w.writerow([args.image, modele, round(score_sym, 4), round(score_lobe, 4),
                    surf_sym, surf_lobe, round(severite, 4), valeur_iou, valeur_dice])

    print(f"Modele : {modele} | multimask_output = {multimask}")
    print(f"Score SAM symptome : {score_sym:.4f} | lobe : {score_lobe:.4f}")
    print(f"Surface symptome : {surf_sym} px | lobe : {surf_lobe} px | severite : {severite:.2f} %")
    print(f"IoU : {valeur_iou} | Dice : {valeur_dice}")
    print(f"Fichiers ecrits dans {args.sortie}/ et {args.mesures}")


if __name__ == "__main__":
    main()
