"""Convertit une annotation LabelMe (JSON) en masque PNG noir et blanc.

Le masque obtenu a exactement les dimensions de l'image (orientation EXIF
corrigee comme dans segment.py), ce qui garantit l'alignement pour IoU et Dice.

Usage :
    python json_vers_masque.py --json annotations/Manioc3.json \
        --image images/Manioc3.jpeg --label symptome \
        --sortie masques/annotation_manuelle.png
"""
import argparse
import json

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True, help="fichier JSON enregistre par LabelMe")
    p.add_argument("--image", required=True, help="image annotee (la meme que pour segment.py)")
    p.add_argument("--label", default="symptome", help="nom de l'etiquette a convertir")
    p.add_argument("--sortie", default="masques/annotation_manuelle.png")
    a = p.parse_args()

    image = ImageOps.exif_transpose(Image.open(a.image))
    largeur, hauteur = image.size
    with open(a.json, encoding="utf-8") as f:
        annotation = json.load(f)

    if (annotation.get("imageWidth"), annotation.get("imageHeight")) != (largeur, hauteur):
        raise ValueError(
            f"Le JSON a ete cree sur une image de {annotation.get('imageWidth')} x "
            f"{annotation.get('imageHeight')} mais {a.image} fait {largeur} x {hauteur} : "
            "il faut annoter la meme image que celle de segment.py."
        )

    masque = Image.new("L", (largeur, hauteur), 0)
    dessin = ImageDraw.Draw(masque)
    n = 0
    for forme in annotation.get("shapes", []):
        if forme.get("label") != a.label:
            continue
        if forme.get("shape_type", "polygon") != "polygon":
            print(f"Forme ignoree (type {forme.get('shape_type')}) : utilisez des polygones.")
            continue
        dessin.polygon([tuple(pt) for pt in forme["points"]], fill=255)
        n += 1
    if n == 0:
        raise ValueError(f"Aucun polygone d'etiquette '{a.label}' dans {a.json}.")

    masque.save(a.sortie)
    surface = int((np.array(masque) > 0).sum())
    print(f"{n} polygone(s) '{a.label}' -> {a.sortie} ({largeur} x {hauteur}), surface : {surface} px")


if __name__ == "__main__":
    main()
