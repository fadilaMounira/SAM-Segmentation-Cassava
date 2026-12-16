"""Outil d'aide : affiche l'image avec une grille de coordonnees (x, y) en pixels
et, si on le demande, les points de prompts.json (vert = positif, rouge = negatif).

Usage :
    python outil_points.py --image images/Manioc3.jpeg --pas 100
    python outil_points.py --image images/Manioc3.jpeg --pas 100 --prompts prompts.json
Ouvrir ensuite grille.png : les nombres affiches sont des pixels de l'image ORIGINALE.
"""
import argparse
import json

from PIL import Image, ImageDraw, ImageFont, ImageOps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--pas", type=int, default=100, help="ecart de la grille en pixels")
    p.add_argument("--prompts", default=None)
    p.add_argument("--reduire", type=float, default=1.0, help="facteur d'affichage (ex. 0.5)")
    p.add_argument("--sortie", default="grille.png")
    a = p.parse_args()

    img = ImageOps.exif_transpose(Image.open(a.image)).convert("RGB")
    w, h = img.size
    s = a.reduire
    img = img.resize((int(w * s), int(h * s)))
    d = ImageDraw.Draw(img)
    try:
        police = ImageFont.load_default(size=max(12, int(18 * s)))
    except TypeError:
        police = ImageFont.load_default()

    for x in range(0, w, a.pas):
        d.line([(x * s, 0), (x * s, h * s)], fill=(255, 255, 255), width=1)
        d.text((x * s + 3, 3), str(x), fill=(255, 255, 0), font=police)
    for y in range(0, h, a.pas):
        d.line([(0, y * s), (w * s, y * s)], fill=(255, 255, 255), width=1)
        d.text((3, y * s + 3), str(y), fill=(255, 255, 0), font=police)

    if a.prompts:
        cfg = json.load(open(a.prompts, encoding="utf-8"))
        for nom, m in cfg["masques"].items():
            for (x, y), lab in zip(m["points"], m["labels"]):
                couleur = (0, 255, 0) if lab == 1 else (255, 0, 0)
                r = max(5, int(8 * s))
                d.ellipse([x * s - r, y * s - r, x * s + r, y * s + r], outline=couleur, width=3)
                d.text((x * s + r + 2, y * s - r), nom[0].upper(), fill=couleur, font=police)

    img.save(a.sortie)
    print(f"Image {w} x {h} (largeur x hauteur) -> {a.sortie}")


if __name__ == "__main__":
    main()
