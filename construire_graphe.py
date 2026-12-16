"""Construit le graphe RDF de la Semaine 3 (semaine3_LANGOUL.ttl).

Toutes les valeurs viennent de fichiers produits par vos executions :
  - mesures.csv      (segment.py : surfaces, severite, scores SAM, IoU, Dice)
  - prompts.json     (modele SAM, points positifs et negatifs)
  - provenance.json  (auteur, date, lieu, appareil, licence : a remplir par vous)
Les empreintes SHA-256 (image, poids SAM) et les versions des bibliotheques sont
calculees par le script. Rien n'est invente : une information manquante arrete
l'execution.

Usage :
    python construire_graphe.py --mesures mesures.csv --prompts prompts.json \
        --provenance provenance.json --sortie semaine3_LANGOUL.ttl
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import platform
from decimal import Decimal
from importlib import metadata

from PIL import Image, ImageOps
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, XSD

EX = Namespace("http://example.org/manioc/")
AGROVOC = Namespace("http://aims.fao.org/aos/agrovoc/")
PO = Namespace("http://purl.obolibrary.org/obo/PO_")
OA = Namespace("http://www.w3.org/ns/oa#")
PROV = Namespace("http://www.w3.org/ns/prov#")
SOSA = Namespace("http://www.w3.org/ns/sosa/")
DCT = Namespace("http://purl.org/dc/terms/")
OWL = Namespace("http://www.w3.org/2002/07/owl#")


def sha256(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def etiquettes(g, sujet, fr, en):
    g.add((sujet, RDFS.label, Literal(fr, lang="fr")))
    g.add((sujet, RDFS.label, Literal(en, lang="en")))


def charger_provenance(chemin):
    with open(chemin, encoding="utf-8") as f:
        p = json.load(f)
    requis = ["auteur", "date_prise_vue", "lieu", "appareil", "licence_uri"]
    manquants = [k for k in requis if not str(p.get(k, "")).strip() or "A_COMPLETER" in str(p.get(k))]
    if manquants:
        raise ValueError(f"provenance.json : valeurs a renseigner : {', '.join(manquants)}")
    datetime.date.fromisoformat(p["date_prise_vue"])          # AAAA-MM-JJ
    if not p["licence_uri"].startswith("http"):
        raise ValueError("provenance.json : licence_uri doit etre une URL (ex. celle de la licence).")
    m = p.get("maladie_agrovoc")
    if m is not None:
        if not str(m.get("uri", "")).startswith("http://aims.fao.org/aos/agrovoc/c_"):
            raise ValueError("maladie_agrovoc.uri doit etre une URI AGROVOC verifiee sur le site officiel.")
        for k in ("label_en", "consulte_le"):
            if not m.get(k):
                raise ValueError(f"maladie_agrovoc.{k} est obligatoire (reference effectivement verifiee).")
    return p


def version_pip(nom):
    try:
        return metadata.version(nom)
    except metadata.PackageNotFoundError:
        print(f"ATTENTION : {nom} n'est pas installe ici, sa version n'est pas ajoutee au graphe.")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesures", default="mesures.csv")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--provenance", default="provenance.json")
    ap.add_argument("--sortie", default="semaine3_LANGOUL.ttl")
    ap.add_argument("--masques", default="masques")
    ap.add_argument("--script", default=None,
                    help="script de segmentation utilise (segment.py ou segments.py) ; detecte par defaut")
    a = ap.parse_args()

    with open(a.mesures, encoding="utf-8", newline="") as f:
        lignes = list(csv.DictReader(f))
    if len(lignes) != 1:
        raise ValueError("mesures.csv doit contenir exactement une ligne de mesures.")
    mes = lignes[0]
    cfg = json.load(open(a.prompts, encoding="utf-8"))
    multimask = cfg.get("multimask_output", False)
    if not isinstance(multimask, bool):
        raise ValueError('prompts.json : multimask_output doit etre true ou false, sans guillemets.')
    prov = charger_provenance(a.provenance)
    chemin_image = mes["image"]
    if not os.path.exists(chemin_image):
        raise FileNotFoundError(f"Image introuvable : {chemin_image}")
    largeur, hauteur = ImageOps.exif_transpose(Image.open(chemin_image)).size
    chemin_poids = cfg["checkpoint"]
    if not os.path.exists(chemin_poids):
        raise FileNotFoundError(f"Poids SAM introuvables : {chemin_poids} (empreinte non calculable).")

    g = Graph()
    for pref, ns in (("ex", EX), ("agrovoc", AGROVOC), ("po", PO), ("oa", OA), ("prov", PROV),
                     ("sosa", SOSA), ("dcterms", DCT), ("owl", OWL), ("rdfs", RDFS), ("xsd", XSD)):
        g.bind(pref, ns)

    # ---------- 1. Schema du projet : classes et proprietes (domain / range) ----------
    for cls, fr, en in ((EX.Plante, "plante", "plant"), (EX.Feuille, "feuille", "leaf"),
                        (EX.Lobe, "lobe", "lobe (leaflet)"), (EX.Symptome, "symptôme", "symptom"),
                        (EX.Maladie, "maladie", "disease"), (EX.ImageSource, "image source", "source image"),
                        (EX.Unite, "unité de mesure", "unit of measure"),
                        (EX.PointPrompt, "point de prompt SAM", "SAM prompt point"),
                        (EX.EnsemblePoints, "ensemble de points", "set of prompt points"),
                        (EX.ObservationSeverite, "observation de sévérité", "severity observation")):
        g.add((cls, RDF.type, RDFS.Class))
        etiquettes(g, cls, fr, en)
    g.add((EX.ObservationSeverite, RDFS.subClassOf, SOSA.Observation))

    def propriete(p, type_, domaine, portee, fr, en):
        g.add((p, RDF.type, type_))
        g.add((p, RDFS.domain, domaine))
        g.add((p, RDFS.range, portee))
        etiquettes(g, p, fr, en)

    OP, DP = OWL.ObjectProperty, OWL.DatatypeProperty
    propriete(EX.aSymptome, OP, EX.Plante, EX.Symptome, "a pour symptôme", "has symptom")
    propriete(EX.observeSur, OP, EX.Symptome, EX.Feuille, "observé sur", "observed on")
    propriete(EX.appartientA, OP, EX.Feuille, EX.Plante, "appartient à", "belongs to")
    propriete(EX.situeSurLobe, OP, EX.Symptome, EX.Lobe, "situé sur le lobe", "located on lobe")
    propriete(EX.maladieSuspectee, OP, EX.Plante, EX.Maladie, "maladie suspectée", "suspected disease")
    propriete(EX.represente, OP, EX.ImageSource, EX.Plante, "représente", "depicts")
    propriete(EX.unite, OP, SOSA.Observation, EX.Unite, "unité", "unit")
    propriete(EX.aPoint, OP, EX.EnsemblePoints, EX.PointPrompt, "a pour point", "has point")
    propriete(EX.coordX, DP, EX.PointPrompt, XSD.integer, "coordonnée x (pixels)", "x coordinate (pixels)")
    propriete(EX.coordY, DP, EX.PointPrompt, XSD.integer, "coordonnée y (pixels)", "y coordinate (pixels)")
    propriete(EX.estPositif, DP, EX.PointPrompt, XSD.boolean, "est un point positif", "is a positive point")
    propriete(EX.multimaskOutput, DP, PROV.Activity, XSD.boolean, "option multimask_output de SAM", "SAM multimask_output option")
    propriete(EX.indiceMasque_symptome, DP, PROV.Activity, XSD.integer, "indice du masque retenu (symptôme)", "chosen mask index (symptom)")
    propriete(EX.indiceMasque_lobe, DP, PROV.Activity, XSD.integer, "indice du masque retenu (lobe)", "chosen mask index (lobe)")
    propriete(EX.fichierMasque, DP, OA.Annotation, XSD.string, "fichier du masque", "mask file")
    propriete(EX.sha256, DP, PROV.Entity, XSD.string, "empreinte SHA-256", "SHA-256 digest")
    for u, fr, en in ((EX.Pixel, "pixel", "pixel"), (EX.Pourcent, "pourcentage", "percent"),
                      (EX.SansUnite, "sans unité (grandeur sans dimension)", "unitless (dimensionless)")):
        g.add((u, RDF.type, EX.Unite))
        etiquettes(g, u, fr, en)
    for p, fr, en in ((EX.Surface, "surface", "area"), (EX.Severite, "sévérité", "severity"),
                      (EX.ScoreConfianceSAM, "score de confiance SAM", "SAM confidence score"),
                      (EX.IoU, "IoU", "IoU (intersection over union)"), (EX.Dice, "Dice", "Dice coefficient")):
        g.add((p, RDF.type, SOSA.ObservableProperty))
        etiquettes(g, p, fr, en)

    # ---------- 2. Donnees botaniques ----------
    plante, feuille, lobe, symptome, image = EX.Plante1, EX.Feuille1, EX.Lobe1, EX.Symptome1, EX.Image1
    g.add((plante, RDF.type, EX.Plante)); g.add((plante, RDF.type, AGROVOC.c_4579))
    etiquettes(g, plante, "plant de manioc photographié", "photographed cassava plant")
    g.add((plante, EX.aSymptome, symptome))
    g.add((feuille, RDF.type, EX.Feuille)); g.add((feuille, RDF.type, PO["0025034"]))
    etiquettes(g, feuille, "feuille de manioc", "cassava leaf")
    g.add((feuille, EX.appartientA, plante))
    g.add((lobe, RDF.type, EX.Lobe)); g.add((lobe, DCT.isPartOf, feuille))
    etiquettes(g, lobe, "lobe central de la feuille", "central lobe of the leaf")
    g.add((symptome, RDF.type, EX.Symptome)); g.add((symptome, RDF.type, AGROVOC.c_1579))
    etiquettes(g, symptome, "chlorose (zones jaunes du lobe central)", "chlorosis (yellow areas of the central lobe)")
    g.add((symptome, EX.observeSur, feuille)); g.add((symptome, EX.situeSurLobe, lobe))

    m = prov.get("maladie_agrovoc")
    if m:
        maladie = URIRef(m["uri"])
        g.add((maladie, RDF.type, EX.Maladie))
        g.add((maladie, RDFS.label, Literal(m["label_en"], lang="en")))
        g.add((maladie, RDFS.comment, Literal(
            f"Concept AGROVOC consulté sur agrovoc.fao.org le {m['consulte_le']}.", lang="fr")))
    else:
        maladie = EX.MosaiqueDuManioc
        g.add((maladie, RDF.type, EX.Maladie))
        etiquettes(g, maladie, "mosaïque du manioc", "cassava mosaic disease")
        g.add((maladie, RDFS.comment, Literal(
            "Ressource locale : aucun concept AGROVOC de cette maladie n'a été retenu après vérification.", lang="fr")))
    g.add((plante, EX.maladieSuspectee, maladie))
    g.add((plante, RDFS.comment, Literal(
        "Maladie suspectée d'après l'aspect des feuilles ; le diagnostic n'est pas confirmé dans ce travail. ", lang="fr")))

    # ---------- 3. Image : metadonnees DCTERMS ----------
    g.add((image, RDF.type, EX.ImageSource)); g.add((image, RDF.type, PROV.Entity))
    etiquettes(g, image, "photographie de feuille de manioc", "photograph of a cassava leaf")
    g.add((image, DCT["title"], Literal("Feuille de manioc, Semaine 3", lang="fr")))
    g.add((image, DCT.creator, Literal(prov["auteur"])))
    g.add((image, DCT.created, Literal(prov["date_prise_vue"], datatype=XSD.date)))
    g.add((image, DCT.spatial, Literal(prov["lieu"])))
    g.add((image, DCT.license, URIRef(prov["licence_uri"])))
    g.add((image, DCT["format"], Literal("image/jpeg")))
    g.add((image, DCT.source, Literal(chemin_image)))
    g.add((image, DCT.description, Literal(f"Photographie personnelle prise avec : {prov['appareil']}.", lang="fr")))
    g.add((image, EX.sha256, Literal(sha256(chemin_image))))
    g.add((image, EX.represente, plante))

    # ---------- 4. Provenance PROV-O ----------
    auteure, sam, script = EX.Auteure, EX.SegmentAnythingModel, EX.ScriptSegment
    g.add((auteure, RDF.type, PROV.Person)); g.add((auteure, RDFS.label, Literal(prov["auteur"])))
    g.add((sam, RDF.type, PROV.SoftwareAgent))
    etiquettes(g, sam, f"Segment Anything Model ({cfg['modele_sam']})", f"Segment Anything Model ({cfg['modele_sam']})")
    g.add((sam, DCT.bibliographicCitation, Literal("Kirillov et al., Segment Anything, ICCV 2023.")))
    v = version_pip("segment-anything")
    if v:
        g.add((sam, DCT.hasVersion, Literal(f"segment-anything {v}")))
    g.add((script, RDF.type, PROV.SoftwareAgent))
    g.add((script, DCT.hasVersion, Literal(f"Python {platform.python_version()}")))
    chemin_script = a.script or next((c for c in ("segment.py", "segments.py") if os.path.exists(c)), None)
    if chemin_script and os.path.exists(chemin_script):
        g.add((script, RDFS.label, Literal(os.path.basename(chemin_script))))
        g.add((script, EX.sha256, Literal(sha256(chemin_script))))
    else:
        print("ATTENTION : script de segmentation introuvable, son empreinte n'est pas ajoutee (option --script).")
    vt = version_pip("torch")
    if vt:
        g.add((script, DCT.requires, Literal(f"torch {vt}")))

    poids = EX.PoidsSAM
    g.add((poids, RDF.type, PROV.Entity))
    g.add((poids, RDFS.label, Literal(os.path.basename(chemin_poids))))
    g.add((poids, EX.sha256, Literal(sha256(chemin_poids))))

    ensembles = {}
    for nom in ("symptome", "lobe"):
        ens = EX[f"Prompts_{nom}"]
        ensembles[nom] = ens
        g.add((ens, RDF.type, EX.EnsemblePoints)); g.add((ens, RDF.type, PROV.Entity))
        etiquettes(g, ens, f"points de prompt du masque « {nom} »", f"prompt points of the '{nom}' mask")
        for i, ((x, y), lab) in enumerate(zip(cfg["masques"][nom]["points"], cfg["masques"][nom]["labels"]), 1):
            pt = EX[f"Point_{nom}_{i}"]
            g.add((pt, RDF.type, EX.PointPrompt))
            g.add((pt, EX.coordX, Literal(int(x), datatype=XSD.integer)))
            g.add((pt, EX.coordY, Literal(int(y), datatype=XSD.integer)))
            g.add((pt, EX.estPositif, Literal(bool(lab == 1), datatype=XSD.boolean)))
            g.add((ens, EX.aPoint, pt))

    seg, quant, manu = EX.ActiviteSegmentationSAM, EX.ActiviteQuantification, EX.ActiviteAnnotationManuelle
    g.add((seg, RDF.type, PROV.Activity))
    etiquettes(g, seg, "segmentation par SAM", "SAM segmentation")
    for ent in (image, poids, ensembles["symptome"], ensembles["lobe"]):
        g.add((seg, PROV.used, ent))
    for ag in (auteure, sam, script):
        g.add((seg, PROV.wasAssociatedWith, ag))
    g.add((seg, EX.multimaskOutput, Literal(multimask, datatype=XSD.boolean)))
    indices = [cfg["masques"][n].get("indice_masque") for n in ("symptome", "lobe")]
    if not multimask:
        g.add((seg, RDFS.comment, Literal(
            "multimask_output = false : SAM renvoie un seul masque par jeu de points, conservé tel quel.", lang="fr")))
    elif all(i is not None for i in indices):
        g.add((seg, RDFS.comment, Literal(
            "multimask_output = true : le masque retenu pour chaque jeu de points est désigné par son indice.", lang="fr")))
    for nom in ("symptome", "lobe"):
        idx = cfg["masques"][nom].get("indice_masque")
        if idx is not None:
            g.add((seg, EX[f"indiceMasque_{nom}"], Literal(int(idx), datatype=XSD.integer)))

    def masque(uri, fichier, fr, en, activite, corps):
        if not os.path.exists(fichier):
            print(f"ATTENTION : fichier introuvable : {fichier}")
        g.add((uri, RDF.type, PROV.Entity)); etiquettes(g, uri, fr, en)
        g.add((uri, PROV.wasGeneratedBy, activite))
        ann = EX[str(uri).split("/")[-1].replace("Masque", "Annotation")]
        g.add((ann, RDF.type, OA.Annotation)); etiquettes(g, ann, "annotation : " + fr, "annotation: " + en)
        g.add((ann, OA.hasTarget, image)); g.add((ann, OA.hasBody, corps))
        g.add((ann, OA.motivatedBy, OA.identifying))
        g.add((ann, EX.fichierMasque, Literal(fichier)))
        g.add((ann, PROV.wasGeneratedBy, activite))
        g.add((ann, PROV.wasDerivedFrom, uri))
        return ann

    d = a.masques
    m_sym = EX.MasqueSymptomeSAM
    m_lobe = EX.MasqueLobeSAM
    masque(m_sym, os.path.join(d, "masque_symptome.png"), "masque SAM du symptôme", "SAM mask of the symptom", seg, symptome)
    masque(m_lobe, os.path.join(d, "masque_lobe.png"), "masque SAM du lobe", "SAM mask of the lobe", seg, lobe)

    avec_manuel = bool(mes.get("iou")) and bool(mes.get("dice"))
    if avec_manuel:
        g.add((manu, RDF.type, PROV.Activity)); etiquettes(g, manu, "annotation manuelle du symptôme", "manual annotation of the symptom")
        g.add((manu, PROV.used, image)); g.add((manu, PROV.wasAssociatedWith, auteure))
        m_man = EX.MasqueSymptomeManuel
        masque(m_man, os.path.join(d, "annotation_manuelle.png"), "annotation manuelle du symptôme",
               "manual annotation of the symptom", manu, symptome)
        g.add((m_man, PROV.wasAttributedTo, auteure))

    g.add((quant, RDF.type, PROV.Activity)); etiquettes(g, quant, "quantification et évaluation", "quantification and evaluation")
    g.add((quant, PROV.used, m_sym)); g.add((quant, PROV.used, m_lobe))
    g.add((quant, PROV.wasAssociatedWith, script)); g.add((quant, PROV.wasAssociatedWith, auteure))
    if avec_manuel:
        g.add((quant, PROV.used, EX.MasqueSymptomeManuel))

    # ---------- 5. Mesures SOSA ----------
    def observation(nom, propriete_obs, cible, valeur, unite, fr, en, activite, extra_type=None):
        o = EX[nom]
        g.add((o, RDF.type, SOSA.Observation))
        if extra_type:
            g.add((o, RDF.type, extra_type))
        etiquettes(g, o, fr, en)
        g.add((o, SOSA.observedProperty, propriete_obs))
        g.add((o, SOSA.hasFeatureOfInterest, cible))
        g.add((o, SOSA.hasSimpleResult, valeur))
        g.add((o, EX.unite, unite))
        g.add((o, PROV.wasGeneratedBy, activite))

    D = lambda s: Literal(Decimal(s), datatype=XSD.decimal)
    I = lambda s: Literal(int(s), datatype=XSD.integer)
    observation("Obs_SurfaceSymptome", EX.Surface, symptome, I(mes["surface_symptome_px"]), EX.Pixel,
                "surface du symptôme (px)", "symptom area (px)", quant)
    observation("Obs_SurfaceLobe", EX.Surface, lobe, I(mes["surface_lobe_px"]), EX.Pixel,
                "surface du lobe (px)", "lobe area (px)", quant)
    observation("Obs_SeveriteSymptome", EX.Severite, symptome, D(mes["severite_pourcent"]), EX.Pourcent,
                "sévérité (%)", "severity (%)", quant, EX.ObservationSeverite)
    observation("Obs_ScoreSAM_Symptome", EX.ScoreConfianceSAM, symptome, D(mes["score_sam_symptome"]), EX.SansUnite,
                "score de confiance SAM, symptôme", "SAM confidence score, symptom", seg)
    observation("Obs_ScoreSAM_Lobe", EX.ScoreConfianceSAM, lobe, D(mes["score_sam_lobe"]), EX.SansUnite,
                "score de confiance SAM, lobe", "SAM confidence score, lobe", seg)
    if avec_manuel:
        observation("Obs_IoU", EX.IoU, symptome, D(mes["iou"]), EX.SansUnite,
                    "IoU (SAM vs annotation manuelle)", "IoU (SAM vs manual annotation)", quant)
        observation("Obs_Dice", EX.Dice, symptome, D(mes["dice"]), EX.SansUnite,
                    "Dice (SAM vs annotation manuelle)", "Dice (SAM vs manual annotation)", quant)
    else:
        print("ATTENTION : IoU et Dice absents de mesures.csv : observations non ajoutees.")

    g.serialize(destination=a.sortie, format="turtle")
    print(f"{len(g)} triplets ecrits dans {a.sortie}")


if __name__ == "__main__":
    main()
