"""Execute requete.rq sur le graphe RDF et enregistre le resultat reel.

Usage :
    python executer_requete.py --graphe semaine3_LANGOUL.ttl --requete requete.rq \
        --sortie resultat_requete.txt
"""
import argparse
import datetime

from rdflib import Graph


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graphe", default="semaine3_LANGOUL.ttl")
    p.add_argument("--requete", default="requete.rq")
    p.add_argument("--sortie", default="resultat_requete.txt")
    a = p.parse_args()

    g = Graph().parse(a.graphe, format="turtle")
    resultat = g.query(open(a.requete, encoding="utf-8").read())
    variables = [str(v) for v in resultat.vars]
    lignes = [[str(ligne[v]) if ligne[v] is not None else "" for v in variables] for ligne in resultat]
    largeurs = [max(len(v), *(len(l[i]) for l in lignes)) if lignes else len(v) for i, v in enumerate(variables)]
    def mise_en_forme(cellules):
        return " | ".join(c.ljust(w) for c, w in zip(cellules, largeurs))
    table = "\n".join([mise_en_forme(variables), "-+-".join("-" * w for w in largeurs)]
                      + [mise_en_forme(l) for l in lignes]) + "\n"

    entete = (f"# Requete : {a.requete} | graphe : {a.graphe} ({len(g)} triplets)\n"
              f"# Execute le {datetime.datetime.now():%Y-%m-%d %H:%M} | {len(resultat)} ligne(s)\n")
    with open(a.sortie, "w", encoding="utf-8") as f:
        f.write(entete + table)
    print(entete + table)
    print(f"Ecrit dans {a.sortie}")


if __name__ == "__main__":
    main()
