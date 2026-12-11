#!/usr/bin/env python3
"""Confronta le politiche appaiate dopo il controllo A/A2."""

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np


def leggi_json(percorso):
    return json.loads(percorso.read_text(encoding="utf-8"))


def mcnemar_esatto(solo_a, solo_b):
    n = solo_a + solo_b
    coda = sum(comb(n, k) for k in range(min(solo_a, solo_b) + 1))
    return min(1.0, 2 * coda / 2**n)


def correggi_holm(righe):
    precedente = 0.0
    ordinate = sorted(righe.values(), key=lambda r: r["p_esatto"])
    for fattore, riga in enumerate(ordinate):
        precedente = max(precedente, min(1.0, (len(ordinate) - fattore) * riga["p_esatto"]))
        riga["p_holm"] = precedente


def carica(cartella, task, meta):
    episodi = leggi_json(cartella / f"{task}.json")["episodi"]
    if [e["seme"] for e in episodi] != list(range(meta["semi"])):
        raise ValueError(f"{cartella}, {task}: semi mancanti o fuori ordine")
    for e in episodi:
        primo = e["primo_passo"]
        if e["successo"] is not (primo is not None) or (
            primo is not None and (type(primo) is not int or not 1 <= primo <= meta["passi"])
        ):
            raise ValueError(f"{cartella}, {task}: esito incoerente")
    if sum(e["successo"] for e in episodi) != meta["task"][task]["successi"]:
        raise ValueError(f"{cartella}, {task}: conteggio incoerente")
    with np.load(cartella / f"{task}.npz", allow_pickle=False) as dati:
        pose = dati["pos_oggetti"]
    attesa = (meta["semi"], meta["passi"] + 1, len(meta["task"][task]["schema"]["corpi"]), 3)
    if pose.shape != attesa or pose.dtype != np.float64 or not np.isfinite(pose).all():
        raise ValueError(f"{cartella}, {task}: traiettorie invalide")
    return episodi, pose


def confronta_task(a, b, pos_a, pos_b):
    coppie = list(zip(a, b, strict=True))
    solo_a = sum(x["successo"] and not y["successo"] for x, y in coppie)
    solo_b = sum(y["successo"] and not x["successo"] for x, y in coppie)
    tempi = [y["primo_passo"] - x["primo_passo"] for x, y in coppie
             if x["successo"] and y["successo"]]
    distanza = 100 * np.linalg.norm(pos_b - pos_a, axis=-1).max(axis=-1)
    delta = solo_b - solo_a
    riga = {
        "successi_A": sum(e["successo"] for e in a),
        "successi_B": sum(e["successo"] for e in b),
        "solo_A": solo_a, "solo_B": solo_b,
        "delta_successi_B_meno_A": delta,
        "delta_punti_percentuali": 100 * delta / len(a),
        "cambiato": abs(delta) >= 3, "p_esatto": mcnemar_esatto(solo_a, solo_b),
        "p_holm": None,
        "successi_in_entrambi": len(tempi),
        "mediana_primo_passo_B_meno_A": float(np.median(tempi)) if tempi else None,
        "B_prima": sum(t < 0 for t in tempi),
        "stesso_passo": tempi.count(0),
        "B_dopo": sum(t > 0 for t in tempi),
        "max_cm": float(distanza.max()),
        "mediana_cm_per_passo": np.median(distanza, axis=0).tolist(),
        "max_cm_per_passo": distanza.max(axis=0).tolist(),
    }
    if "primo_entro_12cm_30" in a[0]:
        for nome, episodi in (("A", a), ("B", b)):
            riga[f"entro_12cm_nei_primi_30_{nome}"] = sum(
                e["primo_entro_12cm_30"] is not None for e in episodi
            )
    return riga


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("A", type=Path)
    parser.add_argument("A2", type=Path)
    parser.add_argument("B", type=Path)
    parser.add_argument("--uscita", required=True, type=Path)
    args = parser.parse_args()
    cartelle = (args.A, args.A2, args.B)
    if len({c.resolve() for c in cartelle}) != 3:
        parser.error("Servono tre cartelle distinte")
    meta = [leggi_json(c / "riassunto.json") for c in cartelle]
    ma, ma2, mb = meta
    for m, (motore, dm) in zip(meta, (("3.3.7", "1.0.34"), ("3.3.7", "1.0.34"),
                                      ("3.8.1", "1.0.41")), strict=True):
        if (m["formato"], m["semi"], m["passi"], m["seme_mt1"]) != (1, 50, 500, 1000003):
            raise ValueError("Formato o parametri fuori piano")
        if (m["pacchetti"]["mujoco"], m["pacchetti"]["dm-control"]) != (motore, dm):
            raise ValueError("Attesi gli ambienti nell'ordine A, A2, B")
        for chiave in ("registro", "script", "impostazioni", "python", "piattaforma"):
            if m[chiave] != ma[chiave]:
                raise ValueError(f"Registrazioni incompatibili: {chiave}")
        if set(m["task"]) != set(ma["task"]):
            raise ValueError("Insiemi di task diversi")

    registro = ma["registro"]
    if len(registro) != 50 or len(set(registro)) != 50 or not (0 < len(ma["task"]) <= 50):
        raise ValueError("Registro dei task invalido")
    if not set(ma["task"]) <= set(registro):
        raise ValueError("Task estranei al registro")

    righe = {}
    for task in (t for t in registro if t in ma["task"]):
        for m in (ma2, mb):
            for chiave in ("politica", "schema"):
                if m["task"][task][chiave] != ma["task"][task][chiave]:
                    raise ValueError(f"{task}: {chiave} incompatibile")
        (a, pa), (a2, pa2), (b, pb) = (
            carica(c, task, m) for c, m in zip(cartelle, meta, strict=True)
        )
        if a != a2 or pa.tobytes() != pa2.tobytes():
            raise ValueError(f"{task}: controllo nullo A/A2 fallito")
        for x, y in zip(a, b, strict=True):
            if x["sha256_ingresso"] != y["sha256_ingresso"]:
                raise ValueError(f"{task}, seme {x['seme']}: ingressi del reset diversi")
        righe[task] = confronta_task(a, b, pa, pb)

    completa = len(righe) == len(registro)
    if completa:
        correggi_holm(righe)
    rapporto = {
        "corsa_completa": completa, "semi": 50, "passi": 500,
        "episodi_identici_A_A2": 50 * len(righe), "task": righe,
    }
    with args.uscita.open("x", encoding="utf-8") as file:
        json.dump(rapporto, file, indent=2, allow_nan=False)
        file.write("\n")

    if not completa:
        print("Corsa parziale: p di Holm omessi.")
    print("task\tA/50\tB/50\tsolo A\tsolo B\tdelta (pp)\tcambiato\tp esatto\tp Holm\tmax cm")
    for task, r in righe.items():
        p_holm = format(r["p_holm"], ".6g") if completa else "-"
        print(f"{task}\t{r['successi_A']}\t{r['successi_B']}\t{r['solo_A']}\t"
              f"{r['solo_B']}\t{r['delta_punti_percentuali']:+g}\t{r['cambiato']}\t"
              f"{r['p_esatto']:.6g}\t{p_holm}\t{r['max_cm']:.6g}")


if __name__ == "__main__":
    main()
