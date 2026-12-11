#!/usr/bin/env python3
"""Verifica e confronta le corse prodotte da reset_lerobot.py."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


TASK = ("stick-pull-v3", "stick-push-v3")
SEMI = list(range(1000, 1050))
PASSI = ("10", "50", "500")
SOGLIA_VX = 1e-6
SOGLIA_DX = 1e-3


def carica(cartella):
    run = json.loads((cartella / "riassunto.json").read_text(encoding="utf-8"))
    if (
        run["formato"] != 1
        or run["protocollo"] != "lerobot-metaworld-stick-azioni-nulle"
        or run["semi"] != SEMI
        or run["passi"] != list(map(int, PASSI))
        or set(run["task"]) != set(TASK)
    ):
        raise ValueError(f"{cartella}: manifesto incompatibile")

    for task in TASK:
        dati = run["task"][task]
        episodi = dati["episodi"]
        if [ep["seme"] for ep in episodi] != SEMI:
            raise ValueError(f"{cartella}/{task}: semi incompleti o fuori ordine")
        impronta = hashlib.sha256()
        with gzip.open(cartella / f"{task}.jsonl.gz", "rb") as traccia:
            for ep, riga in zip(episodi, traccia, strict=True):
                impronta.update(riga)
                if hashlib.sha256(riga).hexdigest() != ep["sha256_traccia"]:
                    raise ValueError(f"{cartella}/{task}/{ep['seme']}: SHA-256 diverso")
                atteso = {k: v for k, v in ep.items() if k != "sha256_traccia"}
                if json.loads(riga)["episodio"] != atteso:
                    raise ValueError(f"{cartella}/{task}/{ep['seme']}: manifesto incoerente")
        if impronta.hexdigest() != dati["sha256_tracce"]:
            raise ValueError(f"{cartella}/{task}: SHA-256 della serie diverso")
    return run


def tabella(intestazione, righe):
    print("| " + " | ".join(intestazione) + " |")
    print("| " + " | ".join("---" for _ in intestazione) + " |")
    for riga in righe:
        print("| " + " | ".join(map(str, riga)) + " |")


def numero(valore):
    return "n.d." if valore is None else f"{valore:.9g}"


def righe_riassunto(corse):
    for indice, run in enumerate(corse, start=1):
        for task in TASK:
            episodi = run["task"][task]["episodi"]
            n = len(episodi)
            veloci = [abs(ep["qvel_15_m_s"]) > SOGLIA_VX for ep in episodi]
            successi = sum(ep["successo"] for ep in episodi)
            for passo in PASSI:
                delta = [ep["delta_x_m"][passo] for ep in episodi]
                validi = [dx for dx in delta if dx is not None]
                deriva = [dx is not None and dx > SOGLIA_DX for dx in delta]
                entrambi = sum(v and d for v, d in zip(veloci, deriva, strict=True))
                yield (
                    indice, run["motore_mujoco"], task, passo,
                    f"{sum(veloci)}/{n}", f"{sum(deriva)}/{n}", f"{entrambi}/{n}",
                    f"{len(validi)}/{n}",
                    numero(1000 * median(validi) if validi else None),
                    numero(1000 * max(validi) if validi else None),
                    f"{successi}/{n}",
                )


def errore_angolo(a, b):
    # q e -q descrivono la stessa rotazione. La corda evita la perdita
    # di risoluzione di acos(dot) per angoli piccoli.
    na, nb = math.hypot(*a), math.hypot(*b)
    qa = [x / na for x in a]
    qb = [x / nb for x in b]
    corda = min(math.dist(qa, qb), math.dist(qa, [-x for x in qb]))
    return math.degrees(4.0 * math.asin(min(1.0, corda / 2.0)))


def righe_coppia(a, b):
    for task in TASK:
        episodi_a = {ep["seme"]: ep for ep in a["task"][task]["episodi"]}
        episodi_b = {ep["seme"]: ep for ep in b["task"][task]["episodi"]}
        for seme in SEMI:
            ea, eb = episodi_a[seme], episodi_b[seme]
            delta = []
            for passo in PASSI:
                da, db = ea["delta_x_m"][passo], eb["delta_x_m"][passo]
                delta.append(numero(None if da is None or db is None else 1000 * (db - da)))
            pose = []
            for corpo in ("thermos", "bastone"):
                pa, pb = ea["posa_reset"][corpo], eb["posa_reset"][corpo]
                pose.extend((
                    numero(1000 * math.dist(pa["xyz_m"], pb["xyz_m"])),
                    numero(errore_angolo(pa["quat_wxyz"], pb["quat_wxyz"])),
                ))
            yield (
                task, seme, numero(ea["qvel_15_m_s"]), numero(eb["qvel_15_m_s"]),
                *delta, *pose, f"{int(ea['successo'])}→{int(eb['successo'])}",
                f"{ea['passi_eseguiti']}→{eb['passi_eseguiti']}",
                "sì" if ea["sha256_traccia"] == eb["sha256_traccia"] else "no",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cartelle", type=Path, nargs="+")
    parser.add_argument(
        "--coppia", type=int, nargs=2, metavar=("A", "B"),
        help="Numeri delle cartelle da appaiare, a partire da 1. Automatico con due cartelle",
    )
    args = parser.parse_args()
    coppia = args.coppia
    n = len(args.cartelle)
    if coppia is None and n == 2:
        coppia = (1, 2)
    if coppia and (coppia[0] == coppia[1] or any(i < 1 or i > n for i in coppia)):
        parser.error("--coppia richiede due indici distinti fra 1 e il numero di cartelle")
    try:
        corse = [carica(cartella) for cartella in args.cartelle]
    except (OSError, EOFError, ValueError, KeyError) as errore:
        parser.error(str(errore))

    for i, (cartella, run) in enumerate(zip(args.cartelle, corse, strict=True), start=1):
        print(f"{i}. {cartella} (batch {run['impostazioni']['batch_size']})")
    print()
    tabella(
        (
            "Corsa", "MuJoCo", "Task", "Passo", "abs(vx) > 1e-6 m/s",
            "Δx > 1 mm", "Entrambe le soglie", "Δx disponibili",
            "Mediana Δx (mm)", "Massimo Δx (mm)", "Successi",
        ),
        righe_riassunto(corse),
    )
    if coppia:
        ia, ib = coppia
        a, b = corse[ia - 1], corse[ib - 1]
        print(f"\nA = corsa {ia}, B = corsa {ib}. Differenze di Δx calcolate come B − A.\n")
        if a["impostazioni"]["batch_size"] != b["impostazioni"]["batch_size"]:
            print("Le due corse hanno dimensioni del batch diverse.\n")
        tabella(
            (
                "Task", "Seme", "vx A (m/s)", "vx B (m/s)", "δΔx₁₀ (mm)",
                "δΔx₅₀ (mm)", "δΔx₅₀₀ (mm)", "δpos thermos (mm)",
                "δrot thermos (°)", "δpos bastone (mm)", "δrot bastone (°)",
                "Successo A→B", "Passi A→B", "SHA-256 uguale",
            ),
            righe_coppia(a, b),
        )


if __name__ == "__main__":
    main()
