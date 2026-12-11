#!/usr/bin/env python3
"""Ricalcola le conte del PIANO dagli NPZ. Dipendenza esterna: NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np


STATO = ("qpos", "qvel", "pos_oggetti", "quat_oggetti")
CAMPI = (*STATO, "ingresso_reset", "azioni", "success", "tempo")


def leggi_episodio(percorso):
    with np.load(percorso, allow_pickle=False) as file:
        return {nome: file[nome] for nome in CAMPI}


def byte_uguali(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def ricalcola_task(dir_a, dir_b, task, schema, semi, k):
    n = 2 * k + 1
    fasi = {nome: dict(identici=0, colpiti=0, sfiorati=0, max_oggetti_cm=0.0)
            for nome in ("reset", "zero_K", "casuale_K", "traiettoria")}
    successi = {f"passi_{verso}": 0 for verso in ("0_a_1", "1_a_0")}
    successi["semi_con_cambio_success"] = 0
    for gruppo in ("almeno_una_volta", "finale"):
        for verso in ("0_a_1", "1_a_0"):
            successi[f"semi_successo_{gruppo}_{verso}"] = 0
    for etichetta in ("A", "B"):
        successi[f"semi_riusciti_almeno_una_volta_{etichetta}"] = 0

    for cartella in (dir_a, dir_b):
        nomi = {p.name for p in (cartella / task).glob("*.npz")}
        if nomi != {f"{i:05d}.npz" for i in range(semi)}:
            raise ValueError(f"{cartella / task}: serie NPZ incompleta o inattesa")

    corpi = len(schema["corpi"])
    forme = {"qpos": (n, schema["nq"]), "qvel": (n, schema["nv"]),
             "pos_oggetti": (n, corpi, 3), "quat_oggetti": (n, corpi, 4)}
    for seme in range(semi):
        relativo = Path(task) / f"{seme:05d}.npz"
        a, b = [leggi_episodio(base / relativo) for base in (dir_a, dir_b)]
        for nome in ("ingresso_reset", "azioni"):
            if not byte_uguali(a[nome], b[nome]):
                raise ValueError(f"{relativo}: {nome} diverso fra i due ingressi")

        stesso_passo = np.ones(n, dtype=bool)
        for nome, forma in forme.items():
            va, vb = a[nome], b[nome]
            if (va.shape != forma or vb.shape != forma or va.dtype != vb.dtype
                    or not np.isfinite(va).all() or not np.isfinite(vb).all()):
                raise ValueError(f"{relativo}: campo {nome} invalido")
            a_byte = np.ascontiguousarray(va).view(np.uint8).reshape(n, -1)
            b_byte = np.ascontiguousarray(vb).view(np.uint8).reshape(n, -1)
            stesso_passo &= (a_byte == b_byte).all(axis=1)

        distanze_m = np.linalg.norm(a["pos_oggetti"] - b["pos_oggetti"], axis=-1).max(axis=1)
        for fase, selezione in (("reset", 0), ("zero_K", k), ("casuale_K", 2 * k),
                                 ("traiettoria", slice(None))):
            metri = float(np.max(distanze_m[selezione]))
            identico = np.all(stesso_passo[selezione])
            esito = "identici" if identico else "colpiti" if metri > 0.001 else "sfiorati"
            fasi[fase][esito] += 1
            fasi[fase]["max_oggetti_cm"] = max(fasi[fase]["max_oggetti_cm"], 100 * metri)

        s, t = a["success"], b["success"]
        for episodio in (a, b):
            tempo = episodio["tempo"]
            flag = episodio["success"]
            if (tempo.shape != (n,) or not np.isfinite(tempo).all()
                    or np.any(np.diff(tempo) <= 0) or flag.shape != (2 * k,)
                    or flag.dtype != np.bool_ or episodio["azioni"].shape[0] != 2 * k):
                raise ValueError(f"{relativo}: tempo, azioni o flag invalidi")
        successi["passi_0_a_1"] += int(np.count_nonzero(~s & t))
        successi["passi_1_a_0"] += int(np.count_nonzero(s & ~t))
        successi["semi_con_cambio_success"] += int(np.any(s != t))
        successi["semi_riusciti_almeno_una_volta_A"] += int(s.any())
        successi["semi_riusciti_almeno_una_volta_B"] += int(t.any())
        for gruppo, sa, sb in (("almeno_una_volta", s.any(), t.any()), ("finale", s[-1], t[-1])):
            successi[f"semi_successo_{gruppo}_0_a_1"] += int(not sa and sb)
            successi[f"semi_successo_{gruppo}_1_a_0"] += int(sa and not sb)

    totale = fasi["traiettoria"]
    classe = "identico" if totale["identici"] == semi else "sfiorato"
    if totale["colpiti"] >= 5:
        classe = "colpito"
    return {"classe_task": classe, "fasi": fasi, "reward_e_success": successi}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("A", type=Path)
    parser.add_argument("B", type=Path)
    parser.add_argument("--uscita", type=Path)
    args = parser.parse_args()
    ma, mb = [json.loads((c / "riassunto.json").read_text(encoding="utf-8"))
              for c in (args.A, args.B)]
    for nome in ("formato", "suite", "semi", "passi", "sha256_script"):
        if ma[nome] != mb[nome]:
            raise ValueError(f"Manifesti incompatibili: {nome}")
    if (ma["formato"] != 1 or ma["semi"] < 1 or ma["passi"] < 1 or not ma["task"]
            or set(ma["task"]) != set(mb["task"])):
        raise ValueError("Manifesti incompleti o incompatibili")

    rapporto = {nome: ma[nome] for nome in ("suite", "semi", "passi")}
    rapporto["task"] = {}
    for task, specifica in ma["task"].items():
        schema = specifica["schema"]
        if schema != mb["task"][task]["schema"]:
            raise ValueError(f"{task}: schema dei corpi o dei giunti diverso")
        rapporto["task"][task] = ricalcola_task(
            args.A, args.B, task, schema, ma["semi"], ma["passi"]
        )

    testo = json.dumps(rapporto, indent=2, allow_nan=False)
    if args.uscita is None:
        print(testo)
    else:
        with args.uscita.open("x", encoding="utf-8") as file:
            file.write(testo + "\n")


if __name__ == "__main__":
    main()
