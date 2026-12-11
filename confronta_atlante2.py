#!/usr/bin/env python3
"""Confronta due corse dell'Atlante 2. Tenere i due script nella stessa cartella."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from misura_atlante2 import (
    CAMPI_STATO,
    VERSIONE_FORMATO,
    aggiungi_stati,
    percorso_episodio,
)


SOGLIA_METRI = 0.001
CAMPI = set(CAMPI_STATO) | {
    "tempo", "ingresso_reset", "azioni", "reward", "success", "terminato", "troncato",
}


def identici(a, b):
    return (
        a.shape == b.shape
        and a.dtype.str == b.dtype.str
        and a.tobytes(order="C") == b.tobytes(order="C")
    )


def leggi_episodio(cartella, task, seme):
    percorso = percorso_episodio(cartella, task, seme)
    with np.load(percorso, allow_pickle=False) as archivio:
        if set(archivio.files) != CAMPI:
            raise ValueError(f"{percorso}: campi inattesi")
        return {campo: archivio[campo] for campo in CAMPI}


def controlla_coppia(a, b, schema, passi, etichetta):
    n_stati = 2 * passi + 1
    n_corpi = len(schema["corpi"])
    forme = {
        "qpos": (n_stati, schema["nq"]),
        "qvel": (n_stati, schema["nv"]),
        "pos_oggetti": (n_stati, n_corpi, 3),
        "quat_oggetti": (n_stati, n_corpi, 4),
        "tempo": (n_stati,),
        "reward": (2 * passi,),
        "success": (2 * passi,),
        "terminato": (2 * passi,),
        "troncato": (2 * passi,),
    }
    for campo in CAMPI:
        x, y = a[campo], b[campo]
        if x.shape != y.shape or x.dtype.str != y.dtype.str:
            raise ValueError(f"{etichetta}: forma o dtype diverso in {campo}")
        if campo in forme and x.shape != forme[campo]:
            raise ValueError(f"{etichetta}: forma invalida in {campo}")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"{etichetta}: dati non finiti in {campo}")

    if a["azioni"].ndim < 2 or len(a["azioni"]) != 2 * passi:
        raise ValueError(f"{etichetta}: numero di azioni invalido")
    for campo in ("ingresso_reset", "azioni"):
        if not identici(a[campo], b[campo]):
            raise ValueError(f"{etichetta}: {campo} diverso, coppia non valida")


def massimo_assoluto(a, b):
    return float(np.max(np.abs(a - b), initial=0.0))


def angolo_massimo(a, b):
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(na == 0) or np.any(nb == 0):
        raise ValueError("Quaternione nullo")
    qa, qb = a / na, b / nb
    qb = np.where(np.sum(qa * qb, axis=-1, keepdims=True) < 0, -qb, qb)
    differenza = np.linalg.norm(qa - qb, axis=-1)
    somma = np.linalg.norm(qa + qb, axis=-1)
    gradi = np.degrees(4.0 * np.arctan2(differenza, somma))
    return float(np.max(gradi, initial=0.0))


def metriche_vuote():
    return {
        "identici": 0,
        "colpiti": 0,
        "sfiorati": 0,
        "max_oggetti_cm": 0.0,
        "max_qpos_assoluto": 0.0,
        "max_qvel_assoluto": 0.0,
        "max_orientazione_gradi": 0.0,
    }


def aggiorna_metriche(conta, a, b, indici, distanza):
    picco = float(np.max(distanza[indici], initial=0.0))
    if all(identici(a[campo][indici], b[campo][indici]) for campo in CAMPI_STATO):
        classe = "identici"
    elif picco > SOGLIA_METRI:
        classe = "colpiti"
    else:
        classe = "sfiorati"
    conta[classe] += 1
    for nome, valore in (
        ("max_oggetti_cm", 100.0 * picco),
        ("max_qpos_assoluto", massimo_assoluto(a["qpos"][indici], b["qpos"][indici])),
        ("max_qvel_assoluto", massimo_assoluto(a["qvel"][indici], b["qvel"][indici])),
        (
            "max_orientazione_gradi",
            angolo_massimo(a["quat_oggetti"][indici], b["quat_oggetti"][indici]),
        ),
    ):
        conta[nome] = max(conta[nome], valore)


def confronta_task(cartella_a, cartella_b, task, meta_a, meta_b):
    passi = meta_a["passi"]
    record_a = meta_a["task"][task]
    record_b = meta_b["task"][task]
    schema = record_a["schema"]
    if schema != record_b["schema"]:
        raise ValueError(f"{task}: schema del modello diverso")

    sezioni = {
        "reset": slice(0, 1),
        "zero_K": slice(passi, passi + 1),
        "casuale_K": slice(2 * passi, 2 * passi + 1),
        "traiettoria": slice(None),
    }
    metriche = {fase: metriche_vuote() for fase in sezioni}
    esiti = {
        "passi_0_a_1": 0, "passi_1_a_0": 0, "semi_con_cambio_success": 0,
        "semi_riusciti_almeno_una_volta_A": 0,
        "semi_riusciti_almeno_una_volta_B": 0,
        "semi_successo_almeno_una_volta_0_a_1": 0,
        "semi_successo_almeno_una_volta_1_a_0": 0,
        "semi_successo_finale_0_a_1": 0, "semi_successo_finale_1_a_0": 0,
        "semi_reward_diverso_a_byte": 0, "max_reward_assoluto": 0.0,
    }
    gradino_per_seme = []
    semi_dati_diversi = 0
    impronta_a, impronta_b = hashlib.sha256(), hashlib.sha256()

    for seme in range(meta_a["semi"]):
        a = leggi_episodio(cartella_a, task, seme)
        b = leggi_episodio(cartella_b, task, seme)
        controlla_coppia(a, b, schema, passi, f"{task}, seme {seme}")
        aggiungi_stati(impronta_a, seme, a)
        aggiungi_stati(impronta_b, seme, b)
        semi_dati_diversi += int(any(not identici(a[k], b[k]) for k in CAMPI))

        distanza = np.linalg.norm(a["pos_oggetti"] - b["pos_oggetti"], axis=-1)
        for fase, indici in sezioni.items():
            aggiorna_metriche(metriche[fase], a, b, indici, distanza)
        oltre = np.argwhere(distanza > SOGLIA_METRI)
        if len(oltre):
            primo = int(oltre[0, 0])
            corpo = int(np.argmax(distanza[primo]))
            gradino_per_seme.append({
                "seme": seme,
                "primo_passo_oltre_1mm": primo,
                "corpo_a_massima_distanza_al_primo_passo": schema["corpi"][corpo],
                "cm_al_primo_passo": float(100.0 * distanza[primo, corpo]),
            })

        sa, sb = a["success"], b["success"]
        mai_a, mai_b = bool(sa.any()), bool(sb.any())
        esiti["passi_0_a_1"] += int(np.count_nonzero(~sa & sb))
        esiti["passi_1_a_0"] += int(np.count_nonzero(sa & ~sb))
        esiti["semi_con_cambio_success"] += int(np.any(sa != sb))
        esiti["semi_riusciti_almeno_una_volta_A"] += int(mai_a)
        esiti["semi_riusciti_almeno_una_volta_B"] += int(mai_b)
        esiti["semi_successo_almeno_una_volta_0_a_1"] += int(not mai_a and mai_b)
        esiti["semi_successo_almeno_una_volta_1_a_0"] += int(mai_a and not mai_b)
        esiti["semi_successo_finale_0_a_1"] += int(not sa[-1] and sb[-1])
        esiti["semi_successo_finale_1_a_0"] += int(sa[-1] and not sb[-1])
        esiti["semi_reward_diverso_a_byte"] += int(not identici(a["reward"], b["reward"]))
        esiti["max_reward_assoluto"] = max(
            esiti["max_reward_assoluto"], massimo_assoluto(a["reward"], b["reward"])
        )

    if (
        impronta_a.hexdigest() != record_a["sha256_stati"]
        or impronta_b.hexdigest() != record_b["sha256_stati"]
    ):
        raise ValueError(f"{task}: impronta dei dati diversa dal manifesto")

    intera = metriche["traiettoria"]
    if intera["colpiti"] * 10 >= meta_a["semi"]:
        classe = "colpito"
    elif intera["sfiorati"] or intera["colpiti"]:
        classe = "sfiorato"
    else:
        classe = "identico"
    return {
        "classe_task": classe,
        "fasi": metriche,
        "primi_passi_oltre_soglia": gradino_per_seme,
        "reward_e_success": esiti,
        "semi_con_almeno_un_campo_diverso": semi_dati_diversi,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--uscita", type=Path)
    parser.add_argument("--nullo", action="store_true")
    args = parser.parse_args()
    if args.a.resolve() == args.b.resolve():
        parser.error("Servono due cartelle di corse distinte")

    a, b = [
        json.loads((cartella / "riassunto.json").read_text(encoding="utf-8"))
        for cartella in (args.a, args.b)
    ]
    if a["formato"] != VERSIONE_FORMATO or b["formato"] != VERSIONE_FORMATO:
        raise ValueError("Versione del formato non supportata")
    for campo in (
        "suite", "semi", "passi", "python", "piattaforma", "impostazioni", "sha256_script",
    ):
        if a[campo] != b[campo]:
            raise ValueError(f"Manifesti incompatibili: {campo}")
    if not a["task"] or a["task"].keys() != b["task"].keys():
        raise ValueError("Liste dei task incompatibili")
    if a["semi"] < 1 or a["passi"] < 1:
        raise ValueError("Manifesto con semi o passi non validi")

    differenze_pacchetti = {
        nome: [a["pacchetti"].get(nome), b["pacchetti"].get(nome)]
        for nome in sorted(a["pacchetti"].keys() | b["pacchetti"].keys())
        if a["pacchetti"].get(nome) != b["pacchetti"].get(nome)
    }
    ammessi = set() if args.nullo else {"mujoco", "dm-control"}
    if set(differenze_pacchetti) - ammessi:
        raise ValueError(f"Pacchetti incompatibili: {differenze_pacchetti}")

    rapporto = {
        "suite": a["suite"],
        "semi": a["semi"],
        "passi": a["passi"],
        "soglia_oggetti_cm": 100.0 * SOGLIA_METRI,
        "sha256_misura": a["sha256_script"],
        "sha256_confronto": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "motori_mujoco": [a["motore_mujoco"], b["motore_mujoco"]],
        "versioni_diverse_A_B": differenze_pacchetti,
        "controllo_nullo": args.nullo,
        "task": {},
    }
    differenze = 0
    for task in sorted(a["task"]):
        esito = confronta_task(args.a, args.b, task, a, b)
        rapporto["task"][task] = esito
        differenze += esito["semi_con_almeno_un_campo_diverso"]
        m = esito["fasi"]["traiettoria"]
        n = esito["reward_e_success"]["semi_con_cambio_success"]
        print(
            f"{task}: {m['identici']} identici, {m['colpiti']} colpiti, "
            f"{m['sfiorati']} sfiorati | max {m['max_oggetti_cm']:.6g} cm | "
            f"{n} semi con cambio di successo",
            flush=True,
        )

    if args.nullo:
        rapporto["nullo_superato"] = differenze == 0
    uscita = args.uscita or Path(f"confronto-{a['suite']}.json")
    with uscita.open("x", encoding="utf-8") as file:
        json.dump(rapporto, file, indent=2, sort_keys=True)
        file.write("\n")
    print(f"Rapporto scritto in {uscita}", flush=True)
    if args.nullo and differenze:
        print(f"Controllo nullo fallito, {differenze} episodi con differenze", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
