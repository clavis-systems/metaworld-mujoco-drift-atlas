#!/usr/bin/env python3
"""Registra gli episodi delle politiche esperte di MetaWorld 3.0.0."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np

import misura_atlante2 as misura

PASSI = 500
SEMI = 50
STICK = {"stick-push-v3", "stick-pull-v3"}
COPPIE = {"3.3.7": "1.0.34", "3.8.1": "1.0.41"}


def impronta(**campi):
    h = hashlib.sha256()
    for nome, valori in sorted(campi.items()):
        array = np.asarray(valori)
        h.update(json.dumps([nome, array.dtype.str, array.shape]).encode())
        h.update(b"\n")
        h.update(array.tobytes(order="C"))
    return h.hexdigest()


def scrivi_json(percorso, dati):
    tmp = percorso.with_suffix(".tmp")
    tmp.write_text(json.dumps(dati, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(percorso)


def misura_episodio(task, seme, banco, classe):
    env = banco.train_classes[task](render_mode=None, reward_function_version="v2")
    try:
        # Come misura_atlante2.py, con l'osservazione restituita dal primo reset.
        env.seed(seme)
        env.set_task(banco.train_tasks[seme])
        ingresso = env._last_rand_vec.copy()
        obs, _ = env.reset()
        politica = classe()
        corpi, schema = misura.schema_modello("metaworld", task, env.model)
        copia = misura.mujoco.MjData(env.model)
        stati = [misura.istantanea(env.model, env.data, copia, corpi)]
        osservazioni = [obs.copy()]
        azioni, esiti, distanze = [], [], []

        for passo in range(1, PASSI + 1):
            # API Policy.get_action. MetaWorld limita internamente la parte XYZ.
            azione = np.asarray(politica.get_action(obs))
            if azione.shape != env.action_space.shape or not np.isfinite(azione).all():
                raise ValueError(f"{task}, seme {seme}, passo {passo}: azione invalida")
            obs, reward, termine, troncato, info = env.step(azione.copy())
            if env._did_see_sim_exception or termine or troncato != (passo == PASSI):
                raise RuntimeError(f"{task}, seme {seme}, passo {passo}: episodio invalido")
            flag = info["success"]
            if flag not in (0, 1):
                raise ValueError(f"{task}, seme {seme}: successo invalido {flag!r}")
            stati.append(misura.istantanea(env.model, env.data, copia, corpi))
            osservazioni.append(obs.copy())
            azioni.append(azione.copy())
            esiti.append((reward, bool(flag), termine, troncato))
            if task in STICK and passo <= 30:
                # Entrambi i task confrontano obs[11:14] con il proprio target.
                distanze.append(float(np.linalg.norm(obs[11:14] - env._target_pos)))

        traccia = {nome: np.stack([s[nome] for s in stati]) for nome in stati[0]}
        traccia.update(obs=np.stack(osservazioni), azioni=np.stack(azioni), esiti=esiti)
        if any(not np.isfinite(v).all() for v in traccia.values()):
            raise ValueError(f"{task}, seme {seme}: traiettoria non finita")
        if np.any(np.diff(traccia["tempo"]) <= 0):
            raise RuntimeError(f"{task}, seme {seme}: tempo simulato non crescente")
        primo = next((i for i, e in enumerate(esiti, 1) if e[1]), None)
        esito = {
            "seme": seme,
            "successo": primo is not None,
            "primo_passo": primo,
            "sha256_ingresso": impronta(ingresso=ingresso),
            "sha256_traccia": impronta(**traccia),
        }
        if task in STICK:
            esito["min_distanza_target_30_cm"] = 100 * min(distanze)
            esito["primo_entro_12cm_30"] = next(
                (i for i, d in enumerate(distanze, 1) if d <= 0.12), None
            )
        return esito, schema, traccia["pos_oggetti"]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uscita", required=True, type=Path)
    parser.add_argument("--task", help="Esegue solo questo task, per provare lo script")
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = "disable"

    import metaworld
    import mujoco
    # https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/policies/__init__.py
    from metaworld.policies import ENV_POLICY_MAP

    misura.mujoco = mujoco
    pacchetti = {nome: version(nome) for nome in (
        "mujoco", "dm-control", "metaworld", "gymnasium", "numpy", "scipy", "packaging",
    )}
    motore = mujoco.mj_versionString()
    comuni = {"metaworld": "3.0.0", "gymnasium": "1.4.0", "numpy": "2.3.5",
              "scipy": "1.18.1", "packaging": "26.4"}
    if (motore != pacchetti["mujoco"] or motore not in COPPIE
            or COPPIE[motore] != pacchetti["dm-control"]
            or any(pacchetti[nome] != v for nome, v in comuni.items())):
        raise RuntimeError(f"Versioni fuori piano: {pacchetti}")

    registro = list(metaworld.MT1.ENV_NAMES)
    if len(registro) != 50 or set(ENV_POLICY_MAP) != set(registro):
        raise RuntimeError("Il registro dei task e la mappa delle politiche devono coincidere")
    if args.task is not None and args.task not in ENV_POLICY_MAP:
        parser.error(f"task sconosciuto: {args.task}")
    compiti = [args.task] if args.task else registro
    args.uscita.mkdir(parents=True, exist_ok=False)

    riassunto = {
        "formato": 1, "semi": SEMI, "passi": PASSI, "seme_mt1": misura.SEME_MT1,
        "pacchetti": pacchetti, "registro": registro, "python": sys.version,
        "piattaforma": platform.platform(),
        "script": {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                   for f in (__file__, misura.__file__)},
        "impostazioni": {n: os.getenv(n) for n in (
            "MUJOCO_GL", "PYTHONHASHSEED", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        )},
        "task": {},
    }
    for task in compiti:
        banco = metaworld.MT1(task, seed=misura.SEME_MT1)
        if len(banco.train_tasks) != SEMI:
            raise RuntimeError(f"{task}: attese {SEMI} varianti MT1")
        classe = ENV_POLICY_MAP[task]
        episodi, posizioni = [], []
        schema_task = None
        for seme in range(SEMI):
            esito, schema, posizione = misura_episodio(task, seme, banco, classe)
            if schema_task is not None and schema != schema_task:
                raise RuntimeError(f"{task}, seme {seme}: cambio dello schema del modello")
            schema_task = schema
            episodi.append(esito)
            posizioni.append(posizione)
        np.savez_compressed(args.uscita / f"{task}.npz", pos_oggetti=np.stack(posizioni))
        scrivi_json(args.uscita / f"{task}.json", {"episodi": episodi})
        riusciti = sum(e["successo"] for e in episodi)
        riassunto["task"][task] = {
            "politica": classe.__name__, "schema": schema_task, "successi": riusciti,
        }
        print(f"{task}: {riusciti}/{SEMI}", flush=True)

    scrivi_json(args.uscita / "riassunto.json", riassunto)


if __name__ == "__main__":
    main()
