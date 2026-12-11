#!/usr/bin/env python3
"""Misura i reset LeRobot dei due task stick di Meta-World, a azione nulla."""

import argparse
from contextlib import ExitStack
import gzip
import hashlib
from importlib.metadata import distributions
import json
import math
import os
from pathlib import Path
import platform
import random
import sys


TASK = ("stick-pull-v3", "stick-push-v3")
SEME_MT1 = 42
SEME_INIZIALE = 1000
N_EPISODI = 50
ORIZZONTE = 500
PASSI = (10, 50, 500)
FRAME_SKIP = 5
CAMERA = "corner2"
CAMERA_POS = (0.75, 0.075, 0.7)
RENDER_MODE = "rgb_array"
VERSIONI_MUJOCO = ("3.3.7", "3.8.1", "3.15.0")


def crea_ambiente(task, stack, metaworld, mujoco):
    # LeRobot main, integrazione metaworld.py, vista raw L75-L97, L133-L149.
    mt1 = metaworld.MT1(task, seed=SEME_MT1)
    env = mt1.train_classes[task](render_mode=RENDER_MODE, camera_name=CAMERA)
    stack.callback(env.close)
    env.set_task(mt1.train_tasks[0])
    env.model.cam_pos[2] = CAMERA_POS
    env.reset()
    env._freeze_rand_vec = False
    env.seeded_rand_vec = True

    if (env.frame_skip, env.max_path_length) != (FRAME_SKIP, ORIZZONTE):
        raise RuntimeError(f"{task}: frame skip o orizzonte inatteso")

    # Il thermos è il corpo mobile figlio di "object", titolare di obj_slidex.
    joint = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "obj_slidex")
    stick = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "stick")
    if min(joint, stick) < 0 or int(env.model.jnt_dofadr[joint]) != 15:
        raise RuntimeError(f"{task}: schema del bastone o di qvel[15] inatteso")
    thermos = int(env.model.jnt_bodyid[joint])
    return env, thermos, stick


def posa(dati, corpo):
    return {
        "xyz_m": dati.xpos[corpo].tolist(),
        "quat_wxyz": dati.xquat[corpo].tolist(),
    }


def stato(dati, thermos):
    return {
        "tempo_s": float(dati.time),
        "qpos": dati.qpos.tolist(),
        "qvel": dati.qvel.tolist(),
        "x_thermos_m": float(dati.xpos[thermos, 0]),
    }


def misura_batch(task, ambienti, semi, azione):
    episodi = []
    stati = []
    for (env, thermos, stick), seme in zip(ambienti, semi, strict=True):
        # LeRobot main, integrazione L204-L213 e local_vector_env.py L503-L513.
        env.seed(seme)
        env.reset(seed=seme)
        episodi.append({
            "seme": seme,
            "posa_reset": {
                "thermos": posa(env.data, thermos),
                "bastone": posa(env.data, stick),
            },
            "qvel_15_m_s": float(env.data.qvel[15]),
            "delta_x_m": {str(passo): None for passo in PASSI},
            "passi_eseguiti": 0,
            "successo": False,
            "terminato": False,
            "troncato": False,
        })
        stati.append([stato(env.data, thermos)])

    # LocalVectorEnv lascia fermo ogni ambiente terminato fino al prossimo reset.
    attivi = list(range(len(ambienti)))
    for passo in range(1, ORIZZONTE + 1):
        prossimi = []
        for i in attivi:
            env, thermos, _ = ambienti[i]
            episodio, traccia = episodi[i], stati[i]
            _, _, done, truncated, info = env.step(azione.copy())

            # Meta-World aggiorna la cinematica in set_state e dopo step.
            # Una lettura del simulatore evita di introdurre un mj_forward extra.
            quadro = stato(env.data, thermos)
            if env._did_see_sim_exception or quadro["tempo_s"] <= traccia[-1]["tempo_s"]:
                raise RuntimeError(
                    f"{task}, seme {episodio['seme']}, passo {passo}: simulazione instabile"
                )
            traccia.append(quadro)

            # LeRobot main, integrazione L233-L253, LocalVectorEnv L374-L395.
            successo = bool(info.get("success", 0))
            terminato = bool(done or successo)
            troncato = bool(truncated or passo == ORIZZONTE)
            episodio.update(
                passi_eseguiti=passo, successo=successo,
                terminato=terminato, troncato=troncato,
            )
            if passo in PASSI:
                episodio["delta_x_m"][str(passo)] = (
                    quadro["x_thermos_m"] - traccia[0]["x_thermos_m"]
                )
            if not (terminato or troncato):
                prossimi.append(i)
        attivi = prossimi
        if not attivi:
            break

    return zip(episodi, stati, strict=True)


def misura_task(task, uscita, batch_size, metaworld, mujoco, np):
    nome_traccia = f"{task}.jsonl.gz"
    impronta = hashlib.sha256()
    episodi = []
    azione = np.zeros(4, dtype=np.float32)
    fine = SEME_INIZIALE + N_EPISODI

    with ExitStack() as stack:
        traccia = stack.enter_context(gzip.open(uscita / nome_traccia, "wb", compresslevel=3))
        ambienti = [
            crea_ambiente(task, stack, metaworld, mujoco) for _ in range(batch_size)
        ]
        # LeRobot main, lerobot_eval.py L480-L482, L525-L546, L660-L677.
        for primo in range(SEME_INIZIALE, fine, batch_size):
            semi = range(primo, primo + batch_size)
            for episodio, stati in misura_batch(task, ambienti, semi, azione):
                if episodio["seme"] >= fine:
                    continue
                riga = json.dumps(
                    {"episodio": episodio, "stati": stati},
                    sort_keys=True, separators=(",", ":"), allow_nan=False,
                ).encode("utf-8") + b"\n"
                traccia.write(riga)
                impronta.update(riga)
                episodi.append({**episodio, "sha256_traccia": hashlib.sha256(riga).hexdigest()})

    return {
        "episodi": episodi,
        "traccia": nome_traccia,
        "sha256_tracce": impronta.hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uscita", required=True, type=Path, help="Cartella nuova")
    parser.add_argument(
        "--batch-size", type=int, default=0,
        help="Ambienti per task. 0 usa l'autotuning di LeRobot",
    )
    args = parser.parse_args()
    if args.batch_size < 0:
        parser.error("--batch-size deve essere almeno 0")

    os.environ["MUJOCO_GL"] = "disable"
    import mujoco
    import metaworld
    import numpy as np

    pacchetti = {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in distributions()
    }
    motore = mujoco.mj_versionString()
    if pacchetti.get("metaworld") != "3.0.0":
        parser.error("Serve metaworld==3.0.0, come nell'immagine LeRobot")
    if motore not in VERSIONI_MUJOCO or pacchetti.get("mujoco") != motore:
        parser.error(f"Atteso MuJoCo {', '.join(VERSIONI_MUJOCO)} con binding corrispondenti")

    # configs/default.py L215-L231 e lerobot_eval.py L770-L778.
    cpu = os.cpu_count() or 4
    automatico = max(1, math.floor(cpu * 0.7))
    batch_size = min(args.batch_size or automatico, N_EPISODI)
    random.seed(SEME_INIZIALE)
    np.random.seed(SEME_INIZIALE)

    args.uscita.mkdir(parents=True, exist_ok=False)
    riassunto = {
        "formato": 1,
        "protocollo": "lerobot-metaworld-stick-azioni-nulle",
        "fonte_lerobot": {"ref": "main", "consultata": "2026-12-10"},
        "motore_mujoco": motore,
        "pacchetti": pacchetti,
        "python": sys.version,
        "piattaforma": platform.platform(),
        "sha256_script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "codifica_traccia": "SHA-256 dei byte JSONL decompressi, LF incluso",
        "semi": list(range(SEME_INIZIALE, SEME_INIZIALE + N_EPISODI)),
        "passi": list(PASSI),
        "impostazioni": {
            "seme_mt1": SEME_MT1,
            "indice_train_task": 0,
            "batch_size": batch_size,
            "camera_name": CAMERA,
            "camera_pos": list(CAMERA_POS),
            "render_mode": RENDER_MODE,
            "osservazioni": "stato MuJoCo",
            "MUJOCO_GL": os.environ["MUJOCO_GL"],
            "frame_skip": FRAME_SKIP,
            "max_episode_steps": ORIZZONTE,
            "eval_max_episode_steps": None,
            "reward_function_version": "v2",
            "azione": [0.0] * 4,
        },
        "task": {},
    }
    for task in TASK:
        print(f"MuJoCo {motore} | {task} | batch {batch_size}", flush=True)
        riassunto["task"][task] = misura_task(
            task, args.uscita, batch_size, metaworld, mujoco, np
        )

    temporaneo = args.uscita / "riassunto.tmp"
    temporaneo.write_text(
        json.dumps(riassunto, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporaneo.replace(args.uscita / "riassunto.json")


if __name__ == "__main__":
    main()
