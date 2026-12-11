#!/usr/bin/env python3
"""Misura un ambiente software dell'Atlante 2. Richiede una cartella nuova."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

import numpy as np


ALOHA = {
    "AlohaInsertion-v0": ("peg", "socket"),
    "AlohaTransferCube-v0": ("box",),
}
CAMPI_STATO = ("qpos", "qvel", "pos_oggetti", "quat_oggetti")
VERSIONE_FORMATO = 1
SEME_MT1 = 1_000_003
SEME_AZIONI = 73_129


def percorso_episodio(cartella, task, seme):
    return cartella / task / f"{seme:05d}.npz"


def aggiungi_stati(impronta, seme, dati):
    """Impronta dei dati, indipendente dal contenitore ZIP di NumPy."""
    for campo in CAMPI_STATO:
        array = dati[campo]
        intestazione = [seme, campo, array.dtype.str, array.shape]
        impronta.update(json.dumps(intestazione, separators=(",", ":")).encode())
        impronta.update(b"\n")
        impronta.update(array.tobytes(order="C"))


@lru_cache(maxsize=4)
def immagine_nera(height=480, width=640, **_):
    return np.zeros((height, width, 3), dtype=np.uint8)


@contextmanager
def ambiente(suite, task, seme, banco):
    if suite == "metaworld":
        # MetaWorld v3.0.0, metaworld/__init__.py L66-L77, L177-L187
        # e L364-L389. È la stessa classe di task costruita dalla factory MT1.
        env = banco.train_classes[task](
            render_mode=None, reward_function_version="v2"
        )
        try:
            # MetaWorld, metaworld/sawyer_xyz_env.py L244-L255 e L265-L284.
            env.seed(seme)
            env.set_task(banco.train_tasks[seme % 50])
            ingresso = np.array(env._last_rand_vec, copy=True)

            # MetaWorld, metaworld/sawyer_xyz_env.py L600-L617.
            env.reset()

            # Gymnasium v1.4.0, gymnasium/envs/mujoco/mujoco_env.py L73, L108-L120.
            yield env, env.model, env.data, ingresso
        finally:
            # Gymnasium v1.4.0, gymnasium/envs/mujoco/mujoco_env.py L149-L152.
            env.close()
        return

    # Gymnasium v1.4.0, gymnasium/envs/registration.py L587 sgg.
    # gym-aloha v0.1.5, gym_aloha/__init__.py L2-L19 ed env.py L22-L42.
    env = gym.make(
        f"gym_aloha/{task}",
        obs_type="pixels",
        render_mode=None,
        disable_env_checker=True,
    )
    try:
        # Gymnasium, gymnasium/core.py L322-L327.
        # gym-aloha, gym_aloha/env.py L40, L100-L126.
        # dm-control 1.0.34, dm_control/rl/control.py L144-L145.
        fisica = env.unwrapped._env.physics

        # gym-aloha, gym_aloha/tasks/sim.py L76-L85.
        # dm-control, dm_control/mujoco/engine.py L161 sgg. (Physics.render).
        with patch.object(fisica, "render", new=immagine_nera):
            # gym-aloha, gym_aloha/env.py L138-L157. BOX_POSE è assegnato
            # prima del reset dm-control e letto da tasks/sim.py L96-L106,
            # e dal corrispondente initialize_episode di InsertionTask.
            env.reset(seed=seme)
            ingresso = np.array(sim_aloha.BOX_POSE[0], copy=True)

            # dm-control, dm_control/mujoco/engine.py L494-L498,
            # dm_control/mujoco/wrapper/core.py L242-L244 e L494-L496.
            yield env, fisica.model.ptr, fisica.data.ptr, ingresso
    finally:
        # gym-aloha, gym_aloha/env.py L174-L175.
        env.close()


def schema_modello(suite, task, modello):
    # MuJoCo 3.3.7, include/mujoco/mujoco.h L479-L483
    # e include/mujoco/mjmodel.h L668, L707-L713.
    tipo_corpo = mujoco.mjtObj.mjOBJ_BODY
    tipo_giunto = mujoco.mjtObj.mjOBJ_JOINT
    nomi_corpi = [
        mujoco.mj_id2name(modello, tipo_corpo, i) or f"<corpo {i}>"
        for i in range(modello.nbody)
    ]

    if suite == "metaworld":
        # v3.0.0, metaworld/assets/objects/assets/xyz_base.xml L24, L204.
        esclusi = {nomi_corpi.index("base"), nomi_corpi.index("mocap")}
        indici = []
        for i in range(1, modello.nbody):
            if i in esclusi or int(modello.body_parentid[i]) in esclusi:
                esclusi.add(i)
            else:
                indici.append(i)
    else:
        # gym-aloha v0.1.5, gym_aloha/assets/bimanual_viperx_insertion.xml
        # L6-L12 e bimanual_viperx_transfer_cube.xml L6-L9.
        indici = [nomi_corpi.index(nome) for nome in ALOHA[task]]

    giunti = [
        [
            mujoco.mj_id2name(modello, tipo_giunto, j) or f"<giunto {j}>",
            int(modello.jnt_type[j]),
            int(modello.jnt_qposadr[j]),
            int(modello.jnt_dofadr[j]),
        ]
        for j in range(modello.njnt)
    ]
    schema = {
        "nq": modello.nq,
        "nv": modello.nv,
        "giunti": giunti,
        "corpi": [nomi_corpi[i] for i in indici],
    }
    return np.asarray(indici, dtype=np.intp), schema


def istantanea(modello, dati, copia, corpi):
    # MuJoCo 3.3.7, include/mujoco/mjdata.h L212-L224 e L240-L242.
    copia.qpos[:] = dati.qpos
    copia.mocap_pos[:] = dati.mocap_pos
    copia.mocap_quat[:] = dati.mocap_quat

    # MuJoCo 3.3.7, include/mujoco/mujoco.h L353-L354.
    mujoco.mj_kinematics(modello, copia)

    return {
        "qpos": dati.qpos.copy(),
        "qvel": dati.qvel.copy(),
        "pos_oggetti": copia.xpos[corpi].copy(),
        "quat_oggetti": copia.xquat[corpi].copy(),
        "tempo": float(dati.time),
    }


def sequenza_azioni(env, seme, passi):
    # MetaWorld, metaworld/sawyer_xyz_env.py L156 sgg. (action_space).
    # gym-aloha, gym_aloha/env.py L80. Entrambe le API espongono un Box.
    box = env.action_space
    if not np.all(np.isfinite(box.low) & np.isfinite(box.high)):
        raise ValueError("Limiti delle azioni non finiti")
    if np.any(box.low > 0) or np.any(box.high < 0):
        raise ValueError("L'azione zero non appartiene al Box")
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([SEME_AZIONI, seme]))
    )
    azioni = np.zeros((2 * passi, *box.shape), dtype=box.dtype)
    azioni[passi:] = rng.uniform(
        low=box.low, high=box.high, size=(passi, *box.shape)
    ).astype(box.dtype)
    return azioni


def misura_episodio(suite, task, seme, passi, banco):
    with ambiente(suite, task, seme, banco) as (env, modello, dati, ingresso):
        corpi, schema = schema_modello(suite, task, modello)
        azioni = sequenza_azioni(env, seme, passi)

        # Binding MjData, MuJoCo 3.3.7, python/mujoco/structs.cc L701-L708.
        copia = mujoco.MjData(modello)
        fotogrammi = [istantanea(modello, dati, copia, corpi)]
        ricompense, successi, termini, troncamenti = [], [], [], []

        for passo, azione in enumerate(azioni, start=1):
            # MetaWorld, metaworld/sawyer_xyz_env.py L520-L581.
            # gym-aloha, gym_aloha/env.py L159-L172.
            _, ricompensa, termine, troncato, info = env.step(azione.copy())
            if suite == "metaworld" and env._did_see_sim_exception:
                # MetaWorld, metaworld/sawyer_xyz_env.py L543-L559.
                raise RuntimeError(f"{task}, seme {seme}, passo {passo}: instabilità")
            if passo < len(azioni) and (
                troncato or (suite == "metaworld" and termine)
            ):
                raise RuntimeError(f"{task}, seme {seme}, passo {passo}: fine anticipata")

            # ALOHA espone is_success e lo usa per terminated. Il suo
            # Environment dm-control ha time_limit=inf (env.py L101-L125).
            flag = info["success" if suite == "metaworld" else "is_success"]
            if flag not in (0, 1):
                raise ValueError(f"{task}, seme {seme}: flag successo inatteso {flag!r}")

            fotogrammi.append(istantanea(modello, dati, copia, corpi))
            ricompense.append(ricompensa)
            successi.append(bool(flag))
            termini.append(bool(termine))
            troncamenti.append(bool(troncato))

        risultato = {
            nome: np.stack([fotogramma[nome] for fotogramma in fotogrammi])
            for nome in fotogrammi[0]
        }
        risultato.update(
            ingresso_reset=ingresso,
            azioni=azioni,
            reward=np.asarray(ricompense, dtype=np.float64),
            success=np.asarray(successi, dtype=np.bool_),
            terminato=np.asarray(termini, dtype=np.bool_),
            troncato=np.asarray(troncamenti, dtype=np.bool_),
        )
        if any(not np.isfinite(valori).all() for valori in risultato.values()):
            raise ValueError(f"{task}, seme {seme}: dati non finiti")
        if np.any(np.diff(risultato["tempo"]) <= 0):
            raise RuntimeError(f"{task}, seme {seme}: tempo simulato non crescente")
        return risultato, schema


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("metaworld", "aloha"))
    parser.add_argument("--semi", type=int, default=50)
    parser.add_argument("--passi", type=int, default=100)
    parser.add_argument("--uscita", required=True, type=Path)
    parser.add_argument("--task", help="Nome esatto del task, anche con prefisso gym_aloha/")
    args = parser.parse_args()
    orizzonte = 500 if args.suite == "metaworld" else 300
    if not 1 <= args.semi <= 2**32:
        parser.error("--semi deve essere positivo e usare semi uint32")
    if not 1 <= args.passi <= orizzonte // 2:
        parser.error(f"--passi deve essere fra 1 e {orizzonte // 2}")

    # MuJoCo 3.3.7, python/mujoco/gl_context.py L21-L32.
    # dm-control 1.0.34, dm_control/_render/constants.py L21-L28.
    os.environ["MUJOCO_GL"] = "disable"

    global mujoco, gym, sim_aloha
    import mujoco

    if args.suite == "metaworld":
        import metaworld

        # MetaWorld v3.0.0, metaworld/__init__.py L170-L187.
        task_disponibili = tuple(metaworld.MT1.ENV_NAMES)
        if len(task_disponibili) != 50 or len(set(task_disponibili)) != 50:
            raise RuntimeError("Il registro MT1 deve contenere 50 task distinti")
    else:
        import gymnasium as gym
        import gym_aloha  # Registra gli ID, gym_aloha/__init__.py L2-L19.
        from gym_aloha.tasks import sim as sim_aloha

        task_disponibili = tuple(ALOHA)

    task_richiesto = args.task
    if task_richiesto and args.suite == "aloha":
        task_richiesto = task_richiesto.removeprefix("gym_aloha/")
    if task_richiesto and task_richiesto not in task_disponibili:
        parser.error(f"task sconosciuto: {task_richiesto!r}")
    elenco = (task_richiesto,) if task_richiesto else task_disponibili

    pacchetti = {
        dist.metadata["Name"].lower().replace("_", "-"): dist.version
        for dist in distributions()
    }
    attesi = {"gymnasium": "1.4.0", "numpy": "2.3.5", "scipy": "1.18.1"}
    attesi.update(
        {"metaworld": "3.0.0"}
        if args.suite == "metaworld" else {"gym-aloha": "0.1.5"}
    )
    for nome, versione in attesi.items():
        if pacchetti.get(nome) != versione:
            raise RuntimeError(f"{nome}: atteso {versione}, trovato {pacchetti.get(nome)}")

    # MuJoCo 3.3.7, include/mujoco/mujoco.h L545-L546.
    versione_motore = mujoco.mj_versionString()
    coppie = {"3.3.7": "1.0.34", "3.8.1": "1.0.41"}
    if (
        versione_motore not in coppie
        or pacchetti.get("mujoco") != versione_motore
        or pacchetti.get("dm-control") != coppie[versione_motore]
    ):
        raise RuntimeError("Attesa una delle coppie MuJoCo/dm-control del piano")

    args.uscita.mkdir(parents=True, exist_ok=False)
    riassunto = {
        "formato": VERSIONE_FORMATO,
        "suite": args.suite,
        "semi": args.semi,
        "passi": args.passi,
        "python": sys.version,
        "piattaforma": platform.platform(),
        "impostazioni": {
            nome: os.environ.get(nome)
            for nome in (
                "MUJOCO_GL", "PYTHONHASHSEED", "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            )
        },
        "motore_mujoco": versione_motore,
        "pacchetti": pacchetti,
        "sha256_script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "task": {},
    }

    print(f"{args.suite} | MuJoCo {versione_motore} | {len(elenco)} task", flush=True)
    for task in elenco:
        (args.uscita / task).mkdir()
        impronta = hashlib.sha256()
        schema_task = None
        banco = None
        for seme in range(args.semi):
            if args.suite == "metaworld" and seme % 50 == 0:
                # MetaWorld v3.0.0, metaworld/__init__.py L105-L166, L177-L187.
                banco = metaworld.MT1(task, seed=SEME_MT1 + seme // 50)
                if len(banco.train_tasks) != 50:
                    raise RuntimeError(f"{task}: attese 50 varianti MT1")

            dati, schema = misura_episodio(args.suite, task, seme, args.passi, banco)
            if schema_task is None:
                schema_task = schema
            elif schema != schema_task:
                raise RuntimeError(f"{task}, seme {seme}: schema del modello variato")

            np.savez_compressed(percorso_episodio(args.uscita, task, seme), **dati)
            aggiungi_stati(impronta, seme, dati)
            print(f"{task} | seme {seme} | {seme + 1}/{args.semi}", flush=True)

        riassunto["task"][task] = {
            "schema": schema_task,
            "sha256_stati": impronta.hexdigest(),
        }

    # Il manifesto compare con il nome definitivo solo a corsa completa.
    temporaneo = args.uscita / "riassunto.tmp"
    temporaneo.write_text(
        json.dumps(riassunto, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporaneo.replace(args.uscita / "riassunto.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
