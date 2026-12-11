#!/usr/bin/env python3
"""Traccia obj_slidex e obj_slidey durante il vero reset di MetaWorld."""

import argparse
import os
from unittest.mock import patch

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("stick-pull-v3", "stick-push-v3"),
                        default="stick-pull-v3")
    parser.add_argument("--seme", type=int, default=0, choices=range(50), metavar="0..49")
    parser.add_argument("--prova", choices=("originale", "senza-contatti", "senza-limiti",
                        "senza-warmstart", "senza-multiccd", "azzera-vx"), default="originale")
    parser.add_argument("--a-blocchi", action="store_true", help="Una riga ogni frame_skip")
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = "disable"

    import metaworld
    import mujoco as mj

    banco = metaworld.MT1(args.task, seed=1_000_003)
    env = banco.train_classes[args.task](render_mode=None, reward_function_version="v2")
    try:
        env.seed(args.seme)
        env.set_task(banco.train_tasks[args.seme])
        m, d = env.model, env.data
        jx, jy = (m.joint(f"obj_slide{asse}").id for asse in "xy")
        giunti = [jx, jy]
        px, py = map(int, m.jnt_qposadr[giunti])
        vx, vy = map(int, m.jnt_dofadr[giunti])
        corpo = int(m.jnt_bodyid[jx])

        flag = {
            "senza-contatti": mj.mjtDisableBit.mjDSBL_CONTACT,
            "senza-warmstart": mj.mjtDisableBit.mjDSBL_WARMSTART,
        }.get(args.prova)
        if flag is not None:
            m.opt.disableflags |= int(flag)
        if args.prova == "senza-limiti":
            m.jnt_limited[giunti] = 0
        if args.prova == "senza-multiccd":
            if hasattr(mj.mjtDisableBit, "mjDSBL_MULTICCD"):
                m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_MULTICCD)
            else:
                m.opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_MULTICCD)

        print(f"# {args.task}, seme {args.seme}, MuJoCo {mj.mj_versionString()}, {args.prova}")
        print(f"# qpos x/y={px}/{py}; qvel x/y={vx}/{vy}; range={m.jnt_range[giunti]}; "
              f"solver={m.opt.solver}; enable={m.opt.enableflags}; disable={m.opt.disableflags}")
        print("fase\tpasso\tt\tqx\tqy\tvx\tvy\tforza_vincoli_x\tforza_libera_x\t"
              "warmstart_x\tlimiti\tcontatti_thermos")

        def geom(id_):
            return f"{m.body(int(m.geom_bodyid[id_])).name}/{m.geom(id_).name or id_}"

        def riga(fase, passo=0):
            contatti = []
            for i in range(d.ncon):
                c = d.contact[i]
                g1, g2 = int(c.geom1), int(c.geom2)
                if min(g1, g2) >= 0 and corpo in m.geom_bodyid[[g1, g2]]:
                    contatti.append(f"{geom(g1)}:{geom(g2)}:{c.dist:+.6g}@{c.efc_address}")
            limite = d.efc_type[:d.nefc] == int(mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
            ids = d.efc_id[:d.nefc][limite]
            limiti = ",".join(asse for asse, j in zip("xy", giunti) if j in ids) or "-"
            numeri = (d.time, d.qpos[px], d.qpos[py], d.qvel[vx], d.qvel[vy],
                      d.qfrc_constraint[vx], d.qfrc_smooth[vx], d.qacc_warmstart[vx])
            print(f"{fase}\t{passo}\t" + "\t".join(f"{n:+.12g}" for n in numeri)
                  + f"\t{limiti}\t{'|'.join(contatti) or '-'}")

        reset_hand, set_obj = env._reset_hand, env._set_obj_xyz
        reset_data, step = mj.mj_resetData, mj.mj_step
        passata = 0
        passo = 0

        def reset_tracciato(model, data):
            reset_data(model, data)
            riga("mj_resetData")

        def step_tracciato(model, data, nstep=1):
            nonlocal passo
            if args.a_blocchi:
                step(model, data, nstep=nstep)
                passo += nstep
                riga(f"mano_{passata}", passo)
                return
            for _ in range(nstep):
                step(model, data)
                passo += 1
                riga(f"mano_{passata}", passo)

        def mano_tracciata(*a, **kw):
            nonlocal passata, passo
            passata += 1
            passo = 0
            riga(f"prima_mano_{passata}")
            with patch.object(mj, "mj_step", new=step_tracciato):
                return reset_hand(*a, **kw)

        def oggetto_tracciato(pos):
            riga(f"prima_set_obj_{passata}", passo)
            if args.prova == "azzera-vx":
                d.qvel[vx] = 0.0
            set_obj(pos)
            riga(f"dopo_set_obj_{passata}", passo)

        with (patch.object(env, "_reset_hand", new=mano_tracciata),
              patch.object(env, "_set_obj_xyz", new=oggetto_tracciato),
              patch.object(mj, "mj_resetData", new=reset_tracciato)):
            env.reset()
        riga("dopo_reset")
        for i in range(1, 31):
            env.step(np.zeros(env.action_space.shape, dtype=env.action_space.dtype))
            riga("azione_zero", i)
    finally:
        env.close()


if __name__ == "__main__":
    main()
