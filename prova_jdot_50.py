# 10/12/2026: prova del termine Jdot su 50 semi (protocollo dell'atlante: MT1 seed 1000003, env.seed(i),
# train_tasks[i]) e sui due task. Modi: normale (mj_step) e off (mj_step1 + efc_aref senza Jdot*qvel + mj_step2,
# solo durante reset()). Stampa una riga JSON per versione.
import os, sys, json; os.environ["MUJOCO_GL"]="disable"
import mujoco as mj, numpy as np, metaworld
originale=mj.mj_step
def fai_passo(modo):
    def passo(model, data, nstep=1):
        for _ in range(nstep):
            mj.mj_step1(model, data)
            n=int(data.ne)
            if modo=="off" and n:
                k,b,imp,_=data.efc_KBIP.reshape(data.nefc,4)[:n].T
                data.efc_aref[:n]=-b*data.efc_vel[:n]-k*imp*(data.efc_pos[:n]-data.efc_margin[:n])
            mj.mj_step2(model, data)
    return passo
out={"mujoco":mj.__version__}
for task in ("stick-pull-v3","stick-push-v3"):
    b=metaworld.MT1(task, seed=1_000_003)
    for modo in ("normale","off"):
        vx=[]; dx=[]
        for i in range(50):
            env=b.train_classes[task](render_mode=None, reward_function_version="v2")
            env.seed(i); env.set_task(b.train_tasks[i])
            if modo=="off": mj.mj_step=fai_passo("off")
            try: env.reset()
            finally: mj.mj_step=originale
            v=float(env.data.qvel[15]); x0=float(env.data.qpos[16])
            for _ in range(26): env.step(np.zeros(4,dtype=np.float32))
            vx.append(v); dx.append(float(env.data.qpos[16])-x0); env.close()
        vx=np.array(vx); dx=np.array(dx)
        out[f"{task}|{modo}"]={"semi_vx_non_zero":int((abs(vx)>1e-6).sum()),"semi_dx_oltre_1mm":int((abs(dx)>1e-3).sum()),
            "vx_min":float(vx.min()),"vx_max":float(vx.max()),"dx_min_m":float(dx.min()),"dx_max_m":float(dx.max())}
print(json.dumps(out))
