# 10/12: velocità del thermos dopo il reset di stick-pull-v3 (seme 0), per bisecare la versione di MuJoCo.
import os; os.environ["MUJOCO_GL"]="disable"
import metaworld, mujoco, numpy as np
b=metaworld.MT1("stick-pull-v3", seed=1_000_003)
env=b.train_classes["stick-pull-v3"](render_mode=None, reward_function_version="v2")
env.seed(0); env.set_task(b.train_tasks[0]); env.reset()
x0=env.data.qpos[16]
for _ in range(26): env.step(np.zeros(4,dtype=np.float32))
print(mujoco.__version__, "qvel thermos dopo 26 passi %.4f"%env.data.qvel[15], "x dopo 26 passi %.4f (da %.4f)"%(env.data.qpos[16],x0))
