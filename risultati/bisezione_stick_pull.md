# Version sweep: thermos in stick-pull-v3, seed 0

`bisezione_stick.py`, one Python 3.12 environment per MuJoCo version, each with metaworld 3.0.0, gymnasium 1.4.0,
numpy 2.3.5, scipy 1.18.1 and packaging 26.4. `MT1(seed=1000003)`, `train_tasks[0]`, seed 0. The value is the change
of the thermos slide joint (`obj_slidex`) after 26 zero-action steps. One seed only.

| MuJoCo | x displacement after 26 steps |
|---|---:|
| 3.3.7, 3.4.0, 3.5.0, 3.6.0 | 0.0000 m |
| 3.7.0 | 0.1875 m |
| 3.8.0, 3.8.1 | 0.2041 m |
| 3.12.0 | 0.1625 m |
| 3.15.0 | 0.1625 m (x velocity after reset 0.5254 m/s) |
| 4.1.0 | metaworld 3.0.0 does not start (ValueError: cannot broadcast (11,) into (12,)) |

The script prints `qvel` after the 26 steps, not right after reset. Right after reset, on 3.8.1, the thermos x
velocity is 0.6793 m/s.
