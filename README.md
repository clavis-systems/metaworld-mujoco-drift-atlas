# MetaWorld and ALOHA on two MuJoCo versions

*Emanuele Rizzan ([clavis-systems](https://github.com/clavis-systems)), December 2026.*

LeRobot's lock (after [#5689](https://github.com/huggingface/lerobot/pull/5689)) installs MuJoCo 3.3.7 with
`metaworld==3.0.0` on Linux and 3.8.1 on macOS and Windows, and `docker/Dockerfile.sim` pins 3.15.0 for MetaWorld. I wanted to
know if MetaWorld and gym-aloha behave the same with these versions when the task, the seed and the actions are the
same. This follows my [LIBERO drift atlas](https://github.com/clavis-systems/libero-mujoco-drift-atlas), which did the
same for LIBERO.

**Short answer.** In two MetaWorld tasks, `stick-pull-v3` and `stick-push-v3`, the thermos does not move after reset
with 3.3.7, and it is already sliding after reset with 3.8.1 and 3.15.0, in every episode I ran, also with LeRobot's own reset sequence. The cause: during reset the hand hits the thermos (only from MuJoCo 3.7.0 on, among the
versions I tried), and a reset bug in MetaWorld ([#584](https://github.com/Farama-Foundation/Metaworld/pull/584)) does not clear its
x velocity. With MetaWorld's scripted expert policies the
success counts do not change, but in stick-push the policy succeeds earlier. In the other tasks the objects either
do not move differently at all or differ by up to 7.9 cm (drawer-close), and no success count changes significantly.

Everything ran on one Linux machine (WSL2, CPU, rendering off). I did not run on a real Mac, on Windows or inside the
Docker image.

## Setup

| Configuration | Platform in the lock | MuJoCo | dm-control |
|---|---|---:|---:|
| A | Linux | 3.3.7 | 1.0.34 |
| B | macOS and Windows | 3.8.1 | 1.0.41 |

Both use MetaWorld 3.0.0, gym-aloha 0.1.5, Gymnasium 1.4.0, NumPy 2.3.5, SciPy 1.18.1 and Python 3.12.15 (full lists in
`pip_freeze_A.txt` and `pip_freeze_B.txt`). B is the macOS and Windows version installed on Linux.

The rules, the thresholds and the controls were written before the data, in `PIANO.md` (in Italian). The protocol for
the expert policies was added after the first run and before running them: `AGGIUNTA_POLITICHE.md`.

## 1. Zero actions, then random actions

All 50 MetaWorld tasks and both ALOHA tasks, 50 seeds each, 100 steps with zero actions and then 100 steps with the
same seeded random actions in A and B (2,600 episodes per configuration). In MetaWorld I used
`MT1(task, seed=1000003)` with seed `i` and `train_tasks[i]`; in ALOHA `reset(seed=i)`.

- **Null control.** A run twice (A and A2): 2,600 of 2,600 episodes identical to the bit.
- **A against B:** 0 of 2,600 identical. In MetaWorld the Sawyer arm is already different at reset. In ALOHA the reset
  is identical and the difference starts later.
- **stick-pull and stick-push:** in all 50 seeds the thermos slides about 20 cm by itself in B and stays still in A.
- **Other 48 MetaWorld tasks** (largest distance between the object paths in A and B): in 18 tasks the objects follow
  the same path (17 to the bit, drawer-open within 1e-13 cm) and only the arm differs; 10 tasks stay under 1 mm (peg-insert-side 0.9 mm), 3 between 1 and 2 mm,
  9 between 2 and 7 mm. Eight tasks go over 1 cm: drawer-close 7.9 cm, box-close 4.1 cm, disassemble 3.2 cm,
  handle-press 1.9 cm, shelf-place 1.4 cm, hand-insert 1.4 cm, handle-press-side 1.1 cm, bin-picking 1.1 cm.
- **ALOHA with random actions:** the paths drift apart by up to about 36 m (objects get thrown). I don't read anything
  into this.
- **Independent recalculation:** a second script with different code (`ricalcolo_indipendente.py`) gets the same
  values on all 52 tasks.

Files: `risultati/confronto_metaworld.json`, `risultati/confronto_aloha.json`, `risultati/nullo_*.json`,
`risultati/riassunto_*.json`, `risultati/ricalcolo_*.json`.

## 2. Why the thermos slides

I kept MetaWorld 3.0.0 fixed and changed only MuJoCo, on stick-pull with seed 0 (`risultati/bisezione_stick_pull.md`):

| MuJoCo | Thermos x displacement after 26 zero-action steps |
|---|---:|
| 3.3.7, 3.4.0, 3.5.0, 3.6.0 | 0.0000 m |
| 3.7.0 | 0.1875 m |
| 3.8.0, 3.8.1 | 0.2041 m |
| 3.12.0, 3.15.0 | 0.1625 m |
| 4.1.0 | reset fails (shape mismatch) |

What I found, step by step:

1. **The hand hits the thermos during reset.** On 3.8.1 (stick-pull, seed 0) the hand touches the thermos in
   sub-steps 37 to 50 of both `_reset_hand` calls. The thermos is pushed to -6.3 m/s, reaches the joint limit, bounces
   and ends the reset at +0.679 m/s. On 3.3.7 there is no contact. Files: `risultati/diagnosi_stick_pull_A.tsv`,
   `risultati/diagnosi_stick_pull_B.tsv`.
2. **The velocity stays because of #584.** `_set_obj_xyz` puts the thermos back in place but clears `qvel[16:18]`
   instead of `qvel[15:17]`, so the x velocity is not cleared.
3. **What changed in 3.7.0.** MuJoCo 3.7.0 added a `Jdot * qvel` term to weld and connect constraints
   ([google-deepmind/mujoco@412cee20](https://github.com/google-deepmind/mujoco/commit/412cee20)). If I remove only
   this term from the mocap weld during reset, and run the normal engine after, the thermos stays still on 3.7.0,
   3.8.0, 3.8.1, 3.12.0 and 3.15.0, in 50 of 50 seeds for both tasks. 3.3.7 and 3.6.0 stay still with and without
   the term. File: `risultati/prova_jdot_50.jsonl`.

Two limits. The 50 seeds are not 50 independent cases: the thermos always starts at x = 0.20 and the hand reset does
not depend on the seed, so the push is the same every time. And I did not build MuJoCo at that commit and at its
parent, so the exact commit is still a guess; what I tested is the term inside released builds.

## 3. With LeRobot's reset sequence

I repeated the reset sequence of LeRobot's
[MetaWorld integration](https://github.com/huggingface/lerobot/blob/main/src/lerobot/sim/integrations/metaworld.py)
(`MT1(seed=42)`, `train_tasks[0]`, `seeded_rand_vec=True`, eval seeds 1000-1049), then 500 zero-action steps. I did
this with `reset_lerobot.py`, without installing LeRobot. Null control: 3.3.7 twice, 100 of 100 episodes identical.

| MuJoCo | Episodes with x velocity at reset, per task | x velocity at reset (m/s) | x displacement after 10 / 50 / 500 steps (mm) |
|---|---:|---:|---:|
| 3.3.7 (lock, Linux) | 0/50 | 0 | 0 / 0 / 0 |
| 3.8.1 (lock, macOS and Windows) | 50/50 | +0.679 | 83 / 182 / -8 |
| 3.15.0 (Dockerfile pin) | 50/50 | +0.525 | 64 / 193 / 63 |

The results are the same for stick-pull and stick-push. The stick changes with the seed (50 different poses); the
thermos start does not. 3.15.0 is a Python environment on WSL2 with the version from the Dockerfile, not the Docker image.
Files: `risultati/reset_lerobot_confronto.md`, `risultati/reset_lerobot_nullo.md`, `risultati/reset_lerobot_riassunto_*.json`.

## 4. Scripted expert policies

MetaWorld's built-in policies, a new policy for each episode, the same 50 start conditions per task in A and B, 500
steps. An episode is a success if `info["success"]` is true at least once.

| | Result |
|---|---|
| A against A2 (null control) | 2,500 of 2,500 episodes identical |
| Total successes, A and B | 2,469 and 2,468 of 2,500 |
| Tasks with the same number of successes | 45 of 50 |
| Largest changes | peg-insert-side 45 to 40, shelf-place 46 to 50 (exact McNemar p = 0.125 each, 1 after Holm) |
| Tasks significant after Holm correction | 0 of 50 |
| stick-pull, A and B | 48 and 48 |
| stick-push, A and B | 50 and 50 |

In stick-push B succeeds earlier in all 50 seeds, by a median of 42 steps, and the thermos is within 12 cm of the goal
in the first 30 steps in 50 of 50 episodes in B and 0 of 50 in A. My guess is that the sliding thermos goes toward the
goal and the policy has less to do, but I did not measure this. In stick-pull B succeeds earlier in 46 of 48 seeds
(median 3 steps). Note that this run uses MetaWorld's own task setup, not LeRobot's reset, and compares only 3.3.7 and
3.8.1. With 50 seeds per task, a change of a few successes is only a hint. With the policies the object paths in A and
B drift further apart than with fixed actions (up to 63 cm in peg-unplug-side), because each policy reacts to what
its own simulator shows.

Files: `risultati/politiche_tabella.tsv`, `risultati/politiche_confronto_ridotto.json`, `risultati/politiche_riassunto_*.json`.

## What I did not do

- No real Mac, Windows or Docker run. The lock tells which version gets installed, not how the physics runs on
  another system.
- No trained policies. The expert policies follow the thermos; a learned policy might not.
- The version sweep and the contact trace are on one seed; the cause test repeats the same reset.
- MuJoCo 3.9 to 3.11 and 3.13 to 3.14 are not measured. 4.1.0 does not run with MetaWorld 3.0.0.

## Related work I found

- [MetaWorld #584](https://github.com/Farama-Foundation/Metaworld/pull/584) (July 2026, open): the thermos velocity
  after reset and the `qvel` fix. It does not compare MuJoCo versions.
- [MetaWorld #571](https://github.com/Farama-Foundation/Metaworld/issues/571): stick-push among tasks where the expert
  policies fail; a maintainer suspects MuJoCo.
- [MetaWorld #578](https://github.com/Farama-Foundation/Metaworld/pull/578): peg-insert-side changes with the MuJoCo
  version (box-box collisions).
- [MetaWorld v3.1.1](https://github.com/Farama-Foundation/Metaworld/releases/tag/v3.1.1) pins MuJoCo 3.3.0.
- [LeRobot #4465](https://github.com/huggingface/lerobot/pull/4465) already noted that the lock picks 3.3.7 on Linux
  and 3.8.1 on macOS and Windows.

I did not find written down: that 3.7.0 is the first version with the sliding among those tested, the test that removes the `Jdot` term during
reset, or the measurement with LeRobot's reset on 3.3.7, 3.8.1 and 3.15.0 (search of 10 December 2026). Search is
never complete.

## How to reproduce it

On Linux or WSL2 with Python 3.12, from this folder:

    for v in A B; do
      python3.12 -m venv "venv-$v"
      "venv-$v/bin/python" -m pip install -r "pip_freeze_$v.txt"
    done
    export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

Zero and random actions, with the null control:

    for suite in metaworld aloha; do
      for run in A A2 B; do
        envdir="venv-$run"; [ "$run" = A2 ] && envdir=venv-A
        "$envdir/bin/python" misura_atlante2.py --suite "$suite" \
          --semi 50 --passi 100 --uscita "dati/$suite/$run"
      done
      venv-A/bin/python confronta_atlante2.py "dati/$suite/A" "dati/$suite/A2" \
        --nullo --uscita "dati/$suite/nullo.json"
      venv-A/bin/python confronta_atlante2.py "dati/$suite/A" "dati/$suite/B" \
        --uscita "dati/$suite/confronto.json"
      venv-A/bin/python ricalcolo_indipendente.py "dati/$suite/A" "dati/$suite/B" \
        --uscita "dati/$suite/ricalcolo_indipendente.json"
    done

Expert policies:

    venv-A/bin/python politiche_atlante2.py --uscita dati_politiche/A
    venv-A/bin/python politiche_atlante2.py --uscita dati_politiche/A2
    venv-B/bin/python politiche_atlante2.py --uscita dati_politiche/B
    venv-A/bin/python confronta_politiche.py \
      dati_politiche/A dati_politiche/A2 dati_politiche/B \
      --uscita dati_politiche/confronto.json

LeRobot's reset sequence (the third environment has MuJoCo 3.15.0 and the same other versions):

    python3.12 -m venv venv-3.15.0
    venv-3.15.0/bin/python -m pip install mujoco==3.15.0 metaworld==3.0.0 \
      gymnasium==1.4.0 numpy==2.3.5 scipy==1.18.1 packaging==26.4
    venv-A/bin/python reset_lerobot.py --batch-size 1 --uscita dati_lerobot/3.3.7
    venv-A/bin/python reset_lerobot.py --batch-size 1 --uscita dati_lerobot/3.3.7-bis
    venv-B/bin/python reset_lerobot.py --batch-size 1 --uscita dati_lerobot/3.8.1
    venv-3.15.0/bin/python reset_lerobot.py --batch-size 1 --uscita dati_lerobot/3.15.0
    venv-A/bin/python confronta_reset_lerobot.py \
      dati_lerobot/3.3.7 dati_lerobot/3.3.7-bis --coppia 1 2 > reset_lerobot_nullo.md
    venv-A/bin/python confronta_reset_lerobot.py \
      dati_lerobot/3.3.7 dati_lerobot/3.8.1 dati_lerobot/3.15.0 --coppia 1 3 > reset_lerobot_confronto.md

For the version sweep, make one environment per MuJoCo version with the same other packages and run
`bisezione_stick.py` in each. `prova_jdot_50.py` compares the normal reset with the reset without the `Jdot` term, and
`diagnosi_stick.py --task stick-pull-v3 --seme 0 --prova originale` traces the contacts during reset.

The raw files (about 490 MB) are not in this repository; the commands above write them again.

## Files

The notes and the code comments are in Italian, because that is how I work.

| File | What it is |
|---|---|
| `PIANO.md` | plan, thresholds and controls, written before the data |
| `AGGIUNTA_POLITICHE.md` | protocol for the expert policies |
| `misura_atlante2.py`, `confronta_atlante2.py`, `ricalcolo_indipendente.py` | zero and random actions: measurement, comparison, independent recalculation |
| `politiche_atlante2.py`, `confronta_politiche.py` | expert policies |
| `reset_lerobot.py`, `confronta_reset_lerobot.py` | LeRobot's reset sequence |
| `bisezione_stick.py`, `prova_jdot_50.py`, `diagnosi_stick.py` | version sweep, `Jdot` test, contact trace |
| `pip_freeze_A.txt`, `pip_freeze_B.txt` | exact package versions |
| `risultati/` | the summaries and tables used above; `politiche_confronto_ridotto.json` is the expert-policy comparison reduced to the per-task fields |
| `LICENSE` | Apache-2.0 |

License: Apache-2.0.
