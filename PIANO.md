# Piano dell'atlante 2 (10/12/2026, prima dei dati)


### Domanda e popolazione

Misurare se le due configurazioni del lock producono lo stesso reset e la stessa traiettoria sui **medesimi ingressi**, in WSL2 Ubuntu x86_64, su una sola CPU host, con Python 3.12. B usa i numeri di versione della risoluzione macOS arm64 con le wheel Linux. La conclusione riguarda l’effetto delle configurazioni software su questa macchina.

I 50 nomi di MetaWorld provengono da `ALL_V3_ENVIRONMENTS` nel tag `v3.0.0`. L’esecuzione usa l’ordine del registro. [Registro MetaWorld 3.0.0](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/env_dict.py)

```text
assembly-v3              basketball-v3           bin-picking-v3
box-close-v3             button-press-topdown-v3 button-press-topdown-wall-v3
button-press-v3          button-press-wall-v3    coffee-button-v3
coffee-pull-v3           coffee-push-v3          dial-turn-v3
disassemble-v3           door-close-v3           door-lock-v3
door-open-v3             door-unlock-v3          hand-insert-v3
drawer-close-v3          drawer-open-v3          faucet-open-v3
faucet-close-v3          hammer-v3               handle-press-side-v3
handle-press-v3          handle-pull-side-v3     handle-pull-v3
lever-pull-v3            pick-place-wall-v3      pick-out-of-hole-v3
pick-place-v3            plate-slide-v3          plate-slide-side-v3
plate-slide-back-v3      plate-slide-back-side-v3 peg-insert-side-v3
peg-unplug-side-v3       soccer-v3               stick-push-v3
stick-pull-v3            push-v3                 push-wall-v3
push-back-v3             reach-v3                reach-wall-v3
shelf-place-v3           sweep-into-v3           sweep-v3
window-open-v3           window-close-v3
```

Gym-ALOHA usa `AlohaInsertion-v0` e `AlohaTransferCube-v0`, registrati con il prefisso `gym_aloha/`. [Registro gym-aloha 0.1.5](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/__init__.py)

### Ingressi, traiettorie e uscite

- **50 semi per task**, da `0` a `49`, per **2.600 episodi per corsa**. Si ricrea l’ambiente a ogni episodio. In MetaWorld si generano i 50 task MT1 con `seed=1000003`, si assegna al seme `i` la variante `train_tasks[i]` e si chiama `env.seed(i)` prima di `reset()`. Il sorgente v3.0.0 ignora il parametro `seed` passato a `reset()`. Per `--semi` oltre 50 si generano blocchi successivi con il seme MT1 incrementato di uno. ALOHA usa `reset(seed=i)`. Si salva il vettore d’ingresso del reset in entrambe le suite. [MT1 e generazione dei task](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/__init__.py) · [Reset MetaWorld](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/sawyer_xyz_env.py) · [Reset gym-aloha](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/env.py)
- **`K=100` passi Gym per blocco.** Dopo il reset si applicano `K` azioni con tutte le componenti a zero. Si prosegue nello stesso episodio con `K` azioni uniformi nei limiti del `Box`, generate con `PCG64(SeedSequence([73129, i]))` e convertite al dtype dell’action space. Il comparatore verifica a byte le azioni effettivamente inviate. In ALOHA un vettore zero è un comando nello spazio delle azioni del task e può muovere il robot. [Mappatura delle azioni ALOHA](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/tasks/sim.py)
- **Si registra ogni passo**, compresi reset, `K` e `2K`. Si salvano `qpos` e `qvel` completi, tempo simulato, posizioni e quaternioni nel riferimento mondo, in ordine `w,x,y,z`. Per MetaWorld si prendono i corpi fuori dal sottoalbero Sawyer `base` e dal corpo `mocap`, compresi i corpi articolati e i supporti. Per ALOHA si prendono `peg` e `socket`, oppure `box`. Le pose sono ricalcolate con `mj_kinematics` su un `MjData` separato per leggere la cinematica del `qpos` appena salvato. [Modello Sawyer](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/assets/objects/assets/xyz_base.xml) · [API MuJoCo](https://mujoco.readthedocs.io/en/3.3.7/APIreference/APIfunctions.html#mj-kinematics)
- **MetaWorld registra ricompensa v2 e `info["success"]` a ogni passo.** Si contano i cambi `0→1` e `1→0`, i semi con almeno un disaccordo e i cambi nel successo raggiunto almeno una volta e al passo finale. ALOHA registra ricompensa e flag Gym come diagnostica. Il suo flag di successo può segnalare `terminated` mentre il simulatore sottostante continua. Il protocollo prosegue fino a `2K` sullo stesso simulatore e verifica che il tempo avanzi. [Step MetaWorld](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/sawyer_xyz_env.py) · [Step gym-aloha](https://github.com/huggingface/gym-aloha/blob/v0.1.5/gym_aloha/env.py)

### Soglie fissate prima dei dati

Per ogni seme e istante, `P` è la massima distanza euclidea fra le posizioni dello stesso corpo in A e B. Per la traiettoria si prende il massimo di `P` su tutti i passi. Le conte per riga hanno denominatore **50 semi**.

- **Identico** se `qpos`, `qvel`, posizioni e quaternioni hanno gli stessi byte.
- **Colpito** se `P > 0,001 m`, cioè **più di 1 mm**.
- **Sfiorato** se almeno un byte differisce e `P ≤ 0,001 m`. Qui rientrano anche le differenze solo nel robot, nelle velocità o nell’orientazione.
- Si riportano `P` in **cm**, il massimo scarto assoluto per componente di `qpos` e `qvel` e il massimo angolo fra orientazioni, con `q` e `−q` equivalenti per l’angolo. La classe primaria del task usa l’intera traiettoria. Un task è **colpito** con almeno **5 semi colpiti su 50**, **sfiorato** con 1–4 o con sole differenze sottosoglia, **identico** con tutti i 50 semi identici. Le righe al reset, a `K` e a `2K` mostrano quando emerge la differenza.

### Ambienti e controllo nullo

| Ambiente WSL | MuJoCo | dm-control |
|---|---:|---:|
| A, versioni Linux del lock | `3.3.7` | `1.0.34` |
| B, versioni macOS del lock | `3.8.1` | `1.0.41` |

`dm-control==1.0.34` richiede `mujoco>=3.3.6`. `dm-control==1.0.41` richiede `mujoco>=3.8.1`. I due pin vanno risolti insieme in ciascun ambiente. La wheel Linux x86_64 CPython 3.12 di MuJoCo 3.8.1 è disponibile su PyPI. Per isolare la misura si installano i due ambienti Gym e le loro dipendenze. `hf-libero` imporrebbe anche in B il vincolo Linux che lo studio sta valutando. [Dipendenze dm-control 1.0.34](https://github.com/google-deepmind/dm_control/blob/1.0.34/setup.py) · [Dipendenze dm-control 1.0.41](https://github.com/google-deepmind/dm_control/blob/1.0.41/setup.py) · [Wheel MuJoCo 3.8.1](https://pypi.org/project/mujoco/3.8.1/#files)

Installazione in Bash, prima delle misure. Usare lo stesso interprete Python 3.12 per entrambi i `venv`.

```bash
uv venv --python 3.12 .venv-a
uv venv --python 3.12 .venv-b

comuni=(
  metaworld==3.0.0 gym-aloha==0.1.5 gymnasium==1.4.0
  numpy==2.3.5 scipy==1.18.1
  absl-py==2.5.1 attrs==26.1.0 certifi==2026.11.20
  charset-normalizer==3.5.3 cloudpickle==3.1.3 dm-env==2.0
  dm-tree==0.1.10 etils==1.15.0 farama-notifications==0.0.6
  fsspec==2026.9.0 glfw==2.11.0 idna==3.21
  imageio==2.38.2 imageio-ffmpeg==0.8.2 labmaze==1.0.6 lxml==6.2.1
  pillow==13.0.0 protobuf==7.36.2 psutil==7.2.2 pyopengl==3.1.10
  pyparsing==3.3.3 requests==2.34.2 setuptools==84.2.1 tqdm==4.70.1
  typing-extensions==4.16.0 urllib3==2.8.0 wrapt==1.17.3 zipp==4.1.2
)

uv pip install --python .venv-a/bin/python --only-binary :all: \
  "${comuni[@]}" mujoco==3.3.7 dm-control==1.0.34
uv pip install --python .venv-b/bin/python --only-binary :all: \
  "${comuni[@]}" mujoco==3.8.1 dm-control==1.0.41
uv pip check --python .venv-a/bin/python
uv pip check --python .venv-b/bin/python
```

Prima della raccolta, salvare il piano e i due script. Dopo una prova di avvio in cartelle separate, fare A e A2 in **processi distinti**, con stessi semi, azioni, impostazioni e pacchetti. Il controllo nullo deve restituire zero differenze, anche per ricompense e flag. Se fallisce, diagnosticare la causa prima di interpretare A/B. Una differenza fra vettori d’ingresso, azioni o schema degli stati invalida l’appaiamento. Una corsa incompleta va riportata come tale.

```bash
set -e
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for suite in metaworld aloha; do
  .venv-a/bin/python misura_atlante2.py --suite "$suite" --semi 50 --passi 100 --uscita "dati/$suite/A"
  .venv-a/bin/python misura_atlante2.py --suite "$suite" --semi 50 --passi 100 --uscita "dati/$suite/A2"
  .venv-a/bin/python confronta_atlante2.py "dati/$suite/A" "dati/$suite/A2" \
    --nullo --uscita "dati/$suite/nullo.json"
  .venv-b/bin/python misura_atlante2.py --suite "$suite" --semi 50 --passi 100 --uscita "dati/$suite/B"
  .venv-a/bin/python confronta_atlante2.py "dati/$suite/A" "dati/$suite/B" \
    --uscita "dati/$suite/confronto.json"
done
```

**Interpretazione fissata ora.** Se tutto coincide a byte, si pubblica il risultato nullo per i 2.600 episodi, l’orizzonte e le azioni misurate. Se ci sono solo differenze sottosoglia, si riportano le differenze numeriche e la conta dei semi sfiorati. Se un task è colpito, si riportano task, semi, corpi, primo passo oltre soglia e cambi di successo. Se le azioni casuali non producono successi in nessuna configurazione, si riporta anche quel denominatore. Il confronto quantifica le differenze, mentre l’attribuzione al fix box–box richiederebbe una misura aggiuntiva che isoli il cambio.

