# Atlante 2 — Politiche esperte di MetaWorld

Aggiunta del 10 dicembre 2026, fissata dopo la corsa con azioni nulle e
casuali e prima di osservare gli esiti delle politiche esperte.

## Domanda e protocollo

Il tasso di successo delle politiche esperte di MetaWorld 3.0.0 cambia
fra A (MuJoCo 3.3.7, dm-control 1.0.34) e B (MuJoCo 3.8.1, dm-control
1.0.41), sulla stessa macchina WSL e sulle stesse condizioni iniziali?

- 50 task nell'ordine di `MT1.ENV_NAMES`, inclusi stick-pull e
  stick-push. Per ogni task si genera `MT1(task, seed=1000003)`.
  Per il seme `i`, da 0 a 49, si crea un nuovo ambiente, si chiama
  `env.seed(i)`, si assegna `train_tasks[i]` e si chiama `env.reset()`.
- Una nuova istanza della politica per episodio. Le classi vengono
  da `ENV_POLICY_MAP` nel tag `v3.0.0`. Per esempio,
  `peg-insert-side-v3` usa `SawyerPegInsertionSideV3Policy`.
  Si passa direttamente `policy.get_action(obs)` a `env.step`,
  senza rumore aggiunto e con le saturazioni native dell'ambiente.
  Ogni politica riceve le osservazioni del proprio ambiente.
- Si eseguono 500 passi Gym per episodio, anche dopo il primo
  successo. Il reset è il fotogramma 0. L'esito primario è almeno
  un `info["success"]` vero nei passi 1–500. Si registra il primo
  passo di successo, oppure `null`. Un episodio instabile o con
  fine anticipata invalida la corsa fino a diagnosi.
- Si salvano le posizioni nel riferimento mondo degli stessi corpi
  del PIANO, dal reset al passo 500. Il confronto usa, per ogni
  coppia e istante, la massima distanza euclidea fra le posizioni
  del medesimo corpo. Si riportano la mediana e il massimo sui
  semi a ogni passo, in cm, e il massimo complessivo. Questa
  distanza include le differenze nelle azioni generate in risposta
  alle osservazioni. I primi passi di successo si confrontano
  sulle coppie riuscite in entrambi gli ambienti, con conteggi B
  prima, pari e B dopo, e mediana di B meno A.

[Mappa delle politiche v3.0.0](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/policies/__init__.py#L75-L128)
[API delle politiche](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/policies/policy.py)
[Reset, azioni e orizzonte di MetaWorld](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/sawyer_xyz_env.py)

## Soglie e lettura dei risultati

Per ogni task si riportano i successi A e B su 50, i successi solo in
A, quelli solo in B e il delta B meno A in punti percentuali.

- Il task è **cambiato** su questo banco se la differenza in valore
  assoluto è almeno **3 successi su 50**, cioè **6 punti
  percentuali**. È una soglia descrittiva fissata in anticipo.
  Esplicita la dimensione dello scarto e si applica ai 50 reset
  effettivamente provati.
- Si calcola anche il test esatto bilaterale di McNemar. Sulle
  sole coppie discordanti si usa una binomiale con probabilità
  1/2, raddoppiando la coda minore e limitando il risultato a 1.
  Si riportano `p_esatto` e `p_holm` per la famiglia dei 50 task.
  Si parla di evidenza statistica dopo correzione con
  `p_holm < 0,05`. Tre successi tutti da un lato danno già
  `p_esatto = 0,25`, perciò l'etichetta descrittiva e il test
  rispondono a domande diverse.
- Se il delta supera la soglia e il test corretto la conferma, si
  riportano effetto, direzione e risultato del test. Se supera la
  soglia senza conferma del test, si riporta lo scarto osservato e
  il valore p. Per uno scarto di uno o due successi si riportano
  conte e direzione.
- Con delta zero e coppie discordanti, si dirà che i totali sono
  uguali e alcuni semi cambiano esito. Se tutte le coppie
  concordano, si dirà che il successo coincide sui 50 reset
  osservati. Tempi e traiettorie possono comunque variare. Se
  entrambe le configurazioni fanno 0/50 o 50/50, si esplicita il
  limite della misura per vedere cali o miglioramenti.
- A e A2 sono processi distinti. Si confrontano per seme le
  impronte a byte di ingresso, `qpos`, `qvel`, pose, tempo,
  osservazioni, azioni, ricompense e flag, oltre alle posizioni
  salvate. Se il controllo fallisce, oppure gli ingressi A/B
  differiscono, il confronto si ferma. Una prova `--task` resta
  parziale e il rapporto omette la correzione di Holm.

## Previsioni per stick-push e stick-pull

**Stick-push:** prevedo più successi in B. Il traguardo ha
x circa 0,40 m, mentre il thermos parte a x = 0,20 m e in B
raggiunge da solo la zona di x = 0,40 m. Questo avvantaggia il
criterio di distanza. Il flag richiede anche la presa e il
sollevamento del bastone. Se entrambi fanno 50/50, la previsione
secondaria è una mediana del primo successo più bassa in B
fra le coppie riuscite in entrambi.

**Stick-pull:** prevedo B uguale o peggiore di A. La deriva lungo
+x riduce lo scarto in x, ma il target ha y fra 0,45 e 0,55 m e
z circa 0,02 m. A y = 0,60 m e z = 0,132 m, anche con x perfetta,
la distanza minima è circa 0,123 m, oltre la soglia di 0,12 m.
Il flag richiede anche che il bastone risulti inserito nella
maniglia. Il movimento spontaneo può inoltre spostare la maniglia
prima che la politica riesca a ingaggiarla.

Come diagnostica, per entrambi i task si registra nei primi 30
passi la distanza minima dal target del punto usato nel criterio
di successo e il primo ingresso entro 12 cm. Un anticipo
geometrico in B con più successi sarebbe coerente con l'ipotesi.
L'attribuzione dell'effetto alla velocità richiederebbe ripetere
gli episodi in B a parità di politica e azzerando solo `obj_slidex`
durante il reset.

[Successo di stick-push](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/envs/sawyer_stick_push_v3.py#L22-L94)
[Successo di stick-pull](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/envs/sawyer_stick_pull_v3.py#L22-L98)
[Posizione della maniglia](https://github.com/Farama-Foundation/Metaworld/blob/v3.0.0/metaworld/assets/objects/assets/thermos.xml#L13-L17)

## Esecuzione in WSL

Dalla cartella con gli script, con il lock previsto dal progetto:

    export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    venv-A/bin/python politiche_atlante2.py --uscita dati_politiche/A
    venv-A/bin/python politiche_atlante2.py --uscita dati_politiche/A2
    venv-B/bin/python politiche_atlante2.py --uscita dati_politiche/B
    venv-A/bin/python confronta_politiche.py dati_politiche/A dati_politiche/A2 dati_politiche/B --uscita dati_politiche/confronto.json

Il ricalcolo indipendente opera sui dati della corsa principale:

    for suite in metaworld aloha; do
      venv-A/bin/python ricalcolo_indipendente.py "dati/$suite/A" "dati/$suite/B" \
        --uscita "dati/$suite/ricalcolo_indipendente.json"
    done

Nel ricalcolo, `zero_K` indica il fotogramma K, `casuale_K` il
fotogramma 2K e `traiettoria` l'intervallo inclusivo da 0 a 2K.
I cambi `0_a_1` e `1_a_0` confrontano A con B allo stesso passo.
Si riportano inoltre i semi con almeno un disaccordo, i cambi
nel successo raggiunto almeno una volta e quelli al passo finale.
