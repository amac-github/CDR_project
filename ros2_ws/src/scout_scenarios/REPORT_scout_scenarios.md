<!--
Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
No license is granted for use, copying, modification, or distribution without prior written permission.
-->

# REPORT scout_scenarios

## 1. Obiettivo del pacchetto

Il pacchetto `scout_scenarios` ha un ruolo molto preciso nel progetto:
trasformare una descrizione di scenario in YAML in una **reference trajectory**
o in un **reference profile** che possa essere usato poi dai bridge di modello e
dai controllori.

In altre parole, questo pacchetto risponde alla domanda:

> dato uno scenario nominale di tracking, path-following, postura o
> identificazione, quali segnali di riferimento devono essere generati in ogni
> istante di tempo?

Il pacchetto non contiene dinamica del rover "vera" nel senso del plant
principale, ma contiene:

- geometria delle traiettorie;
- leggi temporali di avanzamento lungo la traiettoria;
- integrazione leggera di stati sintetici per gli scenari di identificazione;


---

## 2. Posizione del pacchetto nel progetto

`scout_scenarios` si colloca tra:

- i file YAML di scenario, che descrivono cosa si vuole far fare al rover;
- i bridge/modelli (`scout_model_trojnacki`, `scout_model_caracciolo`), che
  sanno trasformare un riferimento astratto in uno specifico `ReferenceSample`;
- i controllori (`scout_controllers`), che usano quel riferimento per calcolare
  le azioni di controllo.

Il flusso logico e':

1. il file YAML definisce `name`, `type`, `duration`, `params`;
2. `TrajectoryGenerator.from_yaml(...)` costruisce una `ScenarioConfig`;
3. `sample(t, ...)` genera il riferimento al tempo `t`;
4. il modello/bridge converte il riferimento in una forma coerente con il ramo
   Trojnacki o Caracciolo;
5. il controllore usa `z`, `z_dot`, `z_ddot`, `z_dddot`, riferimenti body o
   wheel reference a seconda del caso.

---

## 3. Architettura del pacchetto

Il pacchetto e' molto compatto. I blocchi principali sono:

- `config/*.yaml`
  raccolta degli scenari pronti all'uso;
- `trajectory_generator_common.py`
  implementazione generica della maggior parte degli scenari;
- `trajectory_generator_caracciolo.py`
  estensioni Caracciolo, soprattutto per gli scenari di identificazione che si
  appoggiano al modello ridotto;
- `trajectory_generator_trojnacki.py`
  alias Trojnacki sopra al generatore comune;

---

## 4. `ScenarioConfig`

Il tipo di base del pacchetto e':

```python
ScenarioConfig(name, type, duration, params)
```

dove:

- `name` e' il nome dello scenario;
- `type` decide quale ramo logico del generatore usare;
- `duration` e' la durata nominale in secondi;
- `params` e' il dizionario dei parametri specifici dello scenario.

Il file YAML deve avere la forma:

```yaml
name: ...
type: ...
duration: ...
params:
  ...
```

Il metodo `from_yaml(...)` valida:

- presenza delle chiavi obbligatorie;
- top-level come mapping YAML;
- `params` come mapping.

---

## 5. Modi di riferimento: `body`, `path`, `wheel`

Uno dei punti piu' importanti del pacchetto e' che non tutti i riferimenti
hanno lo stesso significato.

### 5.1 `reference_mode = body`

Il generatore restituisce direttamente una posa e una catena cinematica body:

- posizione `x, y`;
- heading `yaw`;
- velocita' longitudinale `v_x`;
- yaw rate `omega_z`;
- accelerazione longitudinale `a_x`;
- yaw acceleration `alpha_z`.

Questo modo e' naturale per:

- `straight`
- `straight_accel_decel`
- `in_place_turn`
- `circle`
- `figure8`
- scenari di identificazione Trojnacki e Caracciolo

### 5.2 `reference_mode = path`

Qui il riferimento non dice "segui esattamente questo stato nel tempo", ma
"segui questa geometria di percorso". Oltre alla catena dell'output vengono
inseriti in `path_data`:

- `progress`
- `progress_rate`
- `progress_accel`
- `progress_jerk`

Questo modo e' naturale per:

- `track_circle`
- `track_figure8`


### 5.3 `reference_mode = wheel`

Qui il riferimento e' ruota-per-ruota:

- `wheel_theta`
- `wheel_omega`
- `wheel_alpha`

ed e' usato per gli scenari `wheel_bench`, dove si vuole pilotare o testare
direttamente il sottosistema di ruota/drive senza passare dal moto planare del
rover: questo riguarda il ramo Trojnacki del progetto. 

---

## 6. Geometria delle traiettorie parametriche

Il cuore matematico del pacchetto sta nella costruzione di traiettorie
parametriche e delle loro derivate.

### 6.1 Cerchio

Per il cerchio il generatore usa una variabile di progresso scalare `s` e la
geometria:

$$
\theta_c = \phi + d\,s
$$

$$
x(s) = c_x + R \cos(\theta_c), \qquad
y(s) = c_y + R \sin(\theta_c)
$$

dove:

- `R = radius`
- `d = direction`
- `c_x, c_y` sono le coordinate del centro
- `phi = phase`

Il generatore calcola anche:

$$
\frac{dx}{ds},\ \frac{dy}{ds},\ \frac{d^2x}{ds^2},\ \frac{d^2y}{ds^2},\
\frac{d^3x}{ds^3},\ \frac{d^3y}{ds^3}
$$

per poter ricostruire non solo la posizione ma anche la catena dell'output
fino al jerk.

### 6.2 Figura a 8

Per la figura a 8 la geometria usata e':

$$
x(s) = x_0 + a \sin s
$$

$$
y(s) = y_0 + \frac{b}{2} \sin(2s)
$$

dove:

- `a` controlla l'ampiezza orizzontale;
- `b` controlla l'ampiezza verticale;
- `x0, y0` traslano la curva nel piano.

Anche qui il generatore calcola derivate prima, seconda e terza rispetto a
`s`.

### 6.3 Da geometria a cinematica: `z`, `z_dot`, `z_ddot`, `z_dddot`

Se una curva e' scritta come `z(s)` e `s = s(t)`, allora per la regola della
catena:

$$
\dot{z} = z_s \dot{s}
$$

$$
\ddot{z} = z_{ss}\dot{s}^2 + z_s \ddot{s}
$$

$$
\dddot{z} = z_{sss}\dot{s}^3 + 3 z_{ss}\dot{s}\ddot{s} + z_s \dddot{s}
$$

Queste sono esattamente le formule implementate in
`_compose_path_kinematics(...)`.

Il package usa queste quantità per costruire:

- la catena dell'output planare;
- la yaw implicita dal vettore tangente;
- `v_x`, `omega_z`, `a_x`, `alpha_z`;

---

## 7. Leggi temporali di avanzamento

Il package separa chiaramente:

- **geometria della curva**;
- **legge temporale** con cui la curva viene percorsa.

### 7.1 Quintic progress

Per molti scenari si usa una progressione quintica normalizzata:

$$
p(\xi) = 10\xi^3 - 15\xi^4 + 6\xi^5, \qquad \xi \in [0,1]
$$

con derivate prime, seconde e terze continue.

Questa legge ha una motivazione ingegneristica forte:

- inizio e fine con velocita' nulla;
- inizio e fine con accelerazione nulla;
- maggiore regolarita' del jerk rispetto a un semplice ramp lineare.

### 7.2 Smooth time law

Per gli scenari parametrici con `ramp_duration`, la progressione effettiva lungo
la curva non parte con velocita' infinita o discontinuita', ma viene smussata
da una legge temporale polinomiale.

### 7.3 Ramp cubica per wheel bench

Nel ramo wheel-bench si usa una ramp piu' semplice:

$$
r(\xi) = 3\xi^2 - 2\xi^3
$$

per portare gradualmente il profilo ruota/corrente dal valore iniziale al
regime di eccitazione.

---

## 8. Conversione da traiettoria planare a grandezze body

Data la traiettoria planare `z(t)`, il pacchetto ricostruisce la cinematica
body.

### 8.1 Heading

Se la velocita' planare non e' troppo piccola:

$$
yaw = \mathrm{atan2}(\dot{y}, \dot{x})
$$

Altrimenti si usa il vettore tangente geometrico della curva per evitare
divisioni instabili vicino a velocita' quasi nulla.

### 8.2 Velocita' longitudinale

La velocita' longitudinale lungo il percorso e':

$$
v_x = \|\dot{z}\|
$$

### 8.3 Yaw rate

Per una traiettoria planare, la velocita' angolare e':

$$
\omega_z = \frac{\dot{x}\ddot{y} - \dot{y}\ddot{x}}{\dot{x}^2 + \dot{y}^2}
$$

che e' la classica formula del rate di variazione dell'angolo tangente.

### 8.4 Accelerazione longitudinale

La componente tangenziale dell'accelerazione e':

$$
a_x = \frac{\dot{z}^T \ddot{z}}{\|\dot{z}\|}
$$

### 8.5 Yaw acceleration

La yaw acceleration viene ottenuta derivando la formula di `omega_z`, quindi il
package mantiene anche le terze derivate della traiettoria.

Questo spiega perche' gli scenari geometrici di questo package non si fermano a
`x(t), y(t)`, ma generano tutta la catena fino a `z_dddot`.

---

## 9. Scenario `straight`

Lo scenario piu' semplice e':

$$
x(t) = x_0 + v t \cos(yaw_0), \qquad
y(t) = y_0 + v t \sin(yaw_0)
$$

con:

- `v_x = speed`
- `omega_z = 0`
- `a_x = 0`
- `alpha_z = 0`

Serve come baseline pulita per tracking quasi rettilineo.

---

## 10. Scenario `straight_accel_decel`

Qui la velocita' non e' costante ma modulata sinusoidalmente:

$$
v(t) = v_{bias} + v_{amp}\sin(\omega_m t)
$$

da cui il package ricava:

$$
a_x(t) = v_{amp}\omega_m \cos(\omega_m t)
$$

e il jerk tangenziale corrispondente.

La posizione viene costruita integrando analiticamente la velocita', non con una
semplice somma numerica, cosi' il riferimento resta internamente coerente.

Questo scenario e' utile quando si vuole eccitare il canale longitudinale senza
abbandonare una geometria rettilinea.

---

## 11. Scenario `in_place_turn`

In questo caso:

- `x, y` restano costanti;
- `yaw(t) = yaw0 + yaw_rate t`;
- `v_x = 0`;
- `omega_z = yaw_rate`.

Serve a testare il canale rotazionale puro.

---

## 12. Scenari `circle` e `track_circle`

I due scenari condividono la stessa geometria del cerchio, ma non lo stesso
significato di controllo.

### 12.1 `circle`

`circle` e' una **trajectory reference**:

- il generatore fornisce una traiettoria completa tempo-parametrizzata;
- il controllore puo' usare direttamente la catena body/output nel tempo.

### 12.2 `track_circle`

`track_circle` e' una **path reference**:

- il package mette in `path_data` la geometria del cerchio;
- aggiunge `lookahead_distance`;
- esporta `progress`, `progress_rate`, `progress_accel`, `progress_jerk`;
- il controllore/outer loop puo' usare una logica di proiezione sul path.

Questa distinzione e' importante: stesso percorso, ma semantica di tracking
diversa.

---

## 13. Scenari `figure8`, `track_figure8`, `figure8_speed_modulated`

### 13.1 `figure8`

Traiettoria completa nel tempo su curva a 8.

### 13.2 `track_figure8`

Versione path-following della stessa geometria. In piu', il file YAML puo'
definire offset iniziali:

- `initial_offset_x`
- `initial_offset_y`
- `initial_offset_yaw`
- `initial_offset_eta1`
- `initial_offset_eta2`
- `initial_offset_xi`

che servono per esperimenti di inseguimento da condizioni iniziali non
perfettamente allineate al path.

### 13.3 `figure8_speed_modulated`

Qui la geometria resta la stessa della figura a 8, ma la legge di progresso
viene ulteriormente modulata:

$$
s(t) = s_{base}(t) + s_{mod}(t)
$$

in modo da ottenere variazioni di velocita' lungo il percorso.

Questo scenario serve quando si vuole una traiettoria geometricamente ricca e,
in piu', con eccitazione longitudinale variabile.

---

## 14. Scenario `posture`

Lo scenario `posture` non e' una singola curva chiusa-forma, ma una piccola
**macchina a fasi**:

1. `approach`
2. `rotate`
3. `settle`
4. `final_approach`
5. `hold`

L'idea e' avvicinare il rover a un obiettivo finale `(x, y, yaw)` in modo
ingegneristicamente robusto:

- prima si raggiunge un **pre-goal**;
- poi si esegue la rotazione;
- si attende un breve settle;
- opzionalmente si compie un ultimo breve tratto allineato con lo yaw finale.

Questo e' piu' realistico di un semplice "interpolare tutto assieme", perche'
separa la fase di traslazione da quella di orientamento finale.

Le tolleranze YAML (`pregoal_tolerance`, `final_tolerance`, `yaw_tolerance`,
ecc.) regolano il passaggio tra le fasi quando il generatore lavora in modo
stateful con accesso allo stato corrente.

---

## 15. Scenari di identificazione Trojnacki

Gli scenari `trojnacki_identification_excitation` producono riferimenti body
coerenti con un'eccitazione descritta da:

- bias common mode;
- bias differential mode;
- multisines;
- eventuali chirp.

Il package costruisce due segnali astratti:

- `common_component`
- `differential_component`

che poi vengono interpretati come:

- velocita' longitudinale desiderata `v_x`;
- yaw rate desiderata `omega_z`.

Il generatore integra poi una posa sintetica:

$$
\dot{x} = v_x \cos(yaw), \qquad
\dot{y} = v_x \sin(yaw), \qquad
\dot{yaw} = \omega_z
$$

cosi' lo scenario di identificazione non resta un puro segnale astratto, ma
diventa una reference trajectory consistente nel piano.

Questo e' importante perche' permette di far passare gli scenari di
identificazione nello stesso canale software dei normali riferimenti di moto.

---

## 16. Scenari di identificazione Caracciolo

Qui il package compie un passo in piu': non genera solo un segnale cinematico,
ma ricarica un profilo di eccitazione definito in `scout_structural_analysis` e
lo **propaga nel modello ridotto Caracciolo**.

Il generatore:

1. carica il profilo `pc1` o `pc2`;
2. campiona le coppie `tau1, tau2`;
3. integra il reduced state
   $$
   [X, Y, \theta, \eta_1, \eta_2]
   $$
   con RK4;
4. ricostruisce `v_x`, `omega_z`, `a_x`, `alpha_z`;
5. esporta un `ReferenceSample` con metadata di identificazione.

Questo e' un punto concettualmente molto importante:

- gli scenari YAML non duplicano la logica di eccitazione PC1/PC2;
- si appoggiano direttamente ai profili costruiti dal pacchetto di structural
  analysis;
- `scout_scenarios` diventa il livello che trasforma quella eccitazione teorica
  in riferimento cinematico usabile dal resto del progetto.

---

## 17. Scenari `wheel_bench`

Gli scenari `wheel_bench` sono concettualmente diversi dagli altri:

- non descrivono una traiettoria planare;
- descrivono un profilo di ruota o di corrente, usato per testare il sottosistema
  wheel-drive.

### 17.1 `bench_command_mode = wheel`

Il file YAML specifica direttamente:

- `wheel_bias`
- `wheel_amplitude`
- `harmonic_amplitude`
- `wheel_phase`
- `harmonic_phase`

e il generatore produce `wheel_omega` e `wheel_alpha`.

### 17.2 `bench_command_mode = current`

Il file YAML specifica un profilo di corrente. Il generatore:

- produce `current_ref` e `current_ref_dot`;
- ricostruisce una stima compatibile di `wheel_omega`, `wheel_alpha`,
  `wheel_theta` integrando con un guadagno attuativo approssimato.

Questo serve a mantenere coerente l'interfaccia verso il resto dello stack,
anche quando lo scenario e' espresso direttamente nel dominio elettrico.

### 17.3 Profili reversal

Quando il nome del profilo contiene `reversal`, il package usa una carrier
`sin(...)` passata dentro una `tanh(...)`:

$$
\text{reversal}(t) = \tanh(k \sin(\omega t + \phi))
$$

Questo ha un senso pratico:

- il comando cambia segno;
- ma la transizione resta liscia e derivabile;
- si ottengono tratti quasi "a plateau" utili per testare inversioni di regime.

---

## 18. Governor di fattibilita'

Per alcuni scenari geometrici (`circle`, `track_circle`, `figure8`,
`track_figure8`) il YAML puo' attivare `use_governor: true`.

In quel caso il generatore non accetta ciecamente la velocita' nominale lungo
il percorso. Invece:

1. stima le grandezze wheel/current/voltage richieste dal riferimento;
2. confronta tali grandezze con limiti nominali del modello;
3. esegue una ricerca binaria su un fattore di scala della velocita' di
   progresso;
4. usa il massimo scale factor che renda il riferimento fattibile.

Questa e' una scelta ingegneristica molto importante: il package non genera
solo traiettorie "belle" geometricamente, ma puo' ridurre la loro velocita' se
la richiesta di attuazione diventa irrealistica.

---

## 19. Metadata `path_data`

Ogni riferimento contiene un dizionario `path_data` che serve come informazione
aggiuntiva per i controllori e per i report.

Dentro `path_data` compaiono, a seconda dello scenario:

- `path_kind`
- `tracking_kind`
- `lookahead_distance`
- `progress`, `progress_rate`, `progress_accel`, `progress_jerk`
- `omega_nominal`
- `task_kind`
- `excitation_group`
- `excitation_profile`
- `tau1_ref`, `tau2_ref`
- `common_component_ref`, `differential_component_ref`
- `bench_command_mode`
- offset iniziali per path-following

Questo campo e' semplicemente un'aggiunta per permettere al riferimento di portare con se' non solo
numeri, ma anche il contesto interpretativo di quei numeri.

---

## 20. Relazione con Trojnacki e Caracciolo

### 20.1 Trojnacki

`TrajectoryGeneratorTrojnacki` e' essenzialmente un alias sul generatore
comune. Questo significa che:

- la maggior parte delle logiche di scenario sono condivise;
- il ramo Trojnacki riusa direttamente i riferimenti geometrici, di
  identificazione rover-level e di wheel bench;
- il significato finale del riferimento viene poi adattato dal bridge Trojnacki.

### 20.2 Caracciolo

`TrajectoryGeneratorCaracciolo` eredita dal generatore comune, ma aggiunge una
vera estensione:

- gli scenari di identificazione vengono integrati nel reduced model
  Caracciolo;
- il bridge Caracciolo puo' anche accettare direttamente catene di output
  tramite `make_output_reference(...)`.

Questo rende il ramo Caracciolo piu' strettamente accoppiato con il modello
matematico ridotto e con il pacchetto `scout_structural_analysis`.

---

## 21. Sommario degli YAML

I 24 file YAML presenti nel package possono essere raggruppati cosi':

- tracking/body:
  `scenario_1.yaml`, `scenario_turn.yaml`, `straight_accel_decel.yaml`,
  `circle.yaml`, `figure8.yaml`, `figure8_speed_modulated.yaml`
- path-following:
  `track_circle.yaml`, `track_figure8.yaml`
- posture:
  `posture.yaml`
- Caracciolo identification:
  `id_pc1_combined_multisine.yaml`,
  `id_pc1_differential_mode_multisine.yaml`,
  `id_pc2_chirp_sumdiff.yaml`,
  `id_pc2_combined_multisine.yaml`
- Trojnacki rover-level identification:
  `id_troj_pc1_combined_multisine.yaml`,
  `id_troj_pc1_differential_mode_multisine.yaml`,
  `id_troj_pc2_chirp_sumdiff.yaml`,
  `id_troj_pc2_combined_multisine.yaml`
- Trojnacki wheel-drive bench identification:
  `id_troj_wd_pc1_common_reversal.yaml`,
  `id_troj_wd_pc1_differential_reversal.yaml`,
  `id_troj_wd_pc2_current_rich_reversal.yaml`,
  `id_troj_wd_pc2_highspeed_broadband.yaml`,
  `id_troj_wd_pc2_highspeed_multisine.yaml`
- generic wheel bench:
  `wheel_bench_nominal.yaml`, `wheel_bench_reversal.yaml`

---

## 22. Conclusione

`scout_scenarios` e' il pacchetto che:

- separa geometria della traiettoria e legge temporale;
- produce catene cinematiche fino al jerk, non solo posa;
- distingue chiaramente tracking, path following, posture e wheel bench;
- collegare in modo ordinato gli scenari di identificazione con i moduli
  teorici di `scout_structural_analysis`;


