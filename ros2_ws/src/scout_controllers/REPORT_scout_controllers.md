<!--
Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
No license is granted for use, copying, modification, or distribution without prior written permission.
-->

# REPORT_scout_controllers

## 1. Scopo del pacchetto

Il pacchetto `scout_controllers` e' il livello di controllo del workspace. Il suo ruolo non e' quello di definire il modello fisico del rover, ma di prendere:

- uno stato corrente del rover;
- un riferimento di traiettoria, path, postura o ruote;
- un insieme di guadagni;

e trasformarli in un comando di controllo coerente con il modello scelto:

- ramo `Trojnacki`, basato su un modello wheel-drive con contatto ruota-terreno, dinamica elettrica del drive e inner loop a livello ruote/correnti/tensione;
- ramo `Caracciolo`, basato su un modello ridotto skid-steer in coordinate pseudo-velocita' e, nel caso FL, su una dynamic extension con output di look-ahead.

---

## 2. Architettura software del pacchetto

### 2.1 Struttura dei file

Il pacchetto contiene quattro blocchi principali:

1. configurazione:
   - `config/controller_gains_trojnacki.yaml`
   - `config/controller_gains_caracciolo.yaml`
2. utility condivise:
   - `scout_controllers/gains.py`
   - `scout_controllers/gains_trojnacki.py`
   - `scout_controllers/control_types.py`
   - `scout_controllers/common_math.py`
3. registry pubblici:
   - `scout_controllers/controllers_trojnacki.py`
   - `scout_controllers/controllers_caracciolo.py`
4. implementazioni dei controllori:
   - `scout_controllers/controllers/*.py`

### 2.2 Dipendenze

`scout_controllers` dipende da:

- `scout_model_trojnacki`
- `scout_model_caracciolo`
- `scout_interfaces`

### 2.3 Flusso dati generale

Il flusso software del pacchetto e':

1. caricamento profilo di gain da YAML;
2. selezione della classe controller dal registry;
3. acquisizione di `state` e `reference`;
4. generazione di un riferimento intermedio in coordinate body / reduced / output;
5. calcolo della legge di controllo interna;
6. costruzione del `ControlStep` o del model-specific control step;
7. esportazione di un dizionario `diagnostics`.

Schematicamente:

```text
reference + state + gains
    -> outer loop geometrico
    -> inner loop dinamico
    -> allocazione / inversione attuatori
    -> comando finale
```

### 2.4 Tipi condivisi

Il file `control_types.py` definisce due contenitori generici:

- `ReferenceSample`
- `ControlStep`

`ReferenceSample` e' un contenitore controller-side che unifica:

- riferimento di posa/body: `(x, y, yaw, v_x, omega_z, a_x, alpha_z)`
- riferimento ruote: `(wheel_theta, wheel_omega, wheel_alpha)`

`ControlStep` raccoglie invece:

- `voltage`
- `torque_cmd`
- `current_cmd`
- riferimenti ruota
- riferimento body
- diagnostica

### 2.5 Registry dei controller

I file:

- `controllers_trojnacki.py`
- `controllers_caracciolo.py`

definiscono due mappe stringa -> classe:

```python
CONTROLLERS_TROJNACKI = {...}
CONTROLLERS_CARACCIOLO = {...}
```

Questa scelta implementativa permette di:

- selezionare il controllore via nome profilo;
- mantenere coerenza tra YAML, test e runtime;
- evitare `if/elif` sparsi nel codice applicativo.

### 2.6 Utility di gain

`gains.py` e `gains_trojnacki.py` fanno tre cose:

1. risolvono il path del file YAML di default;
2. caricano il profilo richiesto;
3. validano la presenza dei parametri obbligatori con `require_gain(...)`.

La funzione `require_gain` incarna le scelte:

- fallire presto se un gain necessario manca;
- evitare che il controllore parta con errori silenziosi e difficili da diagnosticare.

### 2.7 Utility matematica

`common_math.py` contiene `normalize_angle(angle)`, implementata come:

```python
atan2(sin(angle), cos(angle))
```

Questa e' la normalizzazione standard su `(-pi, pi]` ed e' fondamentale in tutti i controllori geometrici per evitare errori di heading non fisici dovuti al wrapping angolare.

---

## 3. Notazione comune e collegamento con i modelli

Per leggere `scout_controllers` bisogna separare chiaramente:

1. coordinate del modello;
2. coordinate del controllore;
3. coordinate dell'attuatore.

### 3.1 Ramo Trojnacki

Dal lato Trojnacki il controllore ragiona su:

- posa del rover: `q = [x, y, yaw]`
- velocita' body: `[v_Rx, v_Ry, omega_z]`
- velocita' ruote: `omega_i`, `i = 1..4`
- correnti motore: `i_i`

Il riferimento esterno e' in coordinate body:

- `body_cmd = [v_x, omega_z]`
- `body_cmd_dot = [a_x, alpha_z]`

Il bridge Trojnacki fornisce poi:

- conversione `body -> wheel`
- conversione `wheel -> body`
- segnali di contatto `F_Aix`, `F_Aiz`, `lambda_i`, `alpha_i`
- mappe elettriche del drive

### 3.2 Ramo Caracciolo ridotto

Dal lato Caracciolo ridotto il modello usa le pseudo-velocita':

- `eta1`
- `eta2`

Nel codice il collegamento con le coordinate body e':

```text
eta1 = v_x
eta2 = -d0 * omega_z
```

dove `d0` e' la distanza del punto di look-ahead rispetto al centro chassis.

Questo passaggio e' centrale: molti controllori Caracciolo ricevono un riferimento in `[v_x, omega_z]`, ma il plant ridotto e' espresso naturalmente in `[eta1, eta2]`.

### 3.3 Ramo Caracciolo esteso FL

Nel ramo di feedback linearization si lavora invece su:

- stato esteso `x = [X, Y, theta, eta1, eta2, xi]`
- output di look-ahead

```text
z = [X + d0 cos(theta), Y + d0 sin(theta)]
```

La teoria FL del ramo Caracciolo si appoggia alla catena di derivate di `z` fino al jerk:

```text
z
z_dot
z_ddot
z_dddot
```

e alla forma affine:

```text
z_dddot = alpha(x) v + beta(x)
```

dove `v = [v1, v2]` e' l'ingresso virtuale della dynamic extension.

---

## 4. Outer loop geometrici condivisi

Sia Trojnacki sia Caracciolo usano outer loop geometrici. La differenza e':

- Trojnacki chiude sul corpo del rover e poi delega il tracking ai livelli ruota/corrente/tensione;
- Caracciolo chiude sul punto di look-ahead e poi delega il tracking al modello ridotto o alla FL.

### 4.1 Tracking di traiettoria

Sia in `geometric_outer_loop_trojnacki.py` sia in `caracciolo_geometric_outer_loop.py` la legge di tracking di traiettoria ha la stessa struttura:

1. costruzione dell'errore di posa nel frame body:

```text
e = [e1, e2, e3]
```

dove:

- `e1` e' l'errore longitudinale nel frame body;
- `e2` e' l'errore laterale nel frame body;
- `e3` e' l'errore di heading.

2. legge di tracking:

```text
v_cmd     = v_ref cos(e3) + lambda_track_x * e1
omega_cmd = omega_ref + lambda_track_y * v_ref * e2 + lambda_track_yaw * sin(e3)
```

3. derivata analitica del comando:

```text
v_cmd_dot =
    a_ref cos(e3)
    - v_ref sin(e3) e3_dot
    + lambda_track_x e1_dot

omega_cmd_dot =
    alpha_ref
    + lambda_track_y (a_ref e2 + v_ref e2_dot)
    + lambda_track_yaw cos(e3) e3_dot
```

#### Interpretazione teorica

La legge deriva dalla classica linearizzazione cinematica locale in coordinate body:

- il termine `v_ref cos(e3)` e' il feedforward lungo la direzione del riferimento;
- `lambda_track_x e1` forza la convergenza dell'errore longitudinale;
- `lambda_track_y v_ref e2` accoppia l'errore laterale con la velocita' di avanzamento;
- `lambda_track_yaw sin(e3)` stabilizza l'orientazione.

Per piccoli errori:

```text
cos(e3) ~ 1
sin(e3) ~ e3
```

quindi il controllo si comporta localmente come una chiusura lineare su `(e1, e2, e3)`.

### 4.2 Path following

La legge di path following implementata in entrambi i rami usa una decomposizione tipo Frenet:

1. si proietta l'uscita attuale sul path;
2. si costruiscono:
   - tangente unitaria `t`
   - normale unitaria `n`
3. si definiscono gli errori:

```text
delta = p_proj - p
e_t = t^T delta
e_n = n^T delta
```

4. si costruisce un heading desiderato corretto:

```text
heading_offset = atan(k_path_lateral * e_n)
psi_des = psi_tangent + heading_offset
```

5. si chiude il loop:

```text
v_cmd =
    v_nom cos(e_heading)
    + k_path_tangent * e_t

omega_cmd =
    psi_des_dot
    + k_path_heading * sin(e_heading)
```

dove:

```text
e_heading = psi_des - psi
```

#### Perche' compare `atan(...)`

Il termine:

```text
heading_offset = atan(k_path_lateral * e_n)
```

e' una scelta importante:

- se si usasse `heading_offset = k * e_n`, un errore laterale grande potrebbe produrre un heading desiderato troppo aggressivo;
- con `atan`, la correzione resta limitata e quindi fisicamente piu' realistica.

#### Derivata del termine di offset

Dal codice:

```text
heading_offset_dot =
    k_path_lateral * e_n_dot / (1 + (k_path_lateral e_n)^2)
```

Questa e' la derivata esatta di `atan(k e_n)`.

### 4.3 Regolazione di postura

La regolazione di postura usa coordinate polari classiche:

```text
dx = x_ref - x
dy = y_ref - y
rho = sqrt(dx^2 + dy^2)
gamma = atan2(dy, dx)
alpha = gamma - yaw
beta  = yaw_ref - gamma
```

Nel ramo Caracciolo compaiono simboli analoghi, con una variabile intermedia `phi` usata nello stesso ruolo di errore angolare terminale.

La legge principale e':

```text
v_cmd = k1 * rho * cos(alpha)
omega_geom = k_yaw * alpha - posture_lambda * beta
```

Il significato teorico e' standard:

- `rho` misura la distanza dal goal;
- `alpha` orienta il rover verso il goal;
- `beta` regola l'allineamento finale di yaw.

#### Blend sul terminal yaw

Vicino al goal il codice miscela la legge geometrica con una correzione piu' diretta dello yaw finale:

```text
omega_cmd =
    (1 - blend) * omega_geom
    + blend * k_yaw * yaw_error
```

Questa scelta evita che, molto vicino al target, il controllo resti troppo dipendente dalla geometria polare e non corregga abbastanza rapidamente l'orientazione finale.

---

## 5. Ramo Trojnacki: teoria dei controllori

## 5.1 Collegamento col modello Trojnacki

Il ramo Trojnacki usa il modello con:

- dinamica body + wheel;
- contatto ruota-terreno;
- dinamica elettrica del drive;
- inversioni `torque <-> current <-> voltage`.

Dal punto di vista del controllore, il sottosistema meccanico di una ruota e' usato nella forma:

```text
I_Wy * epsilon_i
    = tau_i
      - F_Aix * r_i
      - F_Aiz * r_i * f_r * sgn(omega_i)
```

Nel codice `sgn(omega_i)` viene regolarizzato con:

```text
sgn(omega_i) ~ tanh(k_s * omega_i)
```

per rendere la mappa liscia vicino a zero velocita' ruota.

Il sottosistema elettrico del drive e' usato nella forma:

```text
L_d * di_i/dt = u_i - R_d i_i - k_e n_d omega_i
```

mentre la relazione coppia-corrente e' lineare:

```text
tau_i = eta_d n_d k_m i_i
```

Il controllore sfrutta proprio queste due relazioni per chiudere i loop interni.

## 5.2 `JointPDTrojnackiController`

### 5.2.1 Idea teorica

Questo e' il baseline piu' semplice:

1. l'outer loop geometrico produce `body_cmd = [v_x, omega_z]`;
2. il bridge converte il comando in riferimenti ruota:

```text
wheel_omega_ref
wheel_alpha_ref
```

3. il controllore integra internamente i riferimenti ruota per ottenere `theta_ref`;
4. chiude un PD indipendente su ciascuna ruota.

### 5.2.2 Errori e legge PD

Dal codice:

```text
e_theta = theta_ref - theta_i
e_omega = omega_ref - omega_i
```

e la coppia comando e':

```text
tau_cmd = k_joint_theta * e_theta + k_joint_omega * e_omega
```

Questa non e' una inversione del modello: e' una chiusura servo locale su posizione e velocita' ruota.

### 5.2.3 Catena elettrica finale

Una volta calcolata la coppia:

```text
tau_cmd -> current_cmd -> voltage_cmd
```

tramite le mappe inverse del drive. In questo senso il controllore e':

- geometricamente sofisticato all'esterno;
- meccanicamente semplice all'interno.

## 5.3 `ComputedTorqueTrojnackiController`

### 5.3.1 Idea teorica

Qui il livello ruota non viene piu' trattato come un puro servo PD, ma si usa l'inversione della dinamica rotazionale.

Dato un obiettivo di accelerazione ruota `epsilon_i`, la coppia richiesta e':

```text
tau_i =
    I_Wy * epsilon_i
    + F_Aix * r_i
    + F_Aiz * r_i * f_r * tanh(k_s omega_i)
```

Questa e' esattamente la formula implementata in `_regularized_inverse_wheel_dynamics(...)`.

### 5.3.2 Significato fisico dei termini

- `I_Wy * epsilon_i`: coppia inerziale per ottenere l'accelerazione angolare desiderata;
- `F_Aix * r_i`: coppia necessaria a vincere o produrre la forza longitudinale di contatto;
- `F_Aiz * r_i * f_r * tanh(...)`: contributo di resistenza al rotolamento, orientato dal verso della ruota.

### 5.3.3 Livello corrente e tensione

Una volta ottenuta `tau_cmd`, il controllore:

1. ricava la corrente richiesta `i_ref` via inversione coppia-corrente;
2. filtra la derivata del riferimento di corrente:

```text
di_ref/dt = k_current_reference * (i_ref_raw - i_ref_filter_state)
```

3. ricostruisce la tensione con il modello elettrico:

```text
u = L_d * di/dt + R_d i + k_e n_d omega
```

con clipping finale su `max_voltage`.

### 5.3.4 Supervisori pratici

Il controllore include due scelte importanti:

- `terminal_posture_hold`: quando il rover e' arrivato vicino al goal di postura, il riferimento body viene forzato a zero;
- `circle_trim_reference`: nel tracking di un cerchio, se esiste un trim stazionario coerente col plant Trojnacki, il riferimento ruota kinematico viene sostituito con un riferimento piu' coerente col plant completo.

Questa seconda scelta e' molto significativa: si riconosce che per un plant complesso come quello di Trojnacki, il puro riferimento cinematico non sempre coincide con il vero trim dinamico.

## 5.4 `BacksteppingTrojnackiController`

### 5.4.1 Idea teorica generale

Questo controllore realizza una catena ricorsiva di backstepping:

```text
body pseudovelocity
    -> wheel speed
    -> motor current
    -> motor voltage
```

L'idea e' la classica del backstepping:

1. scegliere una variabile virtuale che stabilizzi il livello esterno;
2. trattare il livello successivo come attuatore della variabile virtuale;
3. ripetere ricorsivamente.

### 5.4.2 Primo livello: pseudovelocita' body

Il ramo Trojnacki costruisce un riferimento body dall'outer loop e un termine di gradiente Lyapunov:

```text
lyapunov_gradient_body
```

che misura come il livello ruota deve reagire per diminuire la funzione di Lyapunov del livello pose/body.

### 5.4.3 Secondo livello: velocita' ruote

Dal codice:

```text
z1 = omega_ref - omega
wheel_coupling = J^T * lyapunov_gradient_body
epsilon_cmd =
    wheel_alpha_ref
    + (k_bs_wheel * z1 - wheel_coupling) / p_bs_wheel
```

Interpretazione:

- `z1` e' la superficie di errore del livello ruota;
- `wheel_alpha_ref` e' il feedforward;
- `wheel_coupling` e' il termine con cui il Lyapunov body-level "scende" nel livello ruota;
- `k_bs_wheel / p_bs_wheel` impone la dinamica desiderata di `z1`.

### 5.4.4 Terzo livello: corrente motore

L'errore di corrente e':

```text
e_i = i_ref - i
```

e la legge di comando sulla derivata di corrente e':

```text
di_cmd/dt =
    di_ref/dt
    + (k_bs_current * e_i + p_bs_wheel * a * z1) / p_bs_current
```

dove:

```text
a = eta_d n_d k_m / I_Wy
```

e' il guadagno di attuazione che collega corrente e accelerazione ruota.

Questa formula ha un'interpretazione teorica:

- `di_ref/dt`: feedforward;
- `k_bs_current * e_i`: stabilizzazione del livello corrente;
- `a * z1`: termine di backstepping che assicura che il livello corrente sostenga la convergenza del livello ruota.

### 5.4.5 Quarto livello: tensione

Il comando finale e' ricostruito con il modello elettrico:

```text
u =
    L_d * di_cmd/dt
    + R_d i
    + k_e n_d omega
```

Questa e' una inversione esatta del sottosistema drive, non un PD empirico.

### 5.4.6 Modalita' posture e trim circolare

Come nel computed torque, anche qui esistono:

- `posture_terminal_hold`
- `circle_trim_reference`

Il punto ingegneristico e' che il controller backstepping, pur essendo teoricamente piu' raffinato, deve comunque convivere con:

- saturazioni;
- regioni terminali molto lente;
- path circolari che richiedono trim dinamici reali e non solo cinematici.

## 5.5 `AdaptiveBacksteppingTrojnackiController`

### 5.5.1 Struttura concettuale del file

Questo file contiene due idee adattative distinte:

1. un ramo meccanico basato sul regressore di coppia ruota:

```text
tau = Y_tau * pi
pi = [I_Wy, c_x, f_r]
```

2. un ramo elettrico sul drive, che e' il ramo usato dal controller pubblico:

```text
theta = [R_d, k_e n_d]
```

La scelta finale e': il ramo pubblico non stima i parametri meccanici ruota-terreno come ramo principale, ma stima i parametri del sottosistema elettrico, perche' nel plant completo on-ground essi sono piu' direttamente identificabili.

### 5.5.2 Ramo meccanico: regressore di coppia

Il regressore meccanico e':

```text
tau_i =
    I_Wy * epsilon_i
    + c_x * (F_Aix r_i)
    + f_r * (F_Aiz r_i tanh(k_s omega_i))
```

che viene scritto in forma lineare:

```text
tau = Y_tau(epsilon, F_Aix, F_Aiz, omega) * pi
```

con:

```text
pi = [I_Wy, c_x, f_r]
```

e aggiornamento adattativo del tipo:

```text
pi_hat_dot = Gamma * Y_tau^T * s
```

dove `s` e' la superficie adattativa del livello ruota.

### 5.5.3 Politiche adattative meccaniche

Poi dentro al file definiamo:

- `TrackingRegularizedTrojnackiAdaptationPolicy`
- `IdentificationOrientedTrojnackiAdaptationPolicy`

La politica tracking aggiunge:

- dead-zone;
- leakage / sigma-modification;
- normalizzazione;
- gating con `actuation_gate`;
- maschere di canale.

In forma qualitativa:

```text
drive = mask * actuation_gate * gate_scale * (Y^T s) / normalizer
parameter_dot = mask * (gain_scale * Gamma * drive - leakage)
```

La politica identification elimina il leakage e si avvicina di piu' alla forma canonica `Gamma Y^T s`.

### 5.5.4 Ramo pubblico: identificazione sul layer elettrico

Il controller pubblico `AdaptiveBacksteppingTrojnackiController` eredita pero' dal ramo:

```text
_WheelDriveAdaptiveBacksteppingTrojnackiController
```

che stima:

```text
theta = [R_d, k_e n_d]
```

### 5.5.5 Regressione elettrica

Dal modello elettrico:

```text
L_d * di/dt = u - R_d i - k_e n_d omega
```

si ottiene:

```text
u - L_d * di/dt = [i, omega] * [R_d, k_e n_d]^T
```

Questa e' esattamente la regressione usata dal codice.

Nel tempo discreto dentro al file si costruisce:

```text
Y_k = [i_{k-1}, omega_{k-1}]
r_k = u_{k-1} - L_d * di_meas/dt - Y_k * theta_hat
```

e l'aggiornamento:

```text
theta_hat_dot =
    [gamma_R * drive_1,
     gamma_E * drive_2]
```

con

```text
drive = mask * actuation_gate * (Y^T r) / channel_normalizer
```

### 5.5.6 Perche' il ramo elettrico e' piu' sensato qui

Dal punto di vista fisico:

- i parametri meccanici ruota-terreno sono fortemente mescolati con contatto, slip e redistribuzione di carico;
- i parametri elettrici `R_d` e `k_e n_d` sono invece direttamente visibili nella dinamica di corrente.

Quindi si compie una scelta realistica:

- tracking e controllo restano wheel-drive based;
- identificazione adattativa viene spostata nella parte del plant che e' davvero identificabile in modo robusto.

### 5.5.7 Modalita' PC1 / PC2

Possiamo definire delle campagne di eccitazione:

- `pc1`
- `pc2`

che pesano diversamente i due canali:

- `pc1`: priorita' a `R_d`
- `pc2`: priorita' a `k_e n_d`

```text
mask_pc1 = [1.0, secondary_scale]
mask_pc2 = [secondary_scale, 1.0]
```

La campagna favorisce un parametro senza congelare completamente l'altro.

---

## 6. Ramo Caracciolo: teoria dei controllori

## 6.1 Collegamento col modello Caracciolo

Il ramo Caracciolo si divide in due famiglie:

1. controllori sul modello ridotto torque-level:
   - `joint_pd_caracciolo`
   - `computed_torque_caracciolo`
   - `backstepping_caracciolo`
   - `adaptive_backstepping_caracciolo`
2. controllore FL sul modello esteso:
   - `feedback_linearization_caracciolo`

### 6.1.1 Coordinate ridotte

Il modello ridotto usa:

```text
eta1 = v_x
eta2 = -d0 * omega_z
```

e la dinamica vincolata:

```text
M_c(x) * eta_dot + h_c(x) = B_c(x) * tau
```

equivalentemente:

```text
eta_dot = M_c(x)^(-1) * (B_c(x) tau - h_c(x))
```

### 6.1.2 Output di look-ahead

L'output usato per tracking e FL e':

```text
z =
[
    X + d0 cos(theta),
    Y + d0 sin(theta)
]
```

La sua accelerazione contiene il termine di accoppiamento:

```text
coupling = eta1 * eta2 / d0
```

e infatti il mapping da `eta_dot` a `z_ddot` implementato in piu' file e':

```text
z_ddot =
[
    cos(theta) * eta1_dot + sin(theta) * coupling,
    sin(theta) * eta1_dot - cos(theta) * coupling
]
```

Questo e' uno dei punti teorici significativi che si sceglie nel ramo Caracciolo: il controllo non agisce solo sul centro chassis, ma su un punto avanzato di look-ahead.

## 6.2 Outer loop geometrico Caracciolo

`caracciolo_geometric_outer_loop.py` usa la stessa struttura concettuale del ramo Trojnacki, ma applicata al punto `z`.

### 6.2.1 Tracking di traiettoria

La legge e' della stessa forma:

```text
v_cmd     = v_ref cos(e3) + lambda_track_x * e1
omega_cmd = omega_ref + lambda_track_y * v_ref * e2 + lambda_track_yaw * sin(e3)
```

ma gli errori sono costruiti rispetto al punto di look-ahead.

### 6.2.2 Path following

Anche qui compare la decomposizione tangente/normale:

```text
e_t = t^T (p_proj - z)
e_n = n^T (p_proj - z)
heading_offset = atan(k_path_lateral * e_n)
```

e la legge:

```text
v_cmd =
    v_nom cos(e_heading)
    + k_path_tangent * e_t

omega_cmd =
    psi_des_dot
    + k_path_heading * sin(e_heading)
```

### 6.2.3 Postura

Il ramo postura usa coordinate polari sul target finale e una variante della stessa logica del Trojnacki:

```text
v_cmd = posture_k1 * rho * cos(alpha)
omega_geom = posture_k_yaw * alpha - posture_lambda * phi
```

piu' blending sul `yaw_error` finale.

---

## 7. Controllori torque-level Caracciolo

## 7.1 `JointPDCaraccioloController`

### 7.1.1 Passo 1: conversione body -> reduced

Dal codice:

```text
eta1_des     = body_cmd[0]
eta2_des     = -d0 * body_cmd[1]
eta1_des_dot = body_cmd_dot[0]
eta2_des_dot = -d0 * body_cmd_dot[1]
```

### 7.1.2 Passo 2: errore sulle pseudo-velocita'

```text
e_eta1 = eta1_des - eta1
e_eta2 = eta2_des - eta2
```

### 7.1.3 Passo 3: legge PD in coordinate ridotte

```text
u_cmd =
[
    eta1_des_dot + k_eta1 * e_eta1,
    eta2_des_dot + k_eta2 * e_eta2
]
```

Qui `u_cmd` non e' ancora la coppia ruota: e' un comando di accelerazione desiderata nei due canali ridotti.

### 7.1.4 Passo 4: allocazione left/right

Il controller usa masse fisse di feedforward:

```text
mass_eta1 = m
mass_eta2 = m + I_z / d0^2
```

e converte i due sforzi ridotti in coppie sinistra/destra:

```text
longitudinal_effort = mass_eta1 * u_cmd[0]
yaw_effort          = mass_eta2 * u_cmd[1]

torque_common = 0.5 * r * longitudinal_effort
torque_diff   = (r * d0 / (2 t)) * yaw_effort

tau_left  = torque_common - torque_diff
tau_right = torque_common + torque_diff
```

### 7.1.5 Significato

Questo controllore non inverte il modello ridotto completo `M_c, B_c, h_c`. Usa invece:

- una legge PD sui canali ridotti;
- una allocazione costante canale -> ruote.

## 7.2 `ComputedTorqueCaraccioloController`

### 7.2.1 Passo 1: riferimento ridotto

Come nel PD:

```text
eta_des     = [v_x_ref, -d0 omega_ref]
eta_des_dot = [a_x_ref, -d0 alpha_ref]
eta_error   = eta_des - eta
```

### 7.2.2 Passo 2: accelerazione ridotta desiderata

```text
u_cmd =
[
    eta_des_dot[0] + k_ct_eta1 * eta_error[0],
    eta_des_dot[1] + k_ct_eta2 * eta_error[1]
]
```

### 7.2.3 Passo 3: inversione esatta del modello ridotto

Dal modello:

```text
M_c eta_dot + h_c = B_c tau
```

Se imponiamo:

```text
eta_dot = u_cmd
```

allora la coppia ideale deve soddisfare:

```text
M_c u_cmd + h_c = B_c tau_cmd
```

quindi:

```text
tau_cmd = B_c^(-1) (M_c u_cmd + h_c)
```

### 7.2.4 Significato teorico

Il computed torque cancella nominalmente:

- inerzia ridotta;
- termini drift/nonlineari;
- accoppiamenti vincolati codificati in `h_c`.

Se il modello nominale e' corretto, il sistema chiuso sui canali `eta` si riduce a una dinamica lineare imposta dal guadagno `k_ct`.

## 7.3 `BacksteppingCaraccioloController`

### 7.3.1 Idea

Qui si vuole qualcosa di piu' strutturato del computed torque: non solo cancellare il modello, ma incorporare esplicitamente il gradiente della funzione di Lyapunov del livello geometrico.

### 7.3.2 Definizione di `nu`

Nel codice:

```text
nu = [eta1, eta2]
nu_des = [v_x_ref, -d0 omega_ref]
nu_des_dot = [a_x_ref, -d0 alpha_ref]
nu_error = nu_des - nu
```

### 7.3.3 Legge backstepping
Costruiamo:

```text
P_inv = diag(1/p_bs_eta1, 1/p_bs_eta2)
K     = diag(k_bs_eta1, k_bs_eta2)

u_cmd = nu_des_dot + P_inv (K nu_error - lyapunov_gradient)
```

Questa e' la formula chiave del controller.

Interpretazione:

- `nu_des_dot`: feedforward;
- `K nu_error`: termine stabilizzante lineare;
- `lyapunov_gradient`: termine di accoppiamento richiesto dal design backstepping.

### 7.3.4 Inversione del modello

Una volta costruito `u_cmd`, il controllo torque-level e':

```text
tau_cmd = B_c^(-1) (h_c + M_c u_cmd)
```

cioe' la stessa inversione del computed torque, ma con un `u_cmd` costruito da una teoria Lyapunov/backstepping piu' ricca.

### 7.3.5 Interpretazione della superficie

Il codice esporta anche:

```text
backstepping_surface = -nu_error
```

che e' la variabile naturale per leggere la convergenza del livello ridotto.

## 7.4 `AdaptiveCaraccioloController` e varianti

### 7.4.1 Parametri adattati

Il vettore interno adattativo e':

```text
pi = [m, J_c, k_mu, k_fr]
```

con:

```text
J_c = m + I_z / d0^2
k_mu = m * terrain_mu
k_fr = m * terrain_f_r
```

e diagnostica fisicamente leggibile:

```text
terrain_mu = k_mu / m
terrain_f_r = k_fr / m
```

### 7.4.2 Regressore ridotto

Il modello ridotto vincolato puo' essere riscritto in forma lineare nei parametri:

```text
tau_c = Y(x, u_cmd) * pi
```

dove:

- `tau_c` e' la forza/coppia vincolata equivalente;
- `Y` dipende dallo stato e dal comando ridotto desiderato;
- `pi` raccoglie massa, inerzia combinata e parametri terreno.

Questo e' il cuore teorico dell'adaptive controller.

### 7.4.3 Superficie adattativa

Nel codice:

```text
adaptation_surface = nu_error = nu_reference - nu
```

e il termine di feedback teorico e':

```text
feedback_term =
[
    k_bs_eta1 * s1,
    k_bs_eta2 * s2
]
- lyapunov_gradient
```

### 7.4.4 Comando ridotto

Il controller costruisce:

```text
u_cmd = nu_reference_dot + P_inv * feedback_term
```

poi usa il regressore `Y(x, u_cmd)` per ottenere:

```text
tau_c_cmd = Y(x, u_cmd) * pi_hat
tau_cmd   = B_c^(-1) tau_c_cmd
```

### 7.4.5 Aggiornamento adattativo

La forma teorica di base e':

```text
pi_hat_dot = Gamma * Y^T * s
```

ma vengono implementate due politiche:

#### Tracking-oriented

- dead-zone su `||s||`;
- leakage / sigma-modification verso il nominale;
- normalizzazione;
- eventuale maschera di canale.

Questa versione e' pensata per tracking robusto, non per pura identificazione.

#### Identification-oriented

- niente leakage;
- niente dead-zone;
- aggiornamento piu' vicino alla forma canonica `Gamma Y^T s`.

Questa versione e' pensata per eccitazione/identificazione.

### 7.4.6 Proiezione nella regione fisica

Imponiamo:

```text
m > 0
J_c > m
k_mu >= 0
k_fr >= 0
```

Perche'?

- `m > 0` e' ovvio fisicamente;
- `J_c > m` equivale a imporre `I_z / d0^2 > 0`;
- `k_mu >= 0` e `k_fr >= 0` evitano coefficienti terreno non fisici.

### 7.4.7 Canali PC1 / PC2

Il ramo `AdaptiveIdentificationBacksteppingCaraccioloController` usa maschere:

- `pc1 -> [1, 1, 0, 0]`
- `pc2 -> [0, 0, 1, 1]`

cioe':

- PC1 eccita la coppia inerziale `m, J_c`;
- PC2 eccita i parametri terreno `k_mu, k_fr`.

Questa scelta serve a fare una decomposizione sperimentale pulita.

---

## 8. `FeedbackLinearizationCaraccioloController`

## 8.1 Struttura teorica di base

Questo controllore usa il plant esteso Caracciolo e la teoria di feedback linearization sull'output di look-ahead `z`.

Dal modello:

```text
z_dddot = alpha(x) v + beta(x)
```

dove `v = [v1, v2]` e' l'ingresso virtuale della dynamic extension.

### 8.1.1 Tracking jerk command

Il file `scout_model_caracciolo/controller_law.py` implementa:

```text
z_dddot_cmd =
    z_dddot_ref
    + ka * e_ddot
    + kv * e_dot
    + kp * e
```

con:

```text
e     = z_ref     - z
e_dot = z_ref_dot - z_dot
e_ddot= z_ref_ddot- z_ddot
```

Questa e' la classica chiusura di una dinamica d'errore del terzo ordine:

```text
e_dddot + ka e_ddot + kv e_dot + kp e = 0
```

### 8.1.2 Inversione esatta

L'ingresso virtuale nominale e':

```text
v = alpha(x)^(-1) (z_dddot_cmd - beta(x))
```

Questa inversione e' teoricamente corretta solo nella regione di validita' della FL.

## 8.2 Regione di validita'

Dal modello Caracciolo sappiamo che:

```text
det(alpha) = -eta1 / d0
```

Quindi la singolarita' fondamentale e':

```text
eta1 = 0
```

Nel codice viene controllato:

- `eta1_min`
- determinante
- condition number della decoupling matrix
- saturazioni sull'ingresso virtuale

Questi controlli vengno fatti perché l'inversione esatta non viene trattata come sempre affidabile.

## 8.3 Governor sul path

Nel tracking di path il controllore non usa direttamente il `progress_rate` nominale, ma lo scala con:

```text
governor_scale in [min_scale, 1]
```

calcolato da:

- vicinanza alla soglia `eta1_min`;
- condizionamento di `alpha(x)`.

In pratica:

```text
progress_rate_eff = governor_scale * progress_rate_nominal
```

Questo non cambia la geometria del path, ma rallenta l'avanzamento del riferimento quando la FL si avvicina a regioni numericamente pericolose.

## 8.4 Supervisione di postura

Quando il task e' di postura e il rover e':

- troppo vicino alla singolarita';
- troppo vicino al goal;
- troppo vicino all'allineamento finale;

Quindi nel codice si dà "l'autorizzazione" ad abbandonare temporaneamente la FL esatta e usare un regolatore geometrico locale:

```text
eta1_des = v_des
eta2_des = -d0 * omega_des
xi_des   = k_eta1 * (eta1_des - eta1)
v1       = k_xi * (xi_des - xi)
v2       = eta2_dot_des + k_eta2 * (eta2_des - eta2)
```

Questo ramo e' rilevante: la teoria FL e' locale e richiede regolarita'; nel codice implementativo pratico si riconosce che vicino al terminale la scelta piu' robusta e' spesso una supervisione geometrica.

## 8.5 Fallback di sicurezza

Se la FL nominale produce un comando non valido, il controller non fallisce: costruisce un `safe_virtual_input`.

Per esempio:

```text
eta1_target = max(..., min(..., |v_ref| + margin))
xi_target   = k_eta1 * (eta1_target - eta1)
v1          = k_xi * (xi_target - xi)
v2          = eta2_dot_target + k_eta2 * (eta2_target - eta2)
```

Questa e' una legge meno ambiziosa dell'inversione esatta, ma piu' sicura:

- punta a riportare il sistema in una regione recuperabile;
- accetta di sacrificare tracking perfetto per mantenere validita' e stabilita' operativa.

## 8.6 Diagnostica FL

Il controller esporta esplicitamente:

- `fl_validity_flag`
- `fl_fallback_flag`
- `fl_input_clipped_flag`
- `decoupling_condition`
- `decoupling_rank`
- `decoupling_determinant`
- `governor_scale`

Questa diagnostica e' parte integrante del design: la FL non viene trattata come una black box, ma come una legge teoricamente delicata che va monitorata.

---

## 9. File di gain e significato dei parametri

## 9.1 `controller_gains_trojnacki.yaml`

Il file Trojnacki organizza i profili:

- `joint_pd_trojnacki`
- `computed_torque_trojnacki`
- `backstepping_trojnacki`
- `adaptive_backstepping_trojnacki`

Ogni profilo contiene:

1. outer loop geometrico:
   - `lambda_track_*`
   - `k_path_*`
   - `posture_*`
2. inner loop specifico:
   - `k_joint_*`
   - `k_ct_*`
   - `k_bs_*`, `p_bs_*`
   - `gamma_*`, `sigma_*` nel caso adattativo
3. limiti finali:
   - `max_torque`
   - `max_voltage`

### 9.1.1 Significato dei gruppi di gain

- `lambda_track_*`: chiusura cinematica sul tracking di traiettoria;
- `k_path_*`: chiusura del path following;
- `posture_*`: regolazione di postura;
- `k_bs_wheel`, `k_bs_current`: livelli ricorsivi del backstepping;
- `gamma_*`: velocita' di adattamento;
- `sigma_*`: leakage / sigma-modification.

## 9.2 `controller_gains_caracciolo.yaml`

Il file Caracciolo ha una struttura diversa:

- ancora `common_outer_loop` per tracking/path/postura;
- poi profili specifici per:
  - `joint_pd_caracciolo`
  - `computed_torque_caracciolo`
  - `backstepping_caracciolo`
  - `adaptive_backstepping_caracciolo_tracking`
  - `adaptive_backstepping_caracciolo_identification`
  - `feedback_linearization_caracciolo`

### 9.2.1 Significato dei gruppi di gain

- `k_eta*`: canali ridotti di PD o fallback FL;
- `k_ct_eta*`: canali accelerativi del computed torque;
- `k_bs_eta*`, `p_bs_eta*`: chiusura del backstepping;
- `gamma_mass`, `gamma_jc`, `gamma_k_mu`, `gamma_k_fr`: adattamento parametri ridotti;
- `sigma_*`:  adattativo;
- `governor_*`, `fallback_*`, `posture_switch_*`: protettori della FL.

---

## 10. Packaging, API e superfici pubbliche

## 10.1 `__init__.py`

Il file root esporta:

- classi controller principali del ramo Caracciolo;
- bridge Caracciolo;
- `ControlStep`, `ReferenceSample`, `normalize_angle`.

Dal punto di vista software questa scelta:

- riduce import inutili all'avvio;
- mantiene una superficie pubblica stabile.

## 10.2 `controllers/__init__.py`

Anche qui si usano import per il sottopacchetto dei controller Caracciolo.

`scout_controllers` e' soprattutto una libreria di controllori, non un nodo ROS2 autonomo.

---

## 11. Sintesi finale

Il pacchetto `scout_controllers` implementa due filosofie di controllo ben distinte ma coerenti con i modelli usati.

### 11.1 Filosofia Trojnacki

Nel ramo Trojnacki il controllo e' stratificato:

1. outer loop geometrico su posa/path/postura;
2. conversione in riferimenti ruota;
3. controllo meccanico ruota;
4. controllo elettrico di corrente/tensione.

I controllori:

- `joint_pd`: servo locale ruota;
- `computed_torque`: inversione meccanica ruota;
- `backstepping`: Lyapunov su ruota e corrente;
- `adaptive`: identificazione/compensazione parametrica, con enfasi sulla parte elettrica realmente osservabile.

### 11.2 Filosofia Caracciolo

Nel ramo Caracciolo il controllo e' centrato sulle coordinate ridotte e sull'output di look-ahead:

- `joint_pd`: baseline su pseudo-velocita';
- `computed_torque`: inversione esatta del modello ridotto vincolato;
- `backstepping`: stessa inversione, ma con struttura Lyapunov esplicita;
- `adaptive`: regressore lineare nei parametri ridotti, con politiche tracking e identification;
- `feedback_linearization`: inversione esatta del jerk dell'output `z`, protetta da governor, supervisione e fallback.

### 11.3 Scelta di fondo del pacchetto

La scelta progettuale `scout_controllers` e' questa:

- la teoria pura non basta;
- ogni controllore viene affiancato da strutture pratiche di robustezza:
  - saturazioni;
  - hold terminali;
  - trimming circolare;
  - projection adattativa;
  - governor di validita';
  - fallback di sicurezza;
  - diagnostica estesa.

In altre parole, il pacchetto non e' solo una collezione di leggi di controllo. E' il punto in cui la teoria del controllo viene resa operativa nella pratica, sui due modelli di rover diversi, ciascuno con i propri limiti fisici, numerici e sperimentali.

---

## 13. Approfondimento più didattico: dalle equazioni dei modelli alle leggi di controllo

Questa seconda parte del report ha un obiettivo diverso dalla prima:

- non limitarsi a descrivere "cosa fa il codice";
- mostrare i passaggi matematici che collegano i modelli `scout_model_trojnacki` e `scout_model_caracciolo` alle formule dei controllori;

La prima parte del report è utile per:

- architettura software;
- panoramica dei moduli;
- relazioni tra file.

Questa parte invece e' centrata sulla teoria.

### 13.1 Convenzioni di notazione

Per evitare ambiguita', useremo sistematicamente:

- $(x, y, \psi)$ o $(X, Y, \theta)$ per la posa planare;
- $v_x$ per la velocita' longitudinale body;
- $\omega_z$ per la yaw-rate;
- $a_x$ e $\alpha_z$ per accelerazione longitudinale e yaw-acceleration;
- $\omega_i$ per velocita' angolare della ruota $i$;
- $\epsilon_i = \dot \omega_i$ per accelerazione angolare della ruota $i$;
- $i_i$ per la corrente motore della ruota $i$;
- $u_i$ per la tensione motore della ruota $i$;
- $\tau_i$ per la coppia alla ruota $i$.

Per il ramo Caracciolo:

- $\eta_1, \eta_2$ sono le pseudo-velocita' ridotte;
- $\xi$ e' lo stato della dynamic extension;
- $z$ e' l'output di look-ahead;
- $v = [v_1, v_2]^T$ e' l'ingresso virtuale FL;
- $\tau = [\tau_L, \tau_R]^T$ sono le coppie sinistra/destra.

Per rendere ancora piu' esplicita la lettura, conviene associare subito un significato fisico a ciascun simbolo:

- $x$ oppure $X$: posizione del rover lungo l'asse delle ascisse del frame inerziale planare;
- $y$ oppure $Y$: posizione del rover lungo l'asse delle ordinate del frame inerziale planare;
- $\psi$ oppure $\theta$: orientazione del rover nel piano, cioe' l'angolo tra l'asse longitudinale del rover e l'asse $x$ del frame globale;
- $v_x$: velocita' "in avanti" del rover nel proprio frame body;
- $\omega_z$: velocita' di rotazione attorno all'asse verticale uscente dal piano;
- $a_x$: accelerazione "in avanti" nel frame body;
- $\alpha_z$: accelerazione angolare di yaw;
- $\omega_i$: velocita' angolare della ruota $i$, cioe' quanto rapidamente la ruota gira attorno al proprio asse;
- $\epsilon_i$: accelerazione angolare della ruota $i$, cioe' quanto rapidamente cambia $\omega_i$;
- $i_i$: corrente motore associata alla ruota $i$;
- $u_i$: tensione applicata al motore/drive della ruota $i$;
- $\tau_i$: coppia meccanica generata alla ruota $i$.

Nel ramo Caracciolo:

- $\eta_1$ non e' una "coordinata astratta senza significato", ma e' la pseudo-velocita' che governa direttamente la velocita' del punto di look-ahead;
- $\eta_2$ e' la pseudo-velocita' legata alla yaw-rate attraverso la relazione $\eta_2 = -d_0 \omega_z$;
- $d_0$ e' la distanza tra il centro chassis e il punto di look-ahead usato dal modello;
- $\xi$ e' una variabile ausiliaria introdotta dalla dynamic extension per costruire il ramo di feedback linearization.

La cosa importante da tenere a mente e' che i controllori non lavorano tutti sulle stesse variabili:

- Trojnacki lavora molto su ruote, correnti e tensioni;
- Caracciolo lavora molto su pseudo-velocita', punto di look-ahead e, nel ramo FL, su jerk dell'output.

### 13.2 Filosofia dei controller del pacchetto

Tutti i controller del pacchetto possono essere letti come una composizione di due livelli:

1. livello esterno geometrico, che decide "come dovrebbe muoversi il rover";
2. livello interno dinamico/attuativo, che decide "quali coppie/correnti/tensioni servono per realizzare quel moto".

In formula astratta:

```text
errore di traiettoria / path / postura
    -> comando cinematico desiderato
    -> comando dinamico desiderato
    -> attuazione
```

La differenza tra i controllori sta nel modo in cui il secondo blocco viene implementato:

- PD: usa errori diretti;
- computed torque: usa l'inversione del modello;
- backstepping: usa una costruzione ricorsiva Lyapunov;
- adaptive: aggiunge stima online dei parametri;
- feedback linearization: usa inversione esatta della mappa input-output.

Questo elenco, pero', da solo non basta. Dal punto di vista didattico, il punto centrale e' capire come la teoria viene "tradotta" nel progetto.

Per esempio:

- la teoria del computed torque, nella forma piu' pulita, assume un modello nominale perfettamente noto e invertibile;
- la teoria del backstepping assume di poter costruire candidati di Lyapunov lungo una catena feedback ben definita;
- la teoria della feedback linearization assume di stare in una regione dello spazio di stato in cui la matrice di decoupling sia invertibile e ben condizionata.

Nel progetto reale questi presupposti non sono sempre soddisfatti. Per questo il codice aggiunge sistematicamente accorgimenti pratici:

- saturazioni di coppia e tensione;
- filtri sulle derivate dei riferimenti;
- regolarizzazioni delle funzioni di segno;
- hold terminali con isteresi;
- projection, leakage e dead-zone negli adattatori;
- governor e fallback nel ramo FL.

Questo e' il messaggio teorico-ingegneristico piu' importante del pacchetto scout_controllers:

- la teoria spiega la forma della legge;
- il progetto aggiunge cio' che serve per farla funzionare bene su un rover realistico.

---

## 14. Derivazione matematica degli outer loop geometrici

Questa sezione e' importante, perche' gli outer loop di Trojnacki e Caracciolo hanno una struttura quasi identica. Cambia il punto del rover su cui si chiude il tracking:

- nel Trojnacki si lavora sul corpo / riferimento body;
- nel Caracciolo si lavora sul punto di look-ahead $z$.

## 14.1 Errore di traiettoria in coordinate body

Sia:

- $p = [x, y]^T$ la posizione attuale;
- $p_r = [x_r, y_r]^T$ la posizione di riferimento;
- $\psi$ l'heading attuale;
- $\psi_r$ l'heading di riferimento.

Qui conviene fermarsi un istante sul significato geometrico dei simboli:

- $x$ e $y$ sono le coordinate cartesiane del rover nel piano, cioe' rispettivamente posizione lungo l'asse delle ascisse e lungo l'asse delle ordinate del frame globale;
- $x_r$ e $y_r$ sono le coordinate cartesiane del punto che il rover dovrebbe inseguire;
- $\psi$ e' l'angolo di heading del rover, cioe' l'orientazione del suo asse longitudinale rispetto all'asse $x$ del mondo;
- $\psi_r$ e' l'heading desiderato;
- $p_r - p$ e' quindi il vettore che punta dalla posizione attuale alla posizione desiderata.

Il motivo per cui non ci si ferma a usare direttamente $p_r-p$ nel frame globale e' teorico ma anche pratico: il controllore del rover agisce naturalmente su velocita' longitudinali e velocita' angolari del corpo, quindi ha molto piu' senso esprimere l'errore "visto dal rover" piuttosto che "visto dalla mappa".

Definiamo la matrice di rotazione planare:

$$
R(\psi) =
\begin{bmatrix}
\cos\psi & -\sin\psi \\
\sin\psi & \cos\psi
\end{bmatrix}
$$

e l'errore di posizione espresso nel frame body:

$$
\begin{bmatrix}
e_1 \\
e_2
\end{bmatrix}
=
R(\psi)^T
\left(
\begin{bmatrix}
x_r \\
y_r
\end{bmatrix}
-
\begin{bmatrix}
x \\
y
\end{bmatrix}
\right)
$$

L'errore angolare e':

$$
e_3 = \operatorname{wrap}(\psi_r - \psi)
$$

Nel codice questa `wrap` e' realizzata da:

$$
\operatorname{wrap}(\phi) = \operatorname{atan2}(\sin\phi,\cos\phi)
$$

### 14.1.1 Dinamica dell'errore

Supponiamo la cinematica planare body:

$$
\dot x = v \cos\psi,
\qquad
\dot y = v \sin\psi,
\qquad
\dot\psi = \omega
$$

e per il riferimento:

$$
\dot x_r = v_r \cos\psi_r,
\qquad
\dot y_r = v_r \sin\psi_r,
\qquad
\dot\psi_r = \omega_r
$$

Allora la dinamica degli errori body-frame e' la classica:

$$
\dot e_1 = \omega e_2 - v + v_r \cos e_3
$$

$$
\dot e_2 = -\omega e_1 + v_r \sin e_3
$$

$$
\dot e_3 = \omega_r - \omega
$$

Queste tre equazioni sono il punto di partenza teorico del tracking geometrico implementato sia in:

- `geometric_outer_loop_trojnacki.py`
- `caracciolo_geometric_outer_loop.py`

Dal punto di vista fisico:

- $\dot e_1$ dice come evolve l'errore longitudinale, cioe' "quanto il rover e' indietro o avanti" rispetto al riferimento lungo il proprio asse di marcia;
- $\dot e_2$ dice come evolve l'errore laterale, cioe' quanto il rover e' spostato di lato;
- $\dot e_3$ dice come evolve l'errore di orientazione.

Ogni termine ha un significato preciso:

- in $\dot e_1$, il termine $-v$ dice che se il rover avanza in avanti riduce l'errore lungo il proprio asse;
- il termine $v_r \cos e_3$ e' la componente della velocita' di riferimento vista nel frame del rover;
- il termine $\omega e_2$ compare perche' quando il rover ruota, il frame body ruota con lui e quindi l'errore proiettato sul body frame si accoppia con la velocita' angolare;
- in $\dot e_2$, il termine $v_r \sin e_3$ trasforma un errore di heading in errore laterale;
- in $\dot e_3$, la differenza $\omega_r-\omega$ e' semplicemente la differenza tra yaw-rate desiderata e yaw-rate reale.

## 14.2 Legge di tracking di traiettoria

Nel codice compare la legge:

$$
v_{cmd} = v_r \cos e_3 + \lambda_x e_1
$$

$$
\omega_{cmd} = \omega_r + \lambda_y v_r e_2 + \lambda_\psi \sin e_3
$$

dove:

- $\lambda_x = \texttt{lambda\_track\_x}$
- $\lambda_y = \texttt{lambda\_track\_y}$
- $\lambda_\psi = \texttt{lambda\_track\_yaw}$

Questa forma non e' arbitraria. La logica teorica e' la seguente:

- il comando lineare $v_{cmd}$ deve agire soprattutto sull'errore longitudinale $e_1$, quindi contiene un termine stabilizzante diretto $\lambda_x e_1$;
- il comando angolare $\omega_{cmd}$ deve invece agire sia sull'errore di heading $e_3$ sia sull'errore laterale $e_2$, perche' nel veicolo non-olonomo la correzione laterale non avviene "spostandosi di lato" ma cambiando orientazione;
- i termini $v_r \cos e_3$ e $\omega_r$ sono feedforward: servono a riprodurre il moto nominale del riferimento anche quando l'errore e' nullo.

### 14.2.1 Da dove viene questa legge

Prendiamo le equazioni d'errore:

$$
\dot e_1 = \omega e_2 - v + v_r \cos e_3
$$

$$
\dot e_2 = -\omega e_1 + v_r \sin e_3
$$

$$
\dot e_3 = \omega_r - \omega
$$

Sostituiamo $v = v_{cmd}$:

$$
\dot e_1
=
\omega e_2
-
\left(v_r \cos e_3 + \lambda_x e_1\right)
+ v_r \cos e_3
=
-\lambda_x e_1 + \omega e_2
$$

Quindi il termine longitudinale viene direttamente dissipato da $-\lambda_x e_1$.

Ora sostituiamo $\omega = \omega_{cmd}$ in $\dot e_3$:

$$
\dot e_3
=
\omega_r -
\left(
\omega_r + \lambda_y v_r e_2 + \lambda_\psi \sin e_3
\right)
$$

cioe':

$$
\dot e_3 = -\lambda_y v_r e_2 - \lambda_\psi \sin e_3
$$

Questa struttura e' molto importante:

- l'errore di heading viene chiuso direttamente dal termine $-\lambda_\psi \sin e_3$;
- l'errore laterale $e_2$ entra come accoppiamento in $\dot e_3$.

Per piccoli errori angolari:

$$
\sin e_3 \approx e_3, \qquad \cos e_3 \approx 1
$$

e il sistema linearizzato diventa:

$$
\dot e_1 \approx -\lambda_x e_1 + \omega e_2
$$

$$
\dot e_2 \approx -\omega e_1 + v_r e_3
$$

$$
\dot e_3 \approx -\lambda_y v_r e_2 - \lambda_\psi e_3
$$

Da qui si capisce la logica:

- $\lambda_x$ regola l'errore lungo la tangente del moto;
- $\lambda_y$ accoppia errore laterale e yaw control;
- $\lambda_\psi$ fornisce smorzamento di heading.

Questa e' la versione "piccoli errori" della teoria. **Nel codice pero' si preferiscono $\sin e_3$ e $\cos e_3$ al posto della linearizzazione grezza in $e_3$** per due ragioni:

- si mantiene una geometria corretta anche per errori non piccolissimi;
- si evita di introdurre una legge valida solo infinitesimamente vicino alla traiettoria.

### 14.2.2 Nel codice compare anche la derivata del comando

Gli inner loop Trojnacki e Caracciolo non usano solo $(v_{cmd}, \omega_{cmd})$, ma anche:

$$
\dot v_{cmd}, \qquad \dot \omega_{cmd}
$$

Per questo nel codice si differenzia analiticamente la legge:

$$
\dot v_{cmd}
=
a_r \cos e_3
- v_r \sin e_3 \, \dot e_3
+ \lambda_x \dot e_1
$$

$$
\dot \omega_{cmd}
=
\alpha_r
+ \lambda_y (a_r e_2 + v_r \dot e_2)
+ \lambda_\psi \cos e_3 \, \dot e_3
$$

Queste formule sono esattamente quelle presenti nei metodi `_trajectory_body_command_from_signals(...)`.

## 14.3 Legge di path following

Nel path following il problema cambia:

- non si vuole seguire un riferimento temporizzato $(x_r(t), y_r(t))$;
- si vuole seguire una curva geometrica, con proiezione del rover sul path.

### 14.3.1 Proiezione e frame Frenet

Sia $s$ il parametro di path. Si  costruisce un punto proiettato:

$$
p_p = p(s^\star)
$$

dove $s^\star$ e' il progresso che minimizza localmente la distanza tra il rover e il path.

Sia:

$$
t = \frac{p'(s^\star)}{\|p'(s^\star)\|}
$$

la tangente unitaria, e:

$$
n =
\begin{bmatrix}
-t_y \\
t_x
\end{bmatrix}
$$

la normale sinistra.

Definiamo quindi:

$$
\delta = p_p - p
$$

$$
e_t = t^T \delta
$$

$$
e_n = n^T \delta
$$

dove:

- $e_t$ e' l'errore tangenziale;
- $e_n$ e' l'errore laterale.

In termini intuitivi:

- $e_t > 0$ significa che il punto proiettato sul path e' "davanti" al rover lungo la tangente;
- $e_t < 0$ significa che il rover e' andato oltre rispetto al punto di proiezione locale;
- $e_n > 0$ significa che il rover si trova sul lato sinistro del path rispetto alla tangente orientata;
- $e_n < 0$ significa che si trova sul lato destro.

Questa scomposizione e' fondamentale perche' separa due problemi molto diversi:

- recuperare il progresso lungo la curva;
- rientrare trasversalmente verso la curva.

### 14.3.2 Heading desiderato corretto

Non si usa direttamente l'heading della tangente, ma si aggiunge un offset limitato:

$$
\psi_d = \psi_t + \arctan(k_n e_n)
$$

dove:

- $\psi_t = \operatorname{atan2}(t_y,t_x)$
- $k_n = \texttt{k\_path\_lateral}$

La scelta dell'arctan e' fondamentale. Se si usasse:

$$
\psi_d = \psi_t + k_n e_n
$$

per grandi errori laterali si potrebbe chiedere una correzione angolare arbitrariamente grande. Invece:

$$
\arctan(\cdot)
$$

e' limitata e rende la legge molto piu' robusta.

### 14.3.3 Derivata dell'offset

Poiche' serve $\dot \omega_{cmd}$, serve anche $\dot \psi_d$.

Se:

$$
\psi_{off} = \arctan(k_n e_n)
$$

allora:

$$
\dot \psi_{off}
=
\frac{k_n \dot e_n}{1 + (k_n e_n)^2}
$$

che e' esattamente la formula implementata nei file geometrici.

### 14.3.4 Legge di controllo

La legge implementata e':

$$
v_{cmd}
=
v_{nom}\cos(e_\psi)
+ k_t e_t
$$

$$
\omega_{cmd}
=
\dot\psi_d
+ k_h \sin(e_\psi)
$$

dove:

- $e_\psi = \psi_d - \psi$
- $k_t = \texttt{k\_path\_tangent}$
- $k_h = \texttt{k\_path\_heading}$

Interpretazione:

- il rover continua a progredire lungo il path con velocita' nominale $v_{nom}$;
- corregge la distanza tangenziale con $k_t e_t$;
- corregge l'heading con $k_h \sin(e_\psi)$.

Il termine $\cos(e_\psi)$ davanti a $v_{nom}$ ha un significato molto pratico: se il rover e' molto mal orientato rispetto al path, non conviene insistere nel farlo avanzare con piena velocita' lungo la tangente, perche' questo peggiorerebbe l'errore laterale. Moltiplicando per $\cos(e_\psi)$ si riduce automaticamente la componente di avanzamento quando l'orientazione e' scorretta.

Anche il termine $\sin(e_\psi)$ in $\omega_{cmd}$ non e' una scelta estetica. Per piccoli errori vale $\sin(e_\psi)\approx e_\psi$, ma per errori piu' grandi il seno mantiene una legge periodica e limitata, quindi piu' robusta numericamente e geometricamente piu' coerente.

### 14.3.5 Path smoothing e governor

Nel Trojnacki il file `geometric_outer_loop_trojnacki.py` mantiene anche una memoria di `path_progress_hint`.

Nel Caracciolo FL il governor fa qualcosa di concettualmente analogo ma ancora piu' importante: rallenta il `progress_rate` nominale se il sistema si avvicina a una regione in cui la FL e' mal condizionata.

Questa non e' una correzione teorica "da paper", ma una correzione ingegneristica pratica per rendere l'algoritmo robusto.

## 14.4 Regolazione di postura in coordinate polari

Il posture control usa variabili polari standard.

Sia:

$$
dx = x_r - x, \qquad dy = y_r - y
$$

$$
\rho = \sqrt{dx^2 + dy^2}
$$

$$
\gamma = \operatorname{atan2}(dy,dx)
$$

$$
\alpha = \operatorname{wrap}(\gamma - \psi)
$$

$$
\beta = \operatorname{wrap}(\psi_r - \gamma)
$$

Nel ramo Caracciolo compare anche il simbolo $\phi$ come errore terminale di heading; geometricamente svolge lo stesso ruolo del termine finale di allineamento.

Il significato delle variabili polari e' il seguente:

- $\rho$ e' la distanza euclidea dal goal;
- $\gamma$ e' la direzione del segmento che unisce il rover al goal;
- $\alpha$ misura di quanto il rover deve ruotare per "puntare" verso il target;
- $\beta$ misura l'errore di orientazione finale desiderata una volta che il rover sara' arrivato in prossimita' del target.

Queste coordinate sono molto piu' adatte del semplice errore cartesiano quando il problema non e' "seguire una traiettoria in marcia" ma "raggiungere e orientarsi su una posa finale".

### 14.4.1 Cinematica delle coordinate polari

Per un modello unicycle-like:

$$
\dot \rho = -v \cos\alpha
$$

$$
\dot \alpha = \frac{v}{\rho}\sin\alpha - \omega
$$

$$
\dot \beta = -\frac{v}{\rho}\sin\alpha
$$

Queste tre equazioni sono le formule usate implicitamente dal codice per costruire:

- `rho_dot`
- `alpha_dot`
- `beta_dot`

### 14.4.2 Legge di controllo

La legge implementata e':

$$
v_{cmd} = k_1 \rho \cos\alpha
$$

$$
\omega_{geom} = k_{yaw}\alpha - \lambda \beta
$$

Questa e' la classica struttura go-to-pose:

- $\rho$ forza il rover ad andare verso il target;
- $\alpha$ corregge l'orientamento verso il target;
- $\beta$ controlla l'orientazione finale una volta arrivati.

### 14.4.3 Blending sul terminal yaw

Vicino al goal si introduce un blending:

$$
\omega_{cmd}
=
(1-b)\omega_{geom}
+ b\,k_{yaw}\,e_{yaw}
$$

dove:

$$
b = \operatorname{clip}\left(1 - \frac{\rho}{r_{blend}}, 0, 1\right)
$$

Questo termine non nasce dalla teoria classica del posture control, ma da una osservazione pratica:

- lontano dal goal conviene usare la legge polare;
- molto vicino al goal conviene dare piu' peso all'errore di yaw finale diretto.

---

## 15. Derivazioni dettagliate dei controllori Trojnacki

## 15.1 Dal modello Trojnacki al riferimento ruota

Dal modello Trojnacki, le velocita' longitudinali sinistra/destra si leggono dalla cinematica planare:

$$
v_{l} = v_{Rx} - \frac{W}{2}\omega_z
$$

$$
v_{r} = v_{Rx} + \frac{W}{2}\omega_z
$$

che sono la versione a due lati della Eq. (6) del pacchetto `scout_model_trojnacki`.

Poiche' la velocita' tangenziale di una ruota e':

$$
v = r_i \omega_i
$$

si ottiene:

$$
\omega_{l,ref} = \frac{v_l}{r_i},
\qquad
\omega_{r,ref} = \frac{v_r}{r_i}
$$

e il bridge replica questi valori sulle ruote anteriore e posteriore dello stesso lato.

Analogamente, differenziando:

$$
\alpha_{l,ref} = \frac{\dot v_l}{r_i},
\qquad
\alpha_{r,ref} = \frac{\dot v_r}{r_i}
$$

si ottengono i riferimenti `wheel_alpha_ref`.

Questa conversione e' la cerniera matematica tra outer loop body-level e inner loop wheel-level.

Qui i simboli hanno un significato fisico preciso:

- $v_{Rx}$ e' la velocita' longitudinale del corpo nel frame del rover;
- $\omega_z$ e' la velocita' angolare di yaw attorno all'asse verticale;
- $W$ e' la carreggiata equivalente, cioe' la distanza laterale tra i due lati del rover;
- $v_l$ e $v_r$ sono le velocita' lineari dei lati sinistro e destro;
- $\omega_{l,ref}$ e $\omega_{r,ref}$ sono le velocita' angolari ruota che realizzano quelle velocita' lineari.

Questa e' l'applicazione concreta della teoria skid-steer: una traslazione pura corrisponde a ruote sinistra e destra uguali, mentre una rotazione pura corrisponde a ruote uguali e opposte in senso differenziale.

## 15.2 `joint_pd_trojnacki`: derivazione

### 15.2.1 Variabili di errore

Il controllore integra internamente:

$$
\theta_{ref}(k+1) \approx \theta_{ref}(k) + \omega_{ref}(k)\Delta t
$$

e misura:

$$
e_\theta = \theta_{ref} - \theta
$$

$$
e_\omega = \omega_{ref} - \omega
$$

### 15.2.2 Legge di controllo

La legge usata e':

$$
\tau_{cmd} = k_\theta e_\theta + k_\omega e_\omega
$$

con:

- $k_\theta = \texttt{k\_joint\_theta}$
- $k_\omega = \texttt{k\_joint\_omega}$

Questa legge si puo' vedere come una servo law classica per ciascuna ruota.

### 15.2.3 Significato teorico

Se localmente la ruota fosse un doppio integratore ideale:

$$
\dot \theta = \omega,
\qquad
I_W \dot \omega = \tau
$$

allora una legge PD su $(\theta,\omega)$ e' la scelta piu' naturale per imporre convergenza del tracking ruota.

Il punto chiave e' che:

- il modello completo Trojnacki e' molto piu' complesso di un doppio integratore;
- ma in questo controllore si sceglie volontariamente di ignorare il modello nel livello ruota e usare solo feedback diretto.

Per questo e' utile anche come semplice riferimento sperimentale: mostra cosa si ottiene "senza inversione del modello".

Dal punto di vista ingegneristico questo controller serve anche come benchmark: se un controllore molto piu' sofisticato non migliora in modo apprezzabile rispetto a questo baseline, allora la complessita' aggiunta non si sta traducendo in un beneficio reale.

## 15.3 `computed_torque_trojnacki`: derivazione dalle Eq. (25)-(29)

### 15.3.1 Equazione di rotazione della ruota

Dal pacchetto `scout_model_trojnacki/wheel_dynamics.py`, Eq. (25)-(27):

$$
I_{Wy}\,\epsilon_i
=
\tau_i
- F_{Aix} r_i
- F_{Aiz} r_i f_r \operatorname{sgn}(\omega_i)
$$

Nel codice il segno e' regolarizzato:

$$
\operatorname{sgn}(\omega_i)
\approx
\tanh(k_s \omega_i)
$$

Quindi la dinamica usata dal controllore diventa:

$$
I_{Wy}\,\epsilon_i
=
\tau_i
- F_{Aix} r_i
- F_{Aiz} r_i f_r \tanh(k_s \omega_i)
$$

### 15.3.2 Inversione della dinamica

Se vogliamo imporre una accelerazione desiderata $\epsilon_{i,cmd}$, basta risolvere per $\tau_i$:

$$
\tau_i
=
I_{Wy}\,\epsilon_{i,cmd}
+ F_{Aix} r_i
+ F_{Aiz} r_i f_r \tanh(k_s \omega_i)
$$

Questa e' esattamente la formula implementata in `_regularized_inverse_wheel_dynamics(...)`.

### 15.3.3 Da dove arriva $\epsilon_{i,cmd}$

Il computed torque Trojnacki non inventa $\epsilon_{i,cmd}$ da zero:

- l'outer loop produce un riferimento body;
- il bridge produce $\omega_{ref}$ e $\alpha_{ref}$;
- l'inner loop corregge il tracking con guadagni `k_ct_*`.

Il risultato e' una accelerazione ruota desiderata che contiene:

1. feedforward cinematico;
2. correzione proporzionale/derivativa sulla ruota.

La lettura teorica corretta e' quindi: il computed torque non sostituisce l'outer loop, ma lo presuppone. L'outer loop risolve il problema geometrico del "dove andare"; il computed torque risolve il problema dinamico del "quale sforzo ruota serve per ottenere proprio quella accelerazione ruota".

### 15.3.4 Passaggio coppia -> corrente

Dalla Eq. (28)-(29) del drive:

$$
\tau_i = \eta_d n_d k_m i_i
$$

quindi:

$$
i_{ref} =
\frac{\tau_{cmd}}{\eta_d n_d k_m}
$$

Questa e' la formula implementata da `eq_29_inverse_current(...)`.

### 15.3.5 Passaggio corrente -> tensione

Dalla Eq. (28):

$$
L_d \frac{di_i}{dt}
=
u_i - R_d i_i - k_e n_d \omega_i
$$

si ricava:

$$
u_i =
L_d \frac{di_i}{dt}
+ R_d i_i
+ k_e n_d \omega_i
$$

Questa e' la formula implementata da `eq_29_inverse_voltage(...)`.

### 15.3.6 Perche' il filtro sulla derivata di corrente

Se si usasse direttamente:

$$
\dot i_{ref} \approx \frac{i_{ref}(k)-i_{ref}(k-1)}{\Delta t}
$$

si otterrebbero picchi numerici molto aggressivi. Il codice usa invece una dinamica del primo ordine:

$$
\dot i_{ref}
=
k_{current\_reference}(i_{ref,raw} - i_{filter})
$$

cioe' un filtro passa-basso dinamico sul riferimento.

## 15.4 `backstepping_trojnacki`: derivazione ricorsiva

## 15.4.1 Primo livello ricorsivo: superficie ruota

Definiamo:

$$
z_1 = \omega_{ref} - \omega
$$

e una funzione candidata di Lyapunov sul livello ruota:

$$
V_1 = \frac{1}{2} p_w z_1^T z_1
$$

dove:

$$
p_w = \texttt{p\_bs\_wheel}
$$

La sua derivata e':

$$
\dot V_1 = p_w z_1^T (\dot \omega_{ref} - \dot \omega)
$$

Se chiamiamo:

$$
\epsilon = \dot \omega
$$

e se vogliamo usare $\epsilon$ come controllo virtuale, scegliamo:

$$
\epsilon_{cmd}
=
\alpha_{ref}
+ \frac{k_w z_1 - c_{body}}{p_w}
$$

dove:

- $k_w = \texttt{k\_bs\_wheel}$
- $c_{body}$ e' il termine di accoppiamento che trasferisce il contributo Lyapunov del livello body nel livello ruote.

Per capire davvero da dove nasce $c_{body}$ bisogna fare un passo indietro. Il primo livello ricorsivo non nasce dalla sola Lyapunov ruota $V_1$: nasce dalla somma di due idee:

1. prima si progetta un livello esterno body-level, come se la pseudovelocita' del rover fosse direttamente comandabile;
2. poi si riconosce che nel rover reale la pseudovelocita' non e' comandata direttamente, ma passa attraverso le velocita' ruota.

Questa e' la vera logica del backstepping nel progetto.

### 15.4.1.1 Primo passo concettuale: il livello body come sistema virtualmente attuato

Nel controllore Trojnacki il livello esterno lavora nelle coordinate di pseudovelocita':

$$
\nu =
\begin{bmatrix}
v_{Rx} \\
-\omega_z
\end{bmatrix}
$$

L'idea del backstepping e' questa: si immagina prima un sistema ideale in cui $\nu$ sia direttamente assegnabile. In quel sistema ideale si costruisce una legge body-level stabilizzante

$$
\nu_{ref} = \gamma(e)
$$

dove $e$ raccoglie l'errore di traiettoria, path o postura.

In teoria, questo primo passo richiede una funzione di Lyapunov esterna $V_{body}(e)$ tale che, scegliendo $\nu = \nu_{ref}$, la sua derivata diventi negativa o almeno seminegativa:

$$
\dot V_{body}(e) \le -W_{body}(e)
$$

con $W_{body}(e) \ge 0$.

Nel progetto questa Lyapunov body-level non e' rappresentata sempre nello stesso modo:

- nel ramo `posture_lyapunov` e' resa molto piu' esplicita, infatti il codice salva anche i termini scalari tipo $\frac12 \rho^2$, $\frac12 \phi^2$, $\frac12 \lambda \beta^2$;
- nei rami `trajectory_lyapunov` e `path`, invece, il codice non conserva l'intera formula scalare di $V_{body}$, ma conserva direttamente la sola quantita' che serve al backstepping ricorsivo, cioe' il coefficiente con cui il comando body entra in $\dot V_{body}$.

Questo coefficiente e' precisamente il vettore che nel report chiamiamo:

$$
g_{body}(e)
$$

cioe' la quantita' tale che, in forma locale o semplificata,

$$
\dot V_{body}(e)
=
-W_{body}(e) + g_{body}(e)^T\left(\nu - \nu_{ref}\right)
$$

Questa scrittura e' la piu' importante da capire: dice che se la pseudovelocita' reale coincidesse con quella desiderata, il livello body sarebbe gia' stabilizzato; se invece $\nu \neq \nu_{ref}$, compare un termine residuo proporzionale al mismatch tra pseudovelocita' reale e pseudovelocita' desiderata.

Per i modi `trajectory` e `path`, il codice usa concretamente:

$$
g_{body}(e)
=
\begin{bmatrix}
-e_1 \\
yaw\_scale \, \sin e_3
\end{bmatrix}
$$

che e' esattamente la quantita' restituita da `_generic_lyapunov_gradient_term(...)`.

Per il modo `posture`, il codice usa invece un gradiente piu' ricco, costruito esplicitamente nella branch di postura e salvato in `lyapunov_gradient_nu`.

### 15.4.1.2 Secondo passo concettuale: nel rover reale $\nu$ non e' un ingresso diretto

Nel rover reale la pseudovelocita' body non e' un ingresso indipendente. Essa dipende dalle velocita' angolari delle quattro ruote:

dove:

- $\nu = [v_{Rx},\; -\omega_z]^T$ e' il vettore di pseudovelocita' body usato dal controllore;
- $\omega_w \in \mathbb{R}^4$ e' il vettore delle velocita' angolari delle quattro ruote;
- $J \in \mathbb{R}^{2 \times 4}$ e' la Jacobiana della mappa skid-steer che collega ruote e pseudovelocita' body:

$$
\nu = J \omega_w
$$

Inoltre il bridge/outer loop costruisce una velocita' ruota di riferimento $\omega_{ref}$ tale che, idealmente:

$$
\nu_{ref} = J \omega_{ref}
$$

Definendo la superficie ruota:

$$
z_1 = \omega_{ref} - \omega_w
$$

si ricava immediatamente:

$$
\omega_w = \omega_{ref} - z_1
$$

e quindi:

$$
\nu
=
J \omega_w
=
J(\omega_{ref} - z_1)
=
\nu_{ref} - J z_1
$$

Questo e' il passaggio cruciale: l'errore ruota $z_1$ genera automaticamente un errore sulla pseudovelocita' body.

Sostituendo questa relazione nella derivata Lyapunov body-level:

$$
\dot V_{body}(e)
\le
-W_{body}(e)
+ g_{body}(e)^T \left(\nu - \nu_{ref}\right)
$$

si ottiene:

$$
\dot V_{body}(e)
\le
-W_{body}(e)
+ g_{body}(e)^T (-J z_1)
$$

cioe':

$$
\dot V_{body}(e)
\le
-W_{body}(e)
- \left(J^T g_{body}(e)\right)^T z_1
$$

Ed ecco finalmente da dove nasce il termine di accoppiamento:

$$
c_{body} := J^T g_{body}(e)
$$

Nel codice questa quantita' appare concretamente come:

$$
wheel\_coupling = J^T g_{body}(e)
$$

Questa e' la forma rigorosa che descrive cio' che fa il codice. La scrittura piu' abbreviata

$$
c_{body} = J^T \nabla_\nu V_{body}
$$

e' solo una scorciatoia intuitiva. Il significato corretto e':

- si parte da una Lyapunov esterna $V_{body}$;
- si guarda come il mismatch della pseudovelocita' entra nella sua derivata;
- il coefficiente di quel mismatch e' $g_{body}(e)$;
- quel coefficiente viene riportato nello spazio ruote tramite $J^T$.

### 15.4.1.3 Terzo passo concettuale: perche' il controllo virtuale deve contenere proprio $c_{body}$

Adesso si capisce perche' $V_1$ da sola non basta. Se nel livello body compare il termine

$$
-c_{body}^T z_1
$$

allora il livello ruota deve generare il termine opposto, altrimenti la derivata della Lyapunov complessiva non si chiude.

Infatti:

$$
\dot V_1 = p_w z_1^T(\dot \omega_{ref} - \dot \omega)
= p_w z_1^T(\alpha_{ref} - \epsilon)
$$

Se ora scegliamo il controllo virtuale nella forma:

$$
\epsilon_{cmd}
=
\alpha_{ref} + \frac{k_w z_1 - c_{body}}{p_w}
$$

allora:

$$
\alpha_{ref} - \epsilon_{cmd}
=
-\frac{k_w}{p_w} z_1 + \frac{1}{p_w} c_{body}
$$

e quindi:

$$
\dot V_1
=
-k_w z_1^T z_1 + z_1^T c_{body}
$$

Ora i due termini si compensano perfettamente:

$$
\dot V_{body} + \dot V_1
\le
-W_{body}(e) - k_w \|z_1\|^2
$$

Questa e' la vera ragione teorica per cui il controllo virtuale viene scritto in quel modo. Non e' una forma scelta "perche' funziona" o "perche' lo dice il paper": e' la forma minima necessaria per cancellare il cross-term che nasce quando si passa dal livello body virtuale al livello ruota reale.

Sostituendo:

$$
\dot z_1 = \alpha_{ref} - \epsilon
$$

e assumendo $\epsilon = \epsilon_{cmd}$:

$$
\dot z_1 = -\frac{k_w}{p_w} z_1 + \frac{1}{p_w} c_{body}
$$

Quindi:

$$
\dot V_1 = -k_w z_1^T z_1 + z_1^T c_{body}
$$

Quindi:

- il termine $-k_w z_1^T z_1$ dissipa l'errore ruota;
- il termine $z_1^T c_{body}$ non e' "rumore teorico", ma il termine necessario per compensare il contributo body-level appena derivato;
- dopo questa compensazione, il secondo livello ricorsivo dovra' occuparsi solo del nuovo accoppiamento introdotto dalla dinamica di corrente.

## 15.4.2 Secondo livello ricorsivo: corrente motore

La dinamica ruota dipende dalla corrente tramite la coppia motore:

$$
\tau_i = \eta_d n_d k_m i_i
$$

e quindi, linearizzando il canale di accelerazione ruota,

$$
\epsilon \approx a i + d(x)
$$

con:

$$
a =
\frac{\eta_d n_d k_m}{I_{Wy}}
$$

Definiamo l'errore di corrente:

$$
z_2 = i_{ref} - i
$$

e un Lyapunov esteso:

$$
V_2 = V_1 + \frac{1}{2} p_i z_2^T z_2
$$

dove:

$$
p_i = \texttt{p\_bs\_current}
$$

La legge del codice e':

$$
\dot i_{cmd}
=
\dot i_{ref}
+ \frac{k_i z_2 + p_w a z_1}{p_i}
$$

con:

$$
k_i = \texttt{k\_bs\_current}
$$

### 15.4.2.1 Perche' compare il termine $p_w a z_1$

Anche qui il punto fondamentale e' non saltare il ragionamento intermedio. Il termine $p_w a z_1$ non viene "aggiunto per esperienza": nasce in modo obbligato quando il controllo virtuale del livello ruota non e' piu' applicabile direttamente e deve essere realizzato attraverso la corrente.

### 15.4.2.1.1 Primo fatto: la corrente realizza solo indirettamente il controllo virtuale $\epsilon_{cmd}$

Nel primo livello abbiamo progettato una accelerazione ruota virtuale desiderata:

$$
\epsilon_{cmd}
=
\alpha_{ref}
+ \frac{k_w z_1 - c_{body}}{p_w}
$$

Questa legge sarebbe direttamente applicabile solo se $\epsilon$ fosse un ingresso del sistema. Ma nel rover reale $\epsilon$ non e' un ingresso: dipende dalla coppia motore, e quindi dalla corrente.

Dal modello ruota + drive, fissati gli altri termini dinamici nel termine aggregato $d(x)$, si ottiene una relazione del tipo:

$$
\epsilon = a i + d(x)
$$

con:

$$
a =
\frac{\eta_d n_d k_m}{I_{Wy}}
$$

Il significato fisico di $a$ e' molto chiaro:

- $k_m$ converte corrente in coppia motore;
- $n_d$ e $\eta_d$ riportano questa coppia lato ruota;
- $I_{Wy}$ converte la coppia risultante in accelerazione angolare ruota.

Quindi $a$ e' il guadagno effettivo corrente $\rightarrow$ accelerazione ruota.

### 15.4.2.1.2 Secondo fatto: se la corrente reale non coincide con quella desiderata, riappare un errore nel livello ruota

Il livello ruota costruisce implicitamente una corrente di riferimento $i_{ref}$ tale che, idealmente,

$$
\epsilon_{cmd} = a i_{ref} + d(x)
$$

Definendo l'errore di corrente:

$$
z_2 = i_{ref} - i
$$

si ha:

$$
i = i_{ref} - z_2
$$

e quindi:

$$
\epsilon = a(i_{ref} - z_2) + d(x)
=
\epsilon_{cmd} - a z_2
$$

Questo e' il passaggio decisivo. Significa che l'errore di corrente non resta confinato nel sottosistema elettrico, ma risale verso l'alto e perturba direttamente la dinamica dell'errore ruota.

Infatti:

$$
z_1 = \omega_{ref} - \omega
\qquad\Longrightarrow\qquad
\dot z_1 = \alpha_{ref} - \epsilon
$$

Sostituendo $\epsilon = \epsilon_{cmd} - a z_2$:

$$
\dot z_1
=
\alpha_{ref} - \epsilon_{cmd} + a z_2
$$

Poiche' dal primo livello vale

$$
\alpha_{ref} - \epsilon_{cmd}
=
-\frac{k_w}{p_w} z_1 + \frac{1}{p_w} c_{body}
$$

si ottiene:

$$
\dot z_1
=
-\frac{k_w}{p_w} z_1 + \frac{1}{p_w} c_{body} + a z_2
$$

Ora calcoliamo la derivata di $V_1$:

$$
\dot V_1
=
p_w z_1^T \dot z_1
=
-k_w z_1^T z_1 + z_1^T c_{body} + p_w a z_1^T z_2
$$

Ecco finalmente da dove nasce il termine:

$$
p_w a z_1^T z_2
$$

Non e' un termine scelto arbitrariamente. E' il nuovo cross-term introdotto dal fatto che il livello ruota viene realizzato attraverso il livello corrente.

### 15.4.2.1.3 Terzo fatto: il livello corrente deve cancellare proprio quel cross-term

Per questo si estende la Lyapunov a:

$$
V_{tot,2}
=
V_{body} + V_1 + \frac{1}{2} p_i z_2^T z_2
$$

e si usa come nuovo ingresso virtuale la derivata di corrente $\dot i$.

Poiche':

$$
z_2 = i_{ref} - i
$$

si ha:

$$
\dot z_2 = \dot i_{ref} - \dot i
$$

Se ora scegliamo:

$$
\dot i_{cmd}
=
\dot i_{ref}
+ \frac{k_i z_2 + p_w a z_1}{p_i}
$$

allora:

$$
\dot z_2
=
-\frac{k_i}{p_i} z_2 - \frac{p_w a}{p_i} z_1
$$

e quindi la derivata del termine elettrico della Lyapunov e':

$$
\frac{d}{dt}\left(\frac{1}{2} p_i z_2^T z_2\right)
=
p_i z_2^T \dot z_2
=
-k_i z_2^T z_2 - p_w a z_2^T z_1
$$

cioe':

$$
p_i z_2^T \dot z_2
=
-k_i \|z_2\|^2 - p_w a z_1^T z_2
$$

Questo termine cancella esattamente il cross-term positivo che arrivava da $\dot V_1$.

Di conseguenza:

$$
\dot V_{tot,2}
\le
-W_{body}(e)
-k_w \|z_1\|^2
-k_i \|z_2\|^2
$$

almeno nel modello nominale usato dal backstepping.

Questa e' la ragione esatta per cui nella legge della corrente compare proprio:

$$
\frac{p_w a z_1}{p_i}
$$

Il termine:

- contiene $a$ perche' il legame tra corrente ed errore ruota passa attraverso il guadagno di attuazione corrente $\rightarrow$ accelerazione;
- contiene $p_w$ perche' il cross-term nasce dalla derivata del livello Lyapunov ruota, che e' pesato proprio da $p_w$;
- moltiplica $z_1$ perche' e' l'errore del livello immediatamente superiore che il livello corrente deve sostenere.

In forma molto sintetica: il livello corrente "vede" il problema del livello ruota attraverso il termine $p_w a z_1$, e per questo la sua legge deve contenerlo esplicitamente.

## 15.4.3 Ricostruzione della tensione

Una volta scelta la derivata di corrente desiderata, la tensione e':

$$
u =
L_d \dot i_{cmd}
+ R_d i
+ k_e n_d \omega
$$

cioe' inversione esatta del sottosistema elettrico.

### 15.4.3.1 Da quale modello elettrico si parte

Il livello piu' interno del controllore usa il modello elettrico del drive DC presente in `drive_unit.py`:

$$
L_d \dot i = u - R_d i - k_e n_d \omega
$$

dove:

- $u$ e' la tensione applicata al motore;
- $i$ e' la corrente di armatura;
- $L_d$ e' l'induttanza equivalente del drive;
- $R_d$ e' la resistenza equivalente del drive;
- $k_e n_d \omega$ e' il termine di back-EMF riportato lato ruota, cioe' la tensione "indotta" dalla rotazione del motore/trasmissione.

Questa equazione dice una cosa fisicamente molto importante: non tutta la tensione applicata va ad aumentare la corrente.

Una parte della tensione:

- viene spesa nella caduta resistiva $R_d i$;
- una parte viene "mangiata" dalla back-EMF $k_e n_d \omega$;
- solo la parte residua accelera davvero la corrente attraverso l'induttanza $L_d$.

### 15.4.3.2 Perche' qui si puo' fare un'inversione esatta

A differenza dei livelli piu' esterni, questo sottosistema e' affine e scalare canale-per-canale rispetto all'ingresso $u$. Percio', una volta scelto il comando desiderato sulla derivata di corrente

$$
\dot i_{cmd}
$$

si puo' risolvere algebricamente l'equazione rispetto a $u$:

$$
L_d \dot i_{cmd} = u - R_d i - k_e n_d \omega
$$

da cui:

$$
u
=
L_d \dot i_{cmd}
+ R_d i
+ k_e n_d \omega
$$

Questo e' esattamente cio' che implementa `eq_29_inverse_voltage(...)`.

Il significato dei tre termini e' molto chiaro:

- $L_d \dot i_{cmd}$ e' la tensione "dinamica" necessaria a ottenere la variazione di corrente voluta;
- $R_d i$ compensa la caduta ohmica istantanea;
- $k_e n_d \omega$ compensa la contro-elettromotrice dovuta alla rotazione.

Quindi il controllore non sta dicendo genericamente "alza la tensione": sta calcolando quanta tensione serve per:

1. sostenere la corrente gia' presente nel circuito;
2. vincere la back-EMF alla velocita' attuale;
3. imporre in piu' la derivata di corrente desiderata dal backstepping.

### 15.4.3.3 Verifica per sostituzione: perche' questa formula realizza davvero $\dot i_{cmd}$

La verifica matematica e' immediata ma molto istruttiva. Se applichiamo:

$$
u
=
L_d \dot i_{cmd}
+ R_d i
+ k_e n_d \omega
$$

nella dinamica elettrica

$$
L_d \dot i = u - R_d i - k_e n_d \omega
$$

otteniamo:

$$
L_d \dot i
=
\left(L_d \dot i_{cmd} + R_d i + k_e n_d \omega\right)
- R_d i - k_e n_d \omega
$$

cioe':

$$
L_d \dot i = L_d \dot i_{cmd}
$$

e quindi:

$$
\dot i = \dot i_{cmd}
$$

Questo e' il punto centrale: il livello tensione non introduce una nuova legge di feedback indipendente, ma realizza esattamente la dinamica di corrente che il secondo livello di backstepping ha gia' progettato.

Di conseguenza, nel modello nominale non saturo, il livello corrente si chiude esattamente come desiderato:

$$
\dot z_2 = \dot i_{ref} - \dot i
=
\dot i_{ref} - \dot i_{cmd}
$$

e tutta la derivazione Lyapunov del paragrafo precedente resta coerente fino al comando reale $u$.

### 15.4.3.4 Collegamento diretto col codice

Nel codice, questo passaggio avviene cosi':

1. si costruisce `current_rate_cmd`, che corrisponde a $\dot i_{cmd}$;
2. si chiama `eq_29_inverse_voltage(di_i_dt=current_rate_cmd, i_i=current, omega_id=wheel_omega)`;
3. si ottiene `voltage_cmd_raw`, cioe' la tensione nominale che realizzerebbe esattamente la dinamica desiderata del sottosistema elettrico.

Quindi la catena concettuale completa e':

```text
z1
    -> legge di backstepping sul livello corrente
    -> dot i_cmd
    -> inversione esatta del modello elettrico
    -> u
```

### 15.4.3.5 Accorgimento pratico del progetto: saturazione della tensione

Nel progetto reale il codice non applica sempre direttamente `voltage_cmd_raw`. Dopo l'inversione, infatti, il comando viene saturato:

$$
u_{applied} = \operatorname{clip}(u_{raw}, -u_{max}, u_{max})
$$

Questo significa che l'uguaglianza esatta

$$
\dot i = \dot i_{cmd}
$$

vale pienamente solo nel caso nominale non saturo. Se la tensione richiesta supera il limite fisico disponibile:

- il sottosistema elettrico non puo' piu' realizzare esattamente la derivata di corrente desiderata;
- la derivazione Lyapunov resta la guida di progetto nominale;
- ma il comportamento reale viene inevitabilmente modificato dal vincolo attuativo.

Questa e' una delle differenze piu' importanti tra teoria pura e implementazione ingegneristica:

- la teoria ricorsiva costruisce il comando nominale corretto;
- il software deve poi rispettare i limiti di tensione del sistema fisico.

### 15.4.3.6 Significato complessivo del livello tensione

Il livello tensione, quindi, non e' un "ulteriore controllore" separato dagli altri, ma l'ultimo anello di realizzazione della catena ricorsiva:

- il livello body decide quale pseudovelocita' serve;
- il livello ruota decide quale accelerazione ruota serve;
- il livello corrente decide quale derivata di corrente serve;
- il livello tensione calcola la tensione che rende fisicamente possibile quella derivata di corrente.

Per questo il passaggio da $\dot i_{cmd}$ a $u$ e' un'inversione di modello, non una legge euristica. In questo punto il backstepping si appoggia direttamente alla struttura fisica del circuito elettrico del drive.

### 15.4.4 Significato della catena completa

Il controllore realizza quindi:

```text
errore body
    -> gradiente Lyapunov
    -> superficie ruota z1
    -> superficie corrente z2
    -> tensione
```

Il motivo per cui il backstepping e' particolarmente naturale nel Trojnacki e' che il modello possiede davvero una struttura a cascata:

- il comando reale e' la tensione $u$;
- la tensione governa la corrente $i$;
- la corrente governa la coppia motore $\tau$;
- la coppia governa l'accelerazione ruota $\epsilon$;
- l'accelerazione ruota governa la velocita' ruota $\omega$;
- la velocita' ruota governa infine il moto del rover.

Quando una struttura del genere esiste, il backstepping permette di costruire una stabilizzazione progressiva livello per livello, invece di tentare una singola inversione globale piu' fragile.

## 15.5 `adaptive_backstepping_trojnacki`: derivazione della stima elettrica

Il file `adaptive_backstepping_trojnacki.py` contiene in realta' due famiglie adattative:

1. un ramo meccanico a 3 parametri, costruito sul regressore di coppia ruota;
2. un ramo elettrico a 2 parametri, costruito sul livello corrente/tensione del drive.

La classe pubblica esportata dal pacchetto,

```text
AdaptiveBacksteppingTrojnackiController
```

usa il secondo ramo, cioe' quello elettrico con vettore adattato:

$$
\theta =
\begin{bmatrix}
R_d \\
k_e n_d
\end{bmatrix}
$$

La motivazione di questa scelta è riportata sotto. 

### 15.5.1 Perche' il progetto preferisce la regressione elettrica

Dal punto di vista teorico, si potrebbe anche costruire una legge adattativa sui parametri meccanici della ruota o del contatto. Il file infatti contiene ancora questa idea come ramo alternativo. Tuttavia, il controller canonico del progetto sceglie il ramo elettrico per motivi molto concreti:

- l'equazione elettrica del drive e' linearmente parametrizzata in modo pulito;
- i segnali coinvolti (`u`, `i`, `omega`) sono direttamente misurabili o ricostruibili con buona qualita';
- il sottosistema elettrico e' molto meno contaminato dalle incertezze del contatto ruota-terreno;
- i parametri $R_d$ e $k_e n_d$ sono piu' identificabili online rispetto a parametri meccanici immersi in slip, forze di contatto e rolling resistance.

Quindi la scelta progettuale e':

- usare il backstepping nominale per chiudere la catena meccanica;
- usare l'adattamento sul sottosistema elettrico, cioe' nel punto in cui il modello e' piu' lineare, piu' osservabile e piu' robusto per identificazione.

### 15.5.2 Modello elettrico linearmente parametrizzato

Il punto di partenza e' sempre il modello del drive:

$$
L_d \dot i = u - R_d i - k_e n_d \omega
$$

Portando a sinistra il termine noto in $\dot i$, si ottiene:

$$
u - L_d \dot i = R_d i + (k_e n_d)\omega
$$

Definiamo allora il vettore dei parametri incogniti:

$$
\theta =
\begin{bmatrix}
R_d \\
k_e n_d
\end{bmatrix}
$$

e il regressore:

$$
Y =
\begin{bmatrix}
i & \omega
\end{bmatrix}
$$

cosi' che l'equazione diventa:

$$
u - L_d \dot i = Y \theta
$$

Questa e' la forma fondamentale che rende possibile l'adattamento. La dipendenza dai parametri incogniti e' lineare.

Il significato fisico dei due parametri e' questo:

- $R_d$ misura quanta tensione viene persa nella caduta ohmica del circuito;
- $k_e n_d$ misura quanta tensione di back-EMF viene generata dalla rotazione del gruppo motore-trasmissione.

### 15.5.3 Residuo di regressione e uso dei campioni discreti

Nel codice non si usa la derivata continua ideale $\dot i$, ma una stima discreta costruita dai campioni precedenti:

$$
\dot i_{meas} \approx \frac{i_k - i_{k-1}}{\Delta t}
$$

Inoltre il regressore viene costruito usando i campioni precedenti di corrente, velocita' ruota e tensione applicata:

$$
Y_{k-1}
=
\begin{bmatrix}
i_{k-1} & \omega_{k-1}
\end{bmatrix}
$$

$$
y_{k-1}
=
u_{k-1} - L_d \dot i_{meas}
$$

Il residuo di regressione usato nel codice e' quindi:

$$
r_k = y_{k-1} - Y_{k-1}\hat\theta
$$

cioe':

$$
r_k
=
u_{k-1}
- L_d \dot i_{meas}
- Y_{k-1}\hat\theta
$$

Il significato del residuo e' molto intuitivo:

- se il modello stimato spiega bene il comportamento elettrico osservato, allora $r_k$ e' piccolo;
- se il modello stimato spiega male il comportamento osservato, allora $r_k$ e' grande e l'adattatore ha informazione utile per correggere $\hat\theta$.

### 15.5.4 Legge adattativa del ramo elettrico usato dal controller

La struttura teorica di base e' quella di una regressione normalizzata:

$$
\dot{\hat \theta}
\propto
Y^T r
$$

Il codice la realizza in forma discreta e per-canale come:

$$
drive
=
mask \cdot actuation\_gate \cdot \frac{Y^T r}{normalizer}
$$

$$
\dot{\hat\theta} =
\begin{bmatrix}
\gamma_R drive_1 \\
\gamma_E drive_2
\end{bmatrix}
$$

dove:

- $\gamma_R$ e' il guadagno adattativo del canale resistenza;
- $\gamma_E$ e' il guadagno adattativo del canale back-EMF;
- `drive` e' il vettore di "spinta adattativa" effettivamente autorizzata dopo pesatura e normalizzazione.

Nel ramo elettrico, quindi, l'adattamento non e' un blocco separato dal controller: e' una correzione online dei parametri del modello usato per chiudere il livello corrente/tensione.

### 15.5.5 Significato preciso di `mask`

Nel ramo elettrico, `mask` e' un vettore a 2 componenti che pesa quanto ogni canale adattativo debba essere aggiornato:

$$
mask =
\begin{bmatrix}
m_R \\
m_E
\end{bmatrix}
$$

con:

- $m_R$ peso del canale $R_d$;
- $m_E$ peso del canale $k_e n_d$.

Nei casi ordinari:

$$
mask = [1, 1]^T
$$

Negli scenari di identificazione a eccitazione compaiono invece le maschere pesate:

$$
mask_{pc1} = [1,\; \epsilon]^T
$$

$$
mask_{pc2} = [\epsilon,\; 1]^T
$$

con $\epsilon$ positivo ma piccolo.

Il significato pratico e' questo:

- in `pc1` si vuole eccitare soprattutto il canale resistivo, quindi l'aggiornamento di $R_d$ ha priorita';
- in `pc2` si vuole eccitare soprattutto il canale back-EMF, quindi l'aggiornamento di $k_e n_d$ ha priorita';
- il canale secondario non viene mai spento del tutto, cosi' il sistema non perde completamente osservabilita' residua sull'altro parametro.

Quindi `mask` non cambia il modello fisico: cambia quanto l'algoritmo "crede" alle informazioni di ciascun canale durante la campagna di identificazione.

### 15.5.6 Significato preciso di `normalizer`

Nel ramo elettrico il normalizzatore e' per-canale:

$$
normalizer =
\begin{bmatrix}
1 + \sum_k Y_{k,1}^2 \\
1 + \sum_k Y_{k,2}^2
\end{bmatrix}
$$

Nel codice questo corrisponde a:

$$
channel\_normalizer = 1.0 + \sum (regressor * regressor,\; axis=0)
$$

Questa normalizzazione ha un ruolo teorico e numerico molto importante:

- evita che un regressore grande produca aggiornamenti troppo aggressivi;
- rende l'ampiezza dell'aggiornamento meno sensibile alla scala numerica dei segnali;
- aiuta a tenere confrontabili i due canali, anche quando corrente e velocita' hanno ordini di grandezza o eccitazioni diverse.

In modo intuitivo:

- se i segnali del regressore sono deboli, il normalizzatore resta vicino a 1 e l'aggiornamento non viene schiacciato;
- se i segnali del regressore sono molto grandi, il normalizzatore cresce e impedisce un salto troppo brusco dei parametri.

Questa e' una forma pratica di "prudenza adattativa".

### 15.5.7 Significato preciso di `projection`

Dopo aver calcolato un aggiornamento Euler in avanti:

$$
\hat\theta_{cand} = \hat\theta + \Delta t \, \dot{\hat\theta}
$$

il codice non accetta automaticamente il risultato. Prima lo proietta in una regione fisicamente ammissibile:

$$
\hat\theta_{next} = \Pi_{\mathcal{D}}(\hat\theta_{cand})
$$

dove $\mathcal{D}$ e' un box di ammissibilita' del tipo:

$$
R_d^{min} \le \hat R_d \le R_d^{max}
$$

$$
(k_e n_d)^{min} \le \widehat{k_e n_d} \le (k_e n_d)^{max}
$$

Questa proiezione serve a evitare che il processo adattativo produca parametri:

- negativi;
- non fisici;
- numericamente pericolosi per il current loop identificato.

Il vettore diagnostico `projection_active` indica proprio se, in quel passo, almeno un parametro e' stato tagliato sul bordo del dominio ammissibile.

In altre parole, la projection e' un vincolo di realismo fisico e di sicurezza numerica.

### 15.5.8 Significato preciso di `actuation_gate`

Nel ramo elettrico compare anche:

$$
actuation\_gate \in \{0,1\}
$$

che moltiplica direttamente il termine adattativo.

Nel codice:

- `actuation_gate = 1` quando il comando di tensione nominale non e' saturo;
- `actuation_gate = 0` quando la tensione richiesta supera i limiti e viene clipppata.

Il motivo e' molto importante: se l'attuatore e' saturo, il segnale applicato al sistema non corrisponde piu' al modello nominale usato nella regressione. Continuare ad adattare in quella condizione significherebbe "imparare" un errore dovuto alla saturazione, non un errore dovuto ai parametri incogniti.

Quindi `actuation_gate` congela l'identificazione quando il test sui parametri smette di essere pulito.

### 15.5.9 Messaggio teorico-ingegneristico finale

Il ramo adattativo Trojnacki del progetto insegna una lezione molto importante:

- la teoria adattativa pura dice "costruisci una regressione lineare e aggiorna i parametri con un gradiente";
- il progetto reale aggiunge tutto cio' che serve perche' questa idea resti utile anche in presenza di saturazioni, eccitazioni diverse, priorita' di identificazione e vincoli fisici.

Per questo `mask`, `normalizer`, `projection`, `actuation_gate`, non sono dettagli ornamentali: sono il modo in cui la legge adattativa viene resa robusta e usabile nel contesto reale del rover.

---

## 16. Derivazioni dettagliate dei controllori Caracciolo torque-level

## 16.1 Dalla cinematica ridotta al punto di look-ahead

Dal modello ridotto Caracciolo:

$$
\dot X = \cos\theta \,\eta_1 - \sin\theta \,\eta_2
$$

$$
\dot Y = \sin\theta \,\eta_1 + \cos\theta \,\eta_2
$$

$$
\dot\theta = -\frac{\eta_2}{d_0}
$$

Definiamo l'output:

$$
z =
\begin{bmatrix}
X + d_0 \cos\theta \\
Y + d_0 \sin\theta
\end{bmatrix}
$$

Questo punto $z$ non coincide con il centro geometrico del rover. E' un punto virtuale posto a distanza $d_0$ lungo l'asse longitudinale del veicolo. La motivazione teorica e':

- se si controllasse direttamente il centro del rover, la mappa input-output del modello non avrebbe la stessa struttura favorevole;
- scegliendo invece un punto avanzato lungo il corpo, il moto del rover si traduce in una catena di derivate dell'output con struttura adatta alla feedback linearization.

In termini intuitivi, il punto di look-ahead anticipa il moto del rover e rende l'azione di sterzata "visibile" prima nell'output controllato.

### 16.1.1 Derivazione di $\dot z$

Calcoliamo:

$$
\dot z_1 = \dot X - d_0 \sin\theta \,\dot\theta
$$

$$
\dot z_2 = \dot Y + d_0 \cos\theta \,\dot\theta
$$

Sostituendo $\dot X$, $\dot Y$, $\dot\theta$:

$$
\dot z_1
=
\cos\theta \eta_1 - \sin\theta \eta_2
- d_0 \sin\theta\left(-\frac{\eta_2}{d_0}\right)
=
\cos\theta \eta_1
$$

$$
\dot z_2
=
\sin\theta \eta_1 + \cos\theta \eta_2
+ d_0 \cos\theta\left(-\frac{\eta_2}{d_0}\right)
=
\sin\theta \eta_1
$$

quindi:

$$
\dot z =
\begin{bmatrix}
\cos\theta \eta_1 \\
\sin\theta \eta_1
\end{bmatrix}
$$

Questo spiega perche' nel ramo FL la singolarita' cade in $\eta_1 = 0$: se $\eta_1 = 0$, l'output smette di muoversi e la relativa mappa di decoupling perde rango.

### 16.1.2 Derivazione di $\ddot z$

Nel plant esteso vale:

$$
\dot\eta_1 = \xi
$$

e quindi:

$$
\ddot z_1
=
-\sin\theta \dot\theta \eta_1 + \cos\theta \dot\eta_1
=
-\sin\theta\left(-\frac{\eta_2}{d_0}\right)\eta_1 + \cos\theta \xi
$$

cioe':

$$
\ddot z_1
=
\cos\theta \xi + \sin\theta \frac{\eta_1\eta_2}{d_0}
$$

Analogamente:

$$
\ddot z_2
=
\cos\theta \dot\theta \eta_1 + \sin\theta \dot\eta_1
=
\sin\theta \xi - \cos\theta \frac{\eta_1\eta_2}{d_0}
$$

quindi:

$$
\ddot z =
\begin{bmatrix}
\cos\theta \xi + \sin\theta \dfrac{\eta_1\eta_2}{d_0} \\
\sin\theta \xi - \cos\theta \dfrac{\eta_1\eta_2}{d_0}
\end{bmatrix}
$$

Questa e' esattamente la formula che i controller torque-level riusano quando mappano $\dot\eta$ o $\dot\nu$ in accelerazione del look-ahead.

## 16.2 `joint_pd_caracciolo`: 

### 16.2.1 Modello ridotto vincolato

Il modello ridotto Caracciolo puo' essere scritto come:

$$
M_c(x)\,u + h_c(x) = B_c(x)\,\tau
$$

dove:

$$
u =
\begin{bmatrix}
u_1 \\
u_2
\end{bmatrix}
=
\begin{bmatrix}
\dot\eta_1 \\
\dot\eta_2
\end{bmatrix}
$$

Dal file `reduction.py`, la forma esplicita della mappa static feedback e':

$$
longitudinal = m u_1 + \frac{m}{d_0}\eta_2^2 + R_x
$$

$$
yaw\_channel =
\left(m + \frac{I_z}{d_0^2}\right)u_2
- \frac{m}{d_0}\eta_1\eta_2
+ F_y - \frac{M_r}{d_0}
$$

e poi:

$$
\tau_L = -\frac{r d_0}{2t} yaw\_channel + \frac{r}{2} longitudinal
$$

$$
\tau_R = +\frac{r d_0}{2t} yaw\_channel + \frac{r}{2} longitudinal
$$

- $u_1 = \dot\eta_1$ e' l'accelerazione del canale longitudinale ridotto;
- $u_2 = \dot\eta_2$ e' l'accelerazione del canale yaw ridotto;
- `longitudinal` raccoglie lo sforzo necessario a sostenere il moto in avanti del modello ridotto;
- `yaw_channel` raccoglie lo sforzo necessario a sostenere la curvatura / rotazione del moto;
- la coppia finale sinistra/destra si ottiene solo alla fine, combinando una parte comune e una parte differenziale.

In altre parole, il modello Caracciolo non pensa la dinamica come "due ruote indipendenti", ma come:

1. due canali fisicamente significativi del moto ridotto;
2. una successiva allocazione di quegli sforzi nelle due coppie ruota.

### 16.2.1.1 Da dove nascono `longitudinal` e `yaw_channel`

Per capire davvero da dove provengono le due formule del codice, bisogna partire dalla struttura del modello ridotto implementato in `reduction.py`.

Lo stato generalizzato planare del rover e':

$$
q =
\begin{bmatrix}
X \\
Y \\
\theta
\end{bmatrix}
$$

dove:

- $X$ e' la coordinata del centro chassis lungo l'asse $x$ del frame inerziale;
- $Y$ e' la coordinata del centro chassis lungo l'asse $y$ del frame inerziale;
- $\theta$ e' l'angolo di imbardata del rover rispetto al frame inerziale.

Le coordinate ridotte del modello Caracciolo sono:

$$
\eta =
\begin{bmatrix}
\eta_1 \\
\eta_2
\end{bmatrix}
$$

dove:

- $\eta_1$ rappresenta il canale longitudinale della pseudovelocita';
- $\eta_2$ rappresenta il canale yaw della pseudovelocita';
- il moto ammissibile soddisfa la relazione cinematica:

$$
\dot q = S(q)\,\eta
$$

con:

$$
S(q) =
\begin{bmatrix}
\cos\theta & -\sin\theta \\
\sin\theta & \cos\theta \\
0 & -\dfrac{1}{d_0}
\end{bmatrix}
$$

Questa matrice dice esplicitamente che:

$$
\dot X = \cos\theta\,\eta_1 - \sin\theta\,\eta_2
$$

$$
\dot Y = \sin\theta\,\eta_1 + \cos\theta\,\eta_2
$$

$$
\dot\theta = -\frac{\eta_2}{d_0}
$$

Il modello dinamico ridotto si ottiene proiettando la dinamica planare completa lungo il sottospazio ammissibile:

$$
M_c(q)\,\dot\eta + h_c(q,\eta) = B_c(q)\,\tau
$$

dove:

$$
M_c = S^T M S,
\qquad
h_c = S^T M \dot S\,\eta + S^T c,
\qquad
B_c = S^T E
$$

e:

- $M = \operatorname{diag}(m,m,I_z)$ e' la matrice di massa del modello planare;
- $m$ e' la massa del rover;
- $I_z$ e' il momento d'inerzia del rover attorno all'asse verticale;
- $c$ e' il vettore dei disturbi/termini resistivi;
- $E$ e' la matrice che trasforma le coppie ruota in forze generalizzate planari;
- $\tau = [\tau_L,\tau_R]^T$ e' il vettore delle coppie sinistra e destra.

Partiamo da $M_c$.

Poiche':

$$
M =
\begin{bmatrix}
m & 0 & 0 \\
0 & m & 0 \\
0 & 0 & I_z
\end{bmatrix}
$$

si ottiene:

$$
M_c = S^T M S
=
\begin{bmatrix}
m & 0 \\
0 & m + \dfrac{I_z}{d_0^2}
\end{bmatrix}
$$

Quindi il termine inerziale del modello ridotto vale:

$$
M_c\,u
=
\begin{bmatrix}
m & 0 \\
0 & m + \dfrac{I_z}{d_0^2}
\end{bmatrix}
\begin{bmatrix}
u_1 \\
u_2
\end{bmatrix}
=
\begin{bmatrix}
m u_1 \\
\left(m + \dfrac{I_z}{d_0^2}\right)u_2
\end{bmatrix}
$$

Questo spiega gia' i due termini principali:

- $m u_1$ nel canale longitudinale;
- $\left(m + \dfrac{I_z}{d_0^2}\right)u_2$ nel canale yaw.

Adesso bisogna derivare il termine di bias $h_c = S^T M \dot S\,\eta + S^T c$.

Dal codice:

$$
\dot\theta = -\frac{\eta_2}{d_0}
$$

e quindi:

$$
\dot S
=
\dot\theta
\begin{bmatrix}
-\sin\theta & -\cos\theta \\
\cos\theta & -\sin\theta \\
0 & 0
\end{bmatrix}
$$

Sostituendo e svolgendo il prodotto $S^T M \dot S\,\eta$, si ottiene:

$$
S^T M \dot S\,\eta
=
\begin{bmatrix}
\dfrac{m}{d_0}\eta_2^2 \\
-\dfrac{m}{d_0}\eta_1\eta_2
\end{bmatrix}
$$

Questo e' il punto fisico importante:

- il termine $+\dfrac{m}{d_0}\eta_2^2$ e' un termine centrifugo/curvatura che grava sul canale longitudinale;
- il termine $-\dfrac{m}{d_0}\eta_1\eta_2$ e' un termine di accoppiamento tra avanzamento e rotazione che grava sul canale yaw.

Passiamo ora al disturbo proiettato.

Nel codice si usa il disturbo ridotto:

$$
\mathcal D =
\begin{bmatrix}
R_x \\
F_y \\
M_r
\end{bmatrix}
$$

dove:

- $R_x$ e' la forza resistente longitudinale;
- $F_y$ e' la forza laterale equivalente;
- $M_r$ e' il momento resistente attorno a $z$.

Questo disturbo viene prima ruotato nel frame inerziale come forza generalizzata:

$$
c =
\begin{bmatrix}
R_x\cos\theta - F_y\sin\theta \\
R_x\sin\theta + F_y\cos\theta \\
M_r
\end{bmatrix}
$$

e poi proiettato lungo le coordinate ridotte tramite $S^T$:

$$
S^T c
=
\begin{bmatrix}
R_x \\
F_y - \dfrac{M_r}{d_0}
\end{bmatrix}
$$

Quindi il termine completo di bias diventa:

$$
h_c
=
S^T M \dot S\,\eta + S^T c
=
\begin{bmatrix}
\dfrac{m}{d_0}\eta_2^2 + R_x \\
-\dfrac{m}{d_0}\eta_1\eta_2 + F_y - \dfrac{M_r}{d_0}
\end{bmatrix}
$$

Infine:

$$
M_c u + h_c
=
\begin{bmatrix}
m u_1 \\
\left(m + \dfrac{I_z}{d_0^2}\right)u_2
\end{bmatrix}
+
\begin{bmatrix}
\dfrac{m}{d_0}\eta_2^2 + R_x \\
-\dfrac{m}{d_0}\eta_1\eta_2 + F_y - \dfrac{M_r}{d_0}
\end{bmatrix}
$$

cioe':

$$
M_c u + h_c
=
\begin{bmatrix}
m u_1 + \dfrac{m}{d_0}\eta_2^2 + R_x \\
\left(m + \dfrac{I_z}{d_0^2}\right)u_2 - \dfrac{m}{d_0}\eta_1\eta_2 + F_y - \dfrac{M_r}{d_0}
\end{bmatrix}
$$

Ed e' proprio per questo che nel codice si introducono i due nomi:

$$
longitudinal := m u_1 + \frac{m}{d_0}\eta_2^2 + R_x
$$

$$
yaw\_channel :=
\left(m + \frac{I_z}{d_0^2}\right)u_2
- \frac{m}{d_0}\eta_1\eta_2
+ F_y - \frac{M_r}{d_0}
$$

In altre parole:

- `longitudinal` e' la prima componente del vettore ridotto richiesto $M_c u + h_c$;
- `yaw_channel` e' la seconda componente dello stesso vettore ridotto;
- non sono quantita' inventate dal controller, ma il risultato diretto della proiezione dinamica del modello Caracciolo.

### 16.2.1.2 Da dove nascono $\tau_L$ e $\tau_R$

Una volta ottenuto il vettore ridotto richiesto:

$$
w :=
\begin{bmatrix}
longitudinal \\
yaw\_channel
\end{bmatrix}
=
M_c u + h_c
$$

bisogna trasformarlo nelle due coppie fisiche applicate ai cingoli/alle ruote sinistra e destra:

$$
\tau =
\begin{bmatrix}
\tau_L \\
\tau_R
\end{bmatrix}
$$

Questa trasformazione avviene tramite:

$$
B_c \tau = w
$$

con:

$$
B_c = S^T E
$$

Nel modello Caracciolo, la matrice di ingresso planare e':

$$
E =
\begin{bmatrix}
\dfrac{\cos\theta}{r} & \dfrac{\cos\theta}{r} \\
\dfrac{\sin\theta}{r} & \dfrac{\sin\theta}{r} \\
\dfrac{t}{r} & -\dfrac{t}{r}
\end{bmatrix}
$$

dove:

- $r$ e' il raggio equivalente ruota;
- $t$ e' la semicarreggiata, cioe' la meta' della distanza laterale tra i due lati del rover.

Proiettando ancora con $S^T$, si ottiene:

$$
B_c
=
\begin{bmatrix}
\dfrac{1}{r} & \dfrac{1}{r} \\
-\dfrac{t}{r d_0} & \dfrac{t}{r d_0}
\end{bmatrix}
$$

Questa matrice ha un significato fisico molto chiaro:

- la prima riga dice che il canale longitudinale dipende dalla somma delle due coppie;
- la seconda riga dice che il canale yaw dipende dalla differenza delle due coppie.

Invertendo questa matrice si ottiene:

$$
B_c^{-1}
=
\begin{bmatrix}
\dfrac{r}{2} & -\dfrac{r d_0}{2t} \\
\dfrac{r}{2} & \dfrac{r d_0}{2t}
\end{bmatrix}
$$

e quindi:

$$
\tau = B_c^{-1} w
=
\begin{bmatrix}
\dfrac{r}{2} & -\dfrac{r d_0}{2t} \\
\dfrac{r}{2} & \dfrac{r d_0}{2t}
\end{bmatrix}
\begin{bmatrix}
longitudinal \\
yaw\_channel
\end{bmatrix}
$$

Sviluppando il prodotto matriciale:

$$
\tau_L = \frac{r}{2}\,longitudinal - \frac{r d_0}{2t}\,yaw\_channel
$$

$$
\tau_R = \frac{r}{2}\,longitudinal + \frac{r d_0}{2t}\,yaw\_channel
$$

che e' esattamente la formula scritta nel codice:

$$
\tau_L = -\frac{r d_0}{2t} yaw\_channel + \frac{r}{2} longitudinal
$$

$$
\tau_R = +\frac{r d_0}{2t} yaw\_channel + \frac{r}{2} longitudinal
$$

Questa forma finale e' molto istruttiva dal punto di vista ingegneristico:

- il termine $\dfrac{r}{2}\,longitudinal$ e' la componente comune, identica a sinistra e a destra, che produce trazione in avanti;
- il termine $\pm\dfrac{r d_0}{2t}\,yaw\_channel$ e' la componente differenziale, con segno opposto sui due lati, che produce rotazione;
- quindi il controllore Caracciolo torque-level non comanda "una coppia sinistra" e "una coppia destra" come due problemi scollegati, ma prima decide quali sforzi servono nei due canali ridotti e solo dopo li alloca nei due attuatori.

### 16.2.1.3 Perche' le coordinate interne corrette sono proprio $(\eta_1,\eta_2)$

Il ramo Caracciolo torque-level non lavora direttamente con $(v_x,\omega_z)$ come stato interno. Lavora invece con:

$$
\eta =
\begin{bmatrix}
\eta_1 \\
\eta_2
\end{bmatrix}
$$

perche' queste sono le coordinate naturali del modello ridotto:

- sono le coordinate in cui la cinematica del paper si scrive in forma pulita;
- sono le coordinate in cui la dinamica vincolata si scrive come $M_c u + h_c = B_c \tau$;
- sono le coordinate coerenti sia con i controller torque-level sia con il ramo di feedback linearization.

**Quindi il controllore non introduce $(\eta_1,\eta_2)$ per comodita': le eredita direttamente dalla struttura teorica del modello.**

### 16.2.2 Legge PD ridotta

Il controller definisce:

$$
\eta_{1,d} = v_{x,cmd},
\qquad
\eta_{2,d} = -d_0 \omega_{cmd}
$$

e:

$$
u_1 = \dot\eta_{1,d} + k_{\eta_1}(\eta_{1,d} - \eta_1)
$$

$$
u_2 = \dot\eta_{2,d} + k_{\eta_2}(\eta_{2,d} - \eta_2)
$$

Qui e' fondamentale capire da dove arriva la mappa:

$$
\eta_{1,d} = v_{x,cmd},
\qquad
\eta_{2,d} = -d_0 \omega_{cmd}
$$

La prima relazione e' la piu' intuitiva: il canale $\eta_1$ coincide con la componente longitudinale principale del moto ridotto, quindi il comando body-level di velocita' in avanti diventa direttamente il riferimento di $\eta_1$.

La seconda relazione viene invece dalla cinematica del modello Caracciolo:

$$
\dot\theta = -\frac{\eta_2}{d_0}
$$

Se l'outer loop vuole imporre una yaw-rate:

$$
\dot\theta = \omega_{cmd}
$$

allora deve essere:

$$
\omega_{cmd} = -\frac{\eta_{2,d}}{d_0}
$$

da cui si ricava:

$$
\eta_{2,d} = -d_0 \omega_{cmd}
$$

Questa non e' quindi una convenzione software, ma la conversione obbligata tra comando body-level e coordinate ridotte.

### 16.2.2.1 Significato della legge PD ridotta

La legge

$$
u_1 = \dot\eta_{1,d} + k_{\eta_1}(\eta_{1,d} - \eta_1),
\qquad
u_2 = \dot\eta_{2,d} + k_{\eta_2}(\eta_{2,d} - \eta_2)
$$

e' la forma piu' semplice di servo law sui canali ridotti. Se, idealmente, si potesse comandare direttamente:

$$
u = \dot\eta
$$

allora il sistema d'errore diventerebbe:

$$
\dot{\tilde\eta}_1 = -k_{\eta_1}\tilde\eta_1,
\qquad
\dot{\tilde\eta}_2 = -k_{\eta_2}\tilde\eta_2
$$

con:

$$
\tilde\eta_1 = \eta_{1,d} - \eta_1,
\qquad
\tilde\eta_2 = \eta_{2,d} - \eta_2
$$

Quindi il `joint_pd_caracciolo` va letto cosi': prima si sceglie una dinamica d'errore molto semplice sulle coordinate ridotte, poi si cerca di realizzarla con una mappa di coppia semplificata.

### 16.2.3 Approssimazione usata dal joint_pd_caracciolo

Il `joint_pd_caracciolo` non usa tutta la static feedback map completa. Fa invece questa approssimazione:

1. trascura i termini di accoppiamento:

$$
\frac{m}{d_0}\eta_2^2,
\qquad
\frac{m}{d_0}\eta_1\eta_2
$$

2. trascura i disturbi terreno:

$$
R_x, F_y, M_r
$$

3. mantiene solo la parte inerziale:

$$
longitudinal \approx m u_1
$$

$$
yaw\_channel \approx \left(m + \frac{I_z}{d_0^2}\right)u_2
$$

Sostituendo:

$$
\tau_L
\approx
-\frac{r d_0}{2t}\left(m + \frac{I_z}{d_0^2}\right)u_2
+ \frac{r}{2} m u_1
$$

$$
\tau_R
\approx
+\frac{r d_0}{2t}\left(m + \frac{I_z}{d_0^2}\right)u_2
+ \frac{r}{2} m u_1
$$

che coincide esattamente con il codice:

- `mass_eta1 = m`
- `mass_eta2 = m + I_z / d0^2`
- `torque_common = 0.5 * r * longitudinal_effort`
- `torque_diff = (r * d0 / (2 t)) * yaw_effort`

Quindi il senso teorico del controller e':

- non e' una inversione completa del modello;
- e' una versione linearizzata e diagonalizzata del static feedback, usata come baseline semplice.

Questa scelta e' utile in pratica per almeno tre motivi:

- rende trasparente il ruolo dei guadagni sui due canali $\eta_1$ e $\eta_2$;
- evita di dipendere troppo dalla precisione del modello nominale;
- fornisce un riferimento sperimentale semplice contro cui confrontare computed torque, backstepping e adattativo.

### 16.2.3.1 Perche' common torque e differential torque sono la scelta naturale

Le coppie:

$$
\tau_L = \tau_{common} - \tau_{diff},
\qquad
\tau_R = \tau_{common} + \tau_{diff}
$$

riflettono direttamente la fisica skid-steer:

- la media delle due coppie genera il contributo di trazione longitudinale;
- la differenza tra le due coppie genera il momento di yaw.

Questa decomposizione e' molto utile dal punto di vista didattico, perche' separa chiaramente:

- il ruolo del canale "avanti/indietro";
- il ruolo del canale "sterzata differenziale".

### 16.2.3.2 Messaggio progettuale del baseline joint_pd_caracciolo

Il `joint_pd_caracciolo` non vuole essere il controller "piu' corretto" possibile. Serve piuttosto a rispondere a una domanda molto concreta:

> cosa succede se manteniamo la geometria ridotta corretta del modello Caracciolo, ma rinunciamo ancora alla cancellazione completa delle nonlinearita'?

Questa e' la sua funzione sperimentale e didattica nel progetto.

## 16.3 `computed_torque_caracciolo`: inversione esatta del modello ridotto

### 16.3.1 Obiettivo di tracking

Definiamo:

$$
\eta_d =
\begin{bmatrix}
\eta_{1,d} \\
\eta_{2,d}
\end{bmatrix}
=
\begin{bmatrix}
v_{x,cmd} \\
-d_0 \omega_{cmd}
\end{bmatrix}
$$

e:

$$
\dot\eta_d =
\begin{bmatrix}
\dot\eta_{1,d} \\
\dot\eta_{2,d}
\end{bmatrix}
=
\begin{bmatrix}
a_{x,cmd} \\
-d_0 \alpha_{z,cmd}
\end{bmatrix}
$$

Vogliamo imporre una dinamica del primo ordine dell'errore:

$$
\dot{\tilde\eta} = -K_{ct}\tilde\eta
$$

dove:

$$
\tilde\eta = \eta_d - \eta
$$

Se $\dot\eta = u$, allora basta scegliere:

$$
u =
\dot\eta_d + K_{ct}(\eta_d - \eta)
$$

ovvero:

$$
u_1 = \dot\eta_{1,d} + k_{ct,\eta_1}(\eta_{1,d} - \eta_1)
$$

$$
u_2 = \dot\eta_{2,d} + k_{ct,\eta_2}(\eta_{2,d} - \eta_2)
$$

### 16.3.2 Inversione del modello

Dal modello:

$$
M_c u + h_c = B_c \tau
$$

si ricava:

$$
\tau = B_c^{-1}(M_c u + h_c)
$$

### 16.3.2.1 Verifica per sostituzione: perche' questa e' davvero una cancellazione nominale esatta

Se il plant ridotto soddisfa:

$$
M_c \dot\eta + h_c = B_c \tau
$$

e si applica la legge:

$$
\tau = B_c^{-1}(M_c u + h_c)
$$

allora:

$$
M_c \dot\eta + h_c
=
B_c B_c^{-1}(M_c u + h_c)
=
M_c u + h_c
$$

da cui segue:

$$
M_c \dot\eta = M_c u
$$

e, assumendo $M_c$ invertibile,

$$
\dot\eta = u
$$

Ora sostituiamo la scelta del controllore:

$$
u = \dot\eta_d + K_{ct}(\eta_d - \eta)
$$

Allora l'errore ridotto

$$
\tilde\eta = \eta_d - \eta
$$

soddisfa:

$$
\dot{\tilde\eta}
=
\dot\eta_d - \dot\eta
=
\dot\eta_d - u
=
-K_{ct}\tilde\eta
$$

Quindi, nel modello nominale ideale, il computed torque non produce solo un comportamento "simile" a quello voluto: produce esattamente la dinamica lineare d'errore scelta dal progettista.

### 16.3.3 Cosa compensa il computed torque

La differenza rispetto al `joint_pd_caracciolo` e' netta:

- qui si compensa esattamente il modello nominale;
- quindi si reintroducono:
  - accoppiamenti inerziali;
  - termini cinematici non lineari;
  - struttura della mappa di input `B_c`.

La filosofia e' esattamente quella del computed torque classico: se il modello nominale e' corretto, allora la nonlinearita' del plant viene cancellata per via di feedforward e il sistema chiuso "visto dall'errore" si comporta come la dinamica semplice scelta dal progettista.

### 16.3.4 Dove finisce la teoria ideale e dove iniziano i limiti pratici

La derivazione precedente vale esattamente nel modello nominale. Nel progetto reale questa equivalenza perfetta puo' essere perturbata da:

- mismatch tra configurazione nominale del controllore e plant effettivo;
- disturbi di terreno non perfettamente rappresentati;
- saturazioni della coppia;
- incoerenze locali tra riferimento dell'outer loop e dinamica ridotta istantanea.

Per questo il codice confronta sempre:

- la dinamica nominale prevista;
- la dinamica effettivamente applicata dal plant.


## 16.4 `backstepping_caracciolo`: derivazione Lyapunov

### 16.4.1 Idea di base

Sia l'outer loop geometrico descritto da una funzione di Lyapunov $V_g(e)$, dipendente dall'errore di traiettoria/path/postura.

Il livello ridotto introduce:

$$
\nu =
\begin{bmatrix}
\eta_1 \\
\eta_2
\end{bmatrix},
\qquad
\nu_d =
\begin{bmatrix}
v_{x,cmd} \\
-d_0 \omega_{cmd}
\end{bmatrix}
$$

e:

$$
s = \nu_d - \nu
$$

Il codice usa una forma equivalente, chiamando:

- `nu_des`
- `nu_error`
- `backstepping_surface = -nu_error`

### 16.4.1.1 Differenza strutturale rispetto al backstepping Trojnacki

Qui c'e' una differenza teorica molto importante rispetto al ramo Trojnacki. Nel Trojnacki il livello esterno body e il livello interno ruota sono separati da una mappa cinematica ruote $\rightarrow$ pseudovelocita', e per questo compare un termine tipo:

$$
J^T g(e)
$$

Nel ramo Caracciolo torque-level, invece, il livello interno lavora gia' direttamente nelle coordinate ridotte:

$$
\nu =
\begin{bmatrix}
\eta_1 \\
\eta_2
\end{bmatrix}
$$

Quindi non serve alcuna retroproiezione attraverso una Jacobiana ruota-body: l'accoppiamento geometrico entra gia' nelle stesse coordinate in cui il controllore interno agisce.

### 16.4.2 Lyapunov candidato

Consideriamo un Lyapunov del tipo:

$$
V = V_g(e) + \frac{1}{2} s^T P s
$$

con:

$$
P = \operatorname{diag}(p_{\eta_1}, p_{\eta_2})
$$

Anche qui i pesi di $P$ non sono semplici gain empirici. Sono i pesi con cui il progettista decide quanto "costa" nella Lyapunov composta un errore sul canale longitudinale rispetto a un errore sul canale yaw.

### 16.4.3 Derivata del candidato

Derivando:

$$
\dot V = \dot V_g + s^T P (\dot\nu_d - \dot\nu)
$$

Nel design backstepping il termine $\dot V_g$ produce un accoppiamento lineare nel canale $\nu$, che nel codice appare come:

$$
g(e) = lyapunov\_gradient
$$

Il significato corretto di questo termine e' il seguente. Il livello esterno produce una legge kinematica ideale:

$$
\nu_d = \Gamma(e)
$$

Se si potesse imporre istantaneamente $\nu = \nu_d$, allora la Lyapunov geometrica $V_g(e)$ scenderebbe da sola. Ma nel sistema reale il controllore interno non impone direttamente $\nu$: puo' solo agire sulla sua derivata tramite le coppie.

Per questo la derivata di $V_g$ non si chiude semplicemente con un termine negativo, ma lascia un residuo del tipo:

$$
\dot V_g = -W_g(e) - s^T g(e)
$$

con:

$$
s = \nu_d - \nu
$$

Il vettore $g(e)$ e' quindi il coefficiente con cui il mismatch interno $s$ perturba la discesa della Lyapunov esterna.

Sotto inversione nominale del modello, scegliamo $\dot\nu = u$. Se imponiamo:

$$
u = \dot\nu_d + P^{-1}(Ks - g)
$$

con:

$$
K = \operatorname{diag}(k_{\eta_1}, k_{\eta_2})
$$

allora:

$$
\dot\nu_d - u = -P^{-1}(Ks - g)
$$

e quindi:

$$
s^T P (\dot\nu_d - u)
=
s^T(-Ks + g)
=
-s^T K s + s^T g
$$

Se il termine $s^T g$ compensa esattamente il cross-term proveniente da $\dot V_g$, allora rimane:

$$
\dot V = -s^T K s
$$

che e' negativa definita.

Questa e' esattamente la logica implementata dal codice:

$$
u_{cmd}
=
\nu_{des,dot}
+ P^{-1}(K \nu_{error} - lyapunov\_gradient)
$$

### 16.4.3.1 Da dove viene davvero il termine `lyapunov_gradient`

Il termine `lyapunov_gradient` non e' un'aggiunta arbitraria sopra il computed torque. E' la quantita' necessaria a compensare il residuo:

$$
-s^T g(e)
$$

che arriva dal livello geometrico.

Nel ramo `trajectory/path`, il codice usa un gradiente generico coerente con la cinematica look-ahead. Nel ramo `posture`, invece, il gradiente viene costruito esplicitamente in coordinate polari del punto di look-ahead, e per questo compaiono nel codice e nelle diagnostiche grandezze come:

- `rho`, `phi`, `beta`;
- `gamma_vbar`, `gamma_omega`;
- `lyapunov_gradient_nu`.

Questa e' la differenza profonda tra "inner loop model-based" e "inner loop backstepping": qui il livello interno non deve solo realizzare una dinamica desiderata, ma deve anche sostenere la discesa della Lyapunov esterna.

### 16.4.4 Passaggio alla coppia

Come nel computed torque:

$$
\tau = B_c^{-1}(h_c + M_c u_{cmd})
$$

Quindi il backstepping Caracciolo e':

- model-based come il computed torque;
- ma con una scelta piu' strutturata di $u_{cmd}$, derivata da un candidato di Lyapunov composito.

La differenza concettuale rispetto al computed torque e' questa:

- il computed torque sceglie prima la dinamica desiderata dell'errore e poi la realizza invertendo il modello;
- il backstepping costruisce la legge in modo che la derivata di una funzione di Lyapunov risulti negativa.

### 16.4.4.1 Sintesi della logica teorica del ramo backstepping

Il ramo backstepping Caracciolo puo' essere riassunto cosi':

1. l'outer loop costruisce una legge ideale $\nu_d = \Gamma(e)$;
2. la Lyapunov geometrica lascia un residuo lineare nel mismatch $s = \nu_d - \nu$;
3. il livello interno sceglie $u_{cmd}$ in modo da dissipare $\|s\|^2$ e cancellare quel residuo;
4. il modello ridotto viene infine invertito per trasformare $u_{cmd}$ nelle coppie ruota.

## 16.5 `adaptive_caracciolo`: derivazione del regressore ridotto

### 16.5.1 Parametri ridotti naturali

Il punto di partenza e' sempre la dinamica ridotta vincolata del modello Caracciolo:

$$
M_c(q)\,u + h_c(q,\eta) = \tau_c
$$

dove:

$$
u =
\begin{bmatrix}
u_1 \\
u_2
\end{bmatrix}
=
\begin{bmatrix}
\dot\eta_1 \\
\dot\eta_2
\end{bmatrix}
$$

e:

$$
\tau_c :=
\begin{bmatrix}
\tau_{c,1} \\
\tau_{c,2}
\end{bmatrix}
=
B_c(q)\,\tau
$$

e' il vettore degli effort nei due canali ridotti, non ancora le coppie ruota finali.

Dal capitolo precedente abbiamo gia' ricavato:

$$
\tau_c =
\begin{bmatrix}
m u_1 + \dfrac{m}{d_0}\eta_2^2 + R_x \\
\left(m + \dfrac{I_z}{d_0^2}\right)u_2 - \dfrac{m}{d_0}\eta_1\eta_2 + F_y - \dfrac{M_r}{d_0}
\end{bmatrix}
$$

Questa e' la formula chiave da cui nasce tutto il regressore adattativo. L'idea dell'adaptive control e' riscrivere il lato destro in forma linearmente parametrizzata:

$$
\tau_c = Y(x,u)\,\pi
$$

dove:

- $Y(x,u)$ e' il regressore, funzione nota di stato e ingressi desiderati;
- $\pi$ e' il vettore dei parametri incogniti da stimare online;
- la dipendenza da $\pi$ deve essere lineare, altrimenti la legge adattativa di tipo gradiente perde la sua forma pulita.

In `reduction.py` definiamo:

$$
\pi_{in} =
\begin{bmatrix}
m \\
J_c
\end{bmatrix},
\qquad
J_c = m + \frac{I_z}{d_0^2}
$$

e i parametri di terreno:

$$
\pi_{terr} =
\begin{bmatrix}
k_\mu \\
k_{fr}
\end{bmatrix}
=
\begin{bmatrix}
m \mu \\
m f_r
\end{bmatrix}
$$

quindi il vettore completo e':

$$
\pi =
\begin{bmatrix}
m \\
J_c \\
k_\mu \\
k_{fr}
\end{bmatrix}
$$

Il controllore non stima direttamente:

- la massa $m$;
- l'inerzia $I_z$;
- il coefficiente di attrito laterale $\mu$;
- il coefficiente di rolling resistance $f_r$.

Stima invece:

- $m$;
- $J_c = m + I_z / d_0^2$;
- $k_\mu = m \mu$;
- $k_{fr} = m f_r$.

Il motivo e' puramente teorico: questi sono i parametri che rendono il modello linearmente parametrizzato. Se si usassero direttamente $(I_z,\mu,f_r)$, il regressore perderebbe la sua struttura lineare pulita.

### 16.5.1.1 Perche' compare proprio $J_c = m + I_z / d_0^2$

Osserviamo il secondo canale ridotto della dinamica:

$$
\tau_{c,2}
=
\left(m + \frac{I_z}{d_0^2}\right)u_2
- \frac{m}{d_0}\eta_1\eta_2
+ F_y - \frac{M_r}{d_0}
$$

Il coefficiente che moltiplica $u_2$ non e' $I_z$ da solo, ma la combinazione:

$$
m + \frac{I_z}{d_0^2}
$$

Questo succede perche' nella proiezione vincolata:

$$
M_c = S^T M S
$$

il secondo asse ridotto "vede" contemporaneamente:

- la massa traslazionale $m$;
- l'inerzia di yaw $I_z$ trasformata attraverso il braccio cinematico $d_0$.

Se provassimo a parametrizzare il modello con $[m,\;I_z]$, il secondo canale diventerebbe:

$$
\tau_{c,2}
=
m u_2 + \frac{I_z}{d_0^2}u_2 - \frac{m}{d_0}\eta_1\eta_2 + \cdots
$$

che e' ancora lineare, ma molto meno naturale, perche' il termine $m$ comparirebbe sia nel primo sia nel secondo canale in modo accoppiato. Invece definendo:

$$
J_c := m + \frac{I_z}{d_0^2}
$$

la struttura diventa minima e pulita:

$$
\tau_{c,2} = -\frac{\eta_1\eta_2}{d_0}\,m + u_2\,J_c + \cdots
$$

Per questo `reduced_inertial_parameter_vector()` nel codice restituisce proprio:

$$
\pi_{in} = [m,\;J_c]^T
$$

e non $[m,\;I_z]^T$.

### 16.5.1.2 Perche' compaiono $k_\mu = m\mu$ e $k_{fr} = m f_r$

Nel modello di terreno usato nel progetto, i termini resistivi dipendono da:

- massa $m$;
- coefficiente laterale equivalente $\mu$;
- coefficiente di rolling resistance $f_r$;
- gravita' $g$.

Se si usassero direttamente $\mu$ e $f_r$, i contributi di terreno apparirebbero nel modello come prodotti:

$$
m\mu,
\qquad
m f_r
$$

cioe' bilineari nei parametri. Per evitare questo problema, nel codice introduciamo la riparametrizzazione:

$$
k_\mu := m\mu,
\qquad
k_{fr} := m f_r
$$

In questo modo la dinamica resta affine nei parametri incogniti:

$$
\tau_c = Y_{in}(x,u)\,\pi_{in} + Y_{terr}(x)\,\pi_{terr}
$$

con:

$$
\pi_{terr} = [k_\mu,\;k_{fr}]^T
$$

Questa e' la ragione teorica per cui il controllore stima internamente $k_\mu$ e $k_{fr}$ e solo nelle diagnostiche li riconverte in:

$$
\mu = \frac{k_\mu}{m},
\qquad
f_r = \frac{k_{fr}}{m}
$$

### 16.5.2 Regressore inerziale

Adesso separiamo solo la parte inerziale, cioe' i termini che restano quando si pongono a zero i disturbi di terreno:

$$
R_x = 0,
\qquad
F_y = 0,
\qquad
M_r = 0
$$

La dinamica ridotta diventa:

$$
\tau_c^{in}
=
\begin{bmatrix}
m u_1 + \dfrac{m}{d_0}\eta_2^2 \\
J_c u_2 - \dfrac{m}{d_0}\eta_1\eta_2
\end{bmatrix}
$$

Raccogliendo i coefficienti di $m$ e $J_c$, otteniamo:

$$
\tau_c^{in}
=
\begin{bmatrix}
u_1 + \dfrac{\eta_2^2}{d_0} & 0 \\
-\dfrac{\eta_1\eta_2}{d_0} & u_2
\end{bmatrix}
\begin{bmatrix}
m \\
J_c
\end{bmatrix}
$$

Questa e' esattamente la derivazione del regressore inerziale.

Nel codice abbiamo:

$$
Y_{in}(x,u) =
\begin{bmatrix}
u_1 + \dfrac{\eta_2^2}{d_0} & 0 \\
-\dfrac{\eta_1\eta_2}{d_0} & u_2
\end{bmatrix}
$$

e quindi:

$$
\tau_c^{in} = Y_{in}(x,u)\,\pi_{in}
$$

Riga per riga:

- la prima riga corrisponde al canale longitudinale ridotto;
- la seconda riga corrisponde al canale yaw ridotto;

### 16.5.2.1 Significato fisico dei termini del regressore inerziale

La prima riga:

$$
\left[u_1 + \frac{\eta_2^2}{d_0},\; 0\right]
$$

dice che il canale longitudinale contiene:

- un termine di accelerazione diretta $u_1 = \dot\eta_1$;
- un termine di curvatura/centrifugo $\eta_2^2/d_0$;
- nessun contributo diretto di $J_c$.

La seconda riga:

$$
\left[-\frac{\eta_1\eta_2}{d_0},\; u_2\right]
$$

dice che il canale yaw contiene:

- un termine di accoppiamento tra avanzamento e rotazione, proporzionale a $m$;
- un termine di accelerazione diretta $u_2 = \dot\eta_2$ che pesa sul parametro equivalente $J_c$.

### 16.5.3 Regressore terreno

Per la parte di terreno, usiamo un modello compatto di tipo Coulomb-like, basato sul solo segno delle velocita' di contatto ruota.

Le velocita' di contatto longitudinali e laterali sono costruite in `wheel_contact_velocities()` come:

$$
x_i =
\begin{bmatrix}
\eta_1 - t\dot\theta \\
\eta_1 + t\dot\theta \\
\eta_1 + t\dot\theta \\
\eta_1 - t\dot\theta
\end{bmatrix}
$$

$$
y_i =
\begin{bmatrix}
\eta_2 + a\dot\theta \\
\eta_2 + a\dot\theta \\
\eta_2 - b\dot\theta \\
\eta_2 - b\dot\theta
\end{bmatrix}
$$

con:

$$
\dot\theta = -\frac{\eta_2}{d_0}
$$

dove:

- $a$ e' la distanza del baricentro dall'asse anteriore;
- $b$ e' la distanza del baricentro dall'asse posteriore;
- $t$ e' la semicarreggiata.

Per simmetria:

- le ruote 1 e 4 hanno la stessa velocita' longitudinale;
- le ruote 2 e 3 hanno la stessa velocita' longitudinale;
- le ruote anteriori 1 e 2 hanno la stessa velocita' laterale;
- le ruote posteriori 3 e 4 hanno la stessa velocita' laterale.

Per questo nel codice bastano i quattro segni:

$$
s_{x1} = \operatorname{sign}(x_1),
\quad
s_{x2} = \operatorname{sign}(x_2),
\quad
s_{y1} = \operatorname{sign}(y_1),
\quad
s_{y3} = \operatorname{sign}(y_3)
$$

Questi segni non misurano "quanto" la ruota scivola, ma solo in che verso punta l'azione resistiva del terreno.

Il modello di disturbo ridotto usa:

- una forza resistente longitudinale $R_x$;
- una forza laterale $F_y$;
- un momento resistivo $M_r$.

Riparametrizziamo questi termini in funzione di:

$$
k_\mu = m \mu,
\qquad
k_{fr} = m f_r
$$

cosi' da mantenere la dipendenza lineare.

### 16.5.3.1 Derivazione esplicita di $R_x$, $F_y$ e $M_r$

In `terrain_disturbance_from_state()` i tre contributi sono:

$$
R_x = \frac{1}{2} f_r m g (s_{x1} + s_{x2})
$$

$$
F_y = \frac{\mu m g}{a+b}\,(b s_{y1} + a s_{y3})
$$

$$
M_r =
\frac{\mu a b m g}{a+b}(s_{y1} - s_{y3})
+
\frac{f_r t m g}{2}(s_{x2} - s_{x1})
$$

Sostituendo:

$$
k_\mu = m\mu,
\qquad
k_{fr} = m f_r
$$

si ottiene:

$$
R_x = \frac{g}{2}(s_{x1}+s_{x2})\,k_{fr}
$$

$$
F_y = \frac{g}{a+b}(b s_{y1}+a s_{y3})\,k_\mu
$$

$$
M_r =
\frac{g a b}{a+b}(s_{y1}-s_{y3})\,k_\mu
+
\frac{g t}{2}(s_{x2}-s_{x1})\,k_{fr}
$$

Quindi anche il disturbo di terreno e' lineare nei due parametri interni stimati.

### 16.5.3.2 Proiezione del terreno nei due canali ridotti

Nel modello ridotto, il terreno non entra direttamente come tripla $(R_x,F_y,M_r)$, ma come contributo ai due canali di $\tau_c$:

$$
\tau_c^{terr}
=
\begin{bmatrix}
R_x \\
F_y - \dfrac{M_r}{d_0}
\end{bmatrix}
$$

Sostituendo le formule appena ricavate:

$$
\tau_c^{terr}
=
\begin{bmatrix}
\dfrac{g}{2}(s_{x1}+s_{x2})\,k_{fr} \\
\dfrac{g}{a+b}(b s_{y1}+a s_{y3})\,k_\mu
- \dfrac{1}{d_0}
\left[
\dfrac{g a b}{a+b}(s_{y1}-s_{y3})\,k_\mu
+
\dfrac{g t}{2}(s_{x2}-s_{x1})\,k_{fr}
\right]
\end{bmatrix}
$$

Raccogliendo separatamente $k_\mu$ e $k_{fr}$ nella seconda riga:

$$
\tau_c^{terr}
=
\begin{bmatrix}
0 & \dfrac{g}{2}(s_{x1}+s_{x2}) \\
\dfrac{g}{a+b}(b s_{y1}+a s_{y3}) - \dfrac{g a b}{(a+b)d_0}(s_{y1}-s_{y3})
&
-\dfrac{g t}{2d_0}(s_{x2}-s_{x1})
\end{bmatrix}
\begin{bmatrix}
k_\mu \\
k_{fr}
\end{bmatrix}
$$

Questa e' esattamente la struttura implementata nel file `reduction.py`.

Il regressore terreno diventa quindi:

$$
Y_{terr}(x) =
\begin{bmatrix}
0 & c_{Rx,kfr} \\
c_{Fy,k\mu} - c_{Mr,k\mu}/d_0 & -c_{Mr,kfr}/d_0
\end{bmatrix}
$$

dove:

$$
c_{Rx,kfr} = \frac{g}{2}(s_{x1}+s_{x2})
$$

$$
c_{Fy,k\mu} = \frac{g}{a+b}(b s_{y1}+a s_{y3})
$$

$$
c_{Mr,k\mu} = \frac{g a b}{a+b}(s_{y1}-s_{y3})
$$

$$
c_{Mr,kfr} = \frac{g t}{2}(s_{x2}-s_{x1})
$$

### 16.5.3.3 Significato fisico del regressore terreno

Questa forma si legge cosi':

- la rolling resistance $k_{fr}$ agisce direttamente sul canale longitudinale;
- il termine laterale $k_\mu$ agisce soprattutto sul secondo canale ridotto;
- il momento resistente $M_r$ viene "visto" nel secondo canale diviso per $d_0$, perche' in quel canale la dinamica e' gia' proiettata nella coordinata yaw del modello Caracciolo.

### 16.5.4 Regressore esteso

Il regressore completo usato dai controller adattativi e':

$$
Y_{ext}(x,u) = [Y_{in}(x,u)\;|\;Y_{terr}(x)]
$$

e soddisfa:

$$
\tau_c = Y_{ext}(x,u)\,\pi
$$

Qui $\tau_c$ non va confuso con la coppia ruota finale sinistra/destra. E' il vettore degli effort ridotti/constrained channels, cioe' il lato della dinamica in cui il modello resta linearmente parametrizzato prima dell'allocazione tramite $B_c^{-1}$.

Scrivendolo in modo completamente esplicito:

$$
Y_{ext}(x,u)
=
\begin{bmatrix}
u_1 + \dfrac{\eta_2^2}{d_0} & 0 & 0 & \dfrac{g}{2}(s_{x1}+s_{x2}) \\
-\dfrac{\eta_1\eta_2}{d_0} & u_2 &
\dfrac{g}{a+b}(b s_{y1}+a s_{y3}) - \dfrac{g a b}{(a+b)d_0}(s_{y1}-s_{y3})
&
-\dfrac{g t}{2d_0}(s_{x2}-s_{x1})
\end{bmatrix}
$$

e:

$$
\pi =
\begin{bmatrix}
m \\
J_c \\
k_\mu \\
k_{fr}
\end{bmatrix}
$$

Allora il prodotto $Y_{ext}(x,u)\pi$ ricostruisce esattamente i due effort ridotti richiesti dal modello.

### 16.5.5 Legge di controllo adattativa

Il controller usa:

$$
s = \nu_r - \nu
$$

e:

$$
u_{cmd}
=
\dot\nu_r + P^{-1}(Ks - g)
$$

Qui:

- $\nu_r$ e' la pseudovelocita' di riferimento prodotta dall'outer loop / backstepping geometrico;
- $s = \nu_r - \nu$ e' la superficie adattativa;
- $P^{-1}(Ks-g)$ e' il termine stabilizzante che corregge il puro feedforward $\dot\nu_r$.

Nel codice usiamo poi due regressori distinti, ed e' molto importante non confonderli.

Per la sintesi della coppia usiamo il regressore sul comando realmente imposto al plant:

$$
\tau_{c,cmd} = Y_{ext}(x,u_{cmd}) \hat\pi
$$

e infine:

$$
\tau = B_c^{-1}\tau_{c,cmd}
$$

Questo e' il significato di:

- `control_regressor = Y(x, u_cmd)`
- `tau_c_cmd = control_regressor @ parameter_hat_control`

nel codice.

### 16.5.5.1 Perche' nel codice compaiono sia `adaptation_regressor` sia `control_regressor`

Nel file `adaptive_caracciolo.py` compaiono due oggetti diversi:

$$
Y_{ad}(x) := Y_{ext}(x,\dot\nu_r)
$$

e:

$$
Y_{ctrl}(x) := Y_{ext}(x,u_{cmd})
$$

cioe':

- `adaptation_regressor = Y(x, nu_reference_dot)`
- `control_regressor = Y(x, u_cmd)`

La distinzione non e' un dettaglio di implementazione: e' una scelta concettuale.

Il regressore di controllo deve essere valutato su $u_{cmd}$ perche' deve rispondere alla domanda:

> quali effort ridotti deve generare il modello stimato per imporre proprio l'accelerazione ridotta comandata al plant?

Per questo:

$$
\tau_{c,cmd} = Y_{ctrl}(x)\hat\pi = Y_{ext}(x,u_{cmd})\hat\pi
$$

Il regressore usato nell'aggiornamento adattativo viene invece valutato su $\dot\nu_r$:

$$
Y_{ad}(x) = Y_{ext}(x,\dot\nu_r)
$$

perche' scegliamo di guidare l'aggiornamento parametrico con la parte "modello di riferimento" del comando, separandola dal termine stabilizzante:

$$
u_{cmd} = \dot\nu_r + P^{-1}(Ks-g)
$$

In questo modo:

- il torque command usa il comando completo che il controller vuole davvero realizzare;
- l'update adattativo viene eccitato dalla componente di accelerazione di riferimento, meno contaminata dal termine dissipativo di backstepping.

Questa e' una scelta pratica del progetto. Separiamo quindi:

- parte "tracking/stabilizing" per la sintesi di coppia;
- parte "reference-model-driven" per l'identificazione online.

### 16.5.5.2 Perche' il regressore di controllo va valutato proprio su $u_{cmd}$

Il regressore di controllo non deve rispondere alla domanda "quale coppia e' uscita", ma alla domanda:

> dato lo stato corrente e l'accelerazione ridotta che il controllore vuole imporre, quali effort ridotti dovrebbe predire il modello?

Per la sintesi di coppia, la risposta corretta e' proprio:

$$
Y_{ctrl}(x) = Y_{ext}(x,u_{cmd})
$$

perche' il controller vuole convertire in coppie la dinamica ridotta effettivamente desiderata.

Nel limite ideale di perfetto tracking interno, quando:

$$
s \to 0
$$

anche il termine correttivo $P^{-1}(Ks-g)$ tende a ridursi e allora:

$$
u_{cmd} \approx \dot\nu_r
$$

quindi i due regressori tendono a coincidere. Ma fuori da questo limite, il codice li tiene correttamente distinti.

### 16.5.6 Aggiornamento adattativo

La forma teorica ideale e':

$$
\dot{\hat\pi} = \Gamma Y^T s
$$

Il codice la modifica a seconda della policy:

- tracking:
  - dead-zone;
  - leakage;
  - gate sulla norma della superficie;
  - channel mask;
- identification:
  - niente leakage;
  - niente dead-zone;
  - aggiornamento piu' puro.

Il cuore della regolarizzazione pratica e' dato soprattutto da:

- dead-zone / gate;
- leakage;
- channel mask;
- projection finale.

### 16.5.6.1 Significato di dead-zone, gate e leakage nel ramo tracking

Nel `TrackingRegularizedCaraccioloAdaptationPolicy`:

- si misura la norma della superficie adattativa;
- se la superficie e' troppo piccola, il gate viene chiuso o quasi chiuso;
- quando la superficie e' piccola, la leakage e' forte e riporta la stima verso il valore nominale iniziale;
- quando la superficie cresce, il gate si apre e la leakage si riduce.

Questa logica traduce una regola ingegneristica molto semplice:

- con poca eccitazione, non conviene far muovere aggressivamente i parametri;
- con eccitazione reale, il termine adattativo puo' dominare e aggiornare sul serio la stima.

### 16.5.6.2 Significato di `channel_mask` nel ramo Caracciolo

Il `channel_mask` consente di pesare o congelare selettivamente i canali adattativi. Nel ramo Caracciolo questo e' utile soprattutto per distinguere scenari in cui interessa isolare:

- il blocco inerziale \([m,\;J_c]\);
- il blocco terreno \([k_\mu,\;k_{fr}]\).

Quindi il mask non cambia il modello fisico: cambia quali canali si autorizzano a muoversi in una certa campagna sperimentale o fase di identificazione.

### 16.5.7 Proiezione fisica

Il codice impone:

$$
m > 0,
\qquad
J_c > m,
\qquad
k_\mu \ge 0,
\qquad
k_{fr} \ge 0
$$

per assicurare che:

- massa e inerzia equivalenti siano fisicamente plausibili;
- i coefficienti terreno non diventino negativi.

La riparametrizzazione in $\pi = [m,\;J_c,\;k_\mu,\;k_{fr}]^T$ e' essenziale proprio per poter scrivere il modello in forma linearmente parametrizzata. Se si cercasse di stimare direttamente $\mu$ e $f_r$ separatamente dalla massa, il regressore perderebbe la struttura lineare semplice usata dal controllore adattativo.

In piu', la proiezione Caracciolo impone una condizione molto significativa:

$$
J_c > m
$$

perche' da:

$$
J_c = m + \frac{I_z}{d_0^2}
$$

segue:

$$
J_c - m = \frac{I_z}{d_0^2} > 0
$$

Quindi non e' una disuguaglianza numerica arbitraria: e' la traduzione diretta del fatto fisico che l'inerzia di yaw deve restare positiva.

---

## 17. Derivazione dettagliata del controller di feedback linearization Caracciolo

## 17.1 Stato esteso e dynamic extension

Nel plant FL esteso il modello usa:

$$
x =
\begin{bmatrix}
X & Y & \theta & \eta_1 & \eta_2 & \xi
\end{bmatrix}^T
$$

con:

$$
\dot\eta_1 = \xi
$$

$$
\dot\eta_2 = v_2
$$

$$
\dot\xi = v_1
$$

Questa e' la dynamic extension che alza il grado relativo dell'output $z$ fino a 3.

La ragione teorica e' la seguente: senza dynamic extension, gli ingressi disponibili non compaiono ancora nel numero di derivate dell'output richiesto per ottenere una mappa input-output invertibile e ben strutturata. Introducendo $\xi = \dot\eta_1$ come stato addizionale e i comandi virtuali $v_1$, $v_2$, il sistema viene riscritto in una forma dove il jerk dell'output dipende affine dagli ingressi virtuali.

## 17.2 Dall'output al jerk

Abbiamo gia' derivato:

$$
\dot z =
\begin{bmatrix}
\cos\theta \eta_1 \\
\sin\theta \eta_1
\end{bmatrix}
$$

$$
\ddot z =
\begin{bmatrix}
\cos\theta \xi + \sin\theta \dfrac{\eta_1\eta_2}{d_0} \\
\sin\theta \xi - \cos\theta \dfrac{\eta_1\eta_2}{d_0}
\end{bmatrix}
$$

Derivando ancora, il pacchetto `decoupling.py` mostra che il jerk puo' essere scritto come:

$$
z^{(3)} = \alpha(x) v + \beta(x)
$$

con:

$$
\alpha(x) =
\begin{bmatrix}
\cos\theta & \dfrac{\eta_1}{d_0}\sin\theta \\
\sin\theta & -\dfrac{\eta_1}{d_0}\cos\theta
\end{bmatrix}
$$

e:

$$
\beta(x) =
\begin{bmatrix}
\dfrac{2}{d_0}\xi\eta_2\sin\theta - \dfrac{\eta_1\eta_2^2}{d_0^2}\cos\theta \\
-\dfrac{2}{d_0}\xi\eta_2\cos\theta - \dfrac{\eta_1\eta_2^2}{d_0^2}\sin\theta
\end{bmatrix}
$$

## 17.3 Determinante e regione di singolarita'

Il determinante della matrice di decoupling e':

$$
\det(\alpha) = -\frac{\eta_1}{d_0}
$$

Quindi:

$$
\eta_1 = 0
\quad\Longrightarrow\quad
\det(\alpha)=0
$$

cioe' perdita di invertibilita' della FL.

Questo e' il motivo teorico per cui nel codice esistono:

- `eta1_min`
- `decoupling_condition`
- `governor_scale`
- `fallback`

## 17.4 Legge di tracking in output space

Definiamo gli errori:

$$
e = z_r - z
$$

$$
\dot e = \dot z_r - \dot z
$$

$$
\ddot e = \ddot z_r - \ddot z
$$

Il codice costruisce:

$$
z^{(3)}_{cmd}
=
z^{(3)}_r + k_a \ddot e + k_v \dot e + k_p e
$$

component-wise sui due canali.

Il significato dei guadagni e' quello classico di un sistema lineare del terzo ordine:

- $k_p$ pesa l'errore di posizione dell'output $z$;
- $k_v$ pesa l'errore di velocita' $\dot z$;
- $k_a$ pesa l'errore di accelerazione $\ddot z$.

In prima approssimazione svolgono il ruolo di "rigidezza", "smorzamento" e "anticipo dinamico" della catena lineare desiderata.

Se ora imponiamo:

$$
z^{(3)} = z^{(3)}_{cmd}
$$

allora l'errore soddisfa:

$$
e^{(3)} + k_a \ddot e + k_v \dot e + k_p e = 0
$$

che e' una dinamica lineare del terzo ordine.

Questa e' la teoria di base della feedback linearization del ramo Caracciolo.

### 17.4.1 Come va letta davvero questa dinamica del terzo ordine

Il punto teorico essenziale e' che la FL trasforma un problema geometrico non lineare in un problema lineare sul jerk dell'output.

Nel dominio originale del rover:

- la posizione del punto di look-ahead dipende in modo non lineare da $(\theta,\eta_1,\eta_2,\xi)$;
- gli ingressi virtuali $v_1$, $v_2$ compaiono solo dopo tre derivate dell'output.

Dopo la trasformazione, invece, ciascun canale dell'output soddisfa una dinamica del terzo ordine del tipo:

$$
e_j^{(3)} + k_a \ddot e_j + k_v \dot e_j + k_p e_j = 0
\qquad j \in \{1,2\}
$$

Quindi il progettista non regola piu' direttamente il rover, ma regola il polinomio caratteristico desiderato del tracking in output space:

$$
\lambda^3 + k_a \lambda^2 + k_v \lambda + k_p = 0
$$

La scelta di $(k_a,k_v,k_p)$ e' quindi, di fatto, una scelta di forma della risposta dinamica del look-ahead point.

## 17.5 Inversione del jerk

Una volta costruito il jerk desiderato:

$$
r = z^{(3)}_{cmd}
$$

si inverte:

$$
\alpha(x) v = r - \beta(x)
$$

cioe':

$$
v = \alpha(x)^{-1}(r - \beta(x))
$$

Il file `decoupling.py` fornisce anche la formula chiusa:

$$
v_1 = \cos\theta\, r_1 + \sin\theta\, r_2 + \frac{\eta_1\eta_2^2}{d_0^2}
$$

$$
v_2 =
\frac{d_0}{\eta_1}
\left(
\sin\theta\, r_1 - \cos\theta\, r_2
\right)
- \frac{2\xi\eta_2}{\eta_1}
$$

Questa formula spiega in modo trasparente:

- perche' $v_2$ esplode quando $\eta_1 \to 0$;
- perche' il controller ha bisogno di protezioni pratiche.

### 17.5.1 Significato fisico dei due ingressi virtuali

Le due componenti di $v$ hanno ruoli diversi:

- $v_1$ agisce sulla dynamic extension longitudinale $\dot\xi$ e quindi sul modo in cui cresce o decresce l'accelerazione del canale $\eta_1$;
- $v_2$ agisce direttamente su $\dot\eta_2$, cioe' sul canale yaw-like del modello esteso.

Il fatto che $v_2$ sia diviso per $\eta_1$ nella formula chiusa e' il segno della struttura geometrica del modello. Quando il punto di look-ahead smette di avanzare ($\eta_1 \to 0$), il legame tra curvatura del moto e orientazione dell'output perde efficacia, e l'inversione diventa inevitabilmente fragile.

## 17.6 Perche' il controller FL del pacchetto non usa "solo" la formula teorica

Dal punto di vista del paper, basterebbe:

1. calcolare $r = z_r^{(3)} + K_a \ddot e + K_v \dot e + K_p e$;
2. applicare $v = \alpha^{-1}(r-\beta)$.

Nel software reale questo non basta per almeno quattro ragioni:

1. $\eta_1$ puo' diventare troppo piccolo;
2. la matrice $\alpha$ puo' essere mal condizionata;
3. l'ingresso virtuale puo' diventare troppo grande;
4. in posture regulation vicino al goal la carta FL non e' la piu' conveniente.

Per questo il file `feedback_linearization_caracciolo.py` e' un "protected FL wrapper" e non una semplice chiamata a `solve_dynamic_feedback(...)`.

Con "protected FL wrapper" si intende precisamente questo:

- la teoria FL fornisce la formula nominale;
- il software verifica se le ipotesi della formula sono davvero soddisfatte nello stato corrente;
- se non lo sono, il software modifica il riferimento, rallenta il progresso o sostituisce temporaneamente la legge nominale con una piu' sicura.

Questa e' l'adattazione ingegneristica fondamentale che trasforma una derivazione locale su carta in un controllore utilizzabile in scenari numerici e sperimentali piu' ampi.

### 17.6.1 Validita' locale contro usabilita' globale

La formula FL del paper e' una legge locale: funziona bene in una regione dello spazio di stato in cui:

- la matrice di decoupling e' invertibile;
- il suo condition number non e' troppo grande;
- gli ingressi richiesti restano compatibili con i limiti del sistema;
- la parametrizzazione dell'output resta coerente con il task in corso.

Il controller del progetto, invece, deve operare su traiettorie, posture finali e path tracking con reset, errori grandi e regioni di bassa velocita'. Per questo il wrapper protetto non e' un accessorio: e' la condizione necessaria per passare da validita' locale teorica a usabilita' operativa piu' ampia.

## 17.7 Governor sul progress rate del path

Nel tracking di path il controller costruisce un riferimento in output space parametrizzato da un progresso $s$.

Il rate nominale del progresso e':

$$
\dot s_{nom}
$$

ma viene sostituito da:

$$
\dot s = \gamma \dot s_{nom}
$$

con:

$$
\gamma = governor\_scale \in [\gamma_{min}, 1]
$$

e $\gamma$ dipende da:

- vicinanza a $\eta_1^{min}$;
- condition number della matrice di decoupling.

Interpretazione:

- non si cambia il path;
- non si cambia il FL;
- si rallenta il moto del riferimento quando il sistema si avvicina a una regione strutturalmente pericolosa.

### 17.7.1 Perche' governare il progresso e' meglio che cambiare la legge FL

Invece di:

- abbandonare subito il path;
- oppure cambiare completamente controllore;

si modifica solo la velocita' con cui il riferimento avanza sulla curva. In questo modo:

- la geometria del task resta la stessa;
- il punto di proiezione resta coerente con il path;
- si riduce la richiesta dinamica al controllore esatto proprio quando il chart FL diventa piu' fragile.

Quindi il governor non "cura" la singolarita': evita semplicemente di avvicinarsi ad essa troppo aggressivamente.

## 17.8 Supervisione di postura

Quando il task e' `posture`, il codice puo' scegliere un ramo supervisivo se:

- $|\eta_1|$ e' troppo vicino alla soglia singolare;
- la distanza dal goal e' piccola;
- l'errore di yaw e' piccolo.

In tal caso costruisce:

$$
\eta_{1,d} = v_{des}
$$

$$
\eta_{2,d} = -d_0 \omega_{des}
$$

$$
\xi_d = k_{\eta_1}(\eta_{1,d} - \eta_1)
$$

$$
v_1 = k_\xi (\xi_d - \xi)
$$

$$
v_2 = \dot\eta_{2,d} + k_{\eta_2}(\eta_{2,d} - \eta_2)
$$

Questa legge e' meno "esatta" della FL, ma piu' robusta vicino alla regione singolare.

### 17.8.1 Perche' la postura terminale e' un caso speciale

Vicino al goal di postura il rover puo' trovarsi in una situazione molto particolare:

- l'errore di posizione e' piccolo;
- l'errore di yaw e' piccolo;
- ma proprio per questo la velocita' longitudinale desiderata tende naturalmente a diventare piccola.

Questa e' esattamente la situazione che mette in crisi la FL, perche' la singolarita' strutturale dipende da $\eta_1 \to 0$.

Il ramo supervisivo evita di insistere con una linearizzazione esatta in una zona in cui, geometricamente, il task non ha piu' bisogno di "spingere avanti" il punto di look-ahead. Passa invece a una regolazione piu' semplice e robusta delle coordinate interne.

## 17.9 Fallback sicuro

Se la FL nominale produce un comando non valido, il controller costruisce un `safe_virtual_input`.

Il principio e':

- garantire una $\eta_1$ positiva e non troppo piccola;
- riportare il sistema in una regione da cui la FL potra' essere riattivata.

In sostanza il codice implementa una strategia ibrida:

- FL esatta quando il sistema e' nel chart buono;
- supervisione/fallback quando il chart non e' sicuro.

### 17.9.1 Significato pratico del fallback

Il fallback non e' un "errore" del controllore FL, ma il modo in cui il progetto riconosce esplicitamente i limiti del chart esatto.

In pratica il fallback serve a fare tre cose:

1. impedire che un comando virtuale irrealistico entri nel plant;
2. mantenere il rover in una regione in cui le quantita' FL restino numericamente trattabili;
3. creare le condizioni per poter riattivare in seguito la legge esatta.

Questa e' forse la lezione progettuale piu' importante dell'intero ramo Caracciolo FL:

- la teoria fornisce la legge esatta;
- l'ingegneria decide quando e come quella legge puo' essere usata in sicurezza.

---

## 18. Glossario dei simboli e collegamento diretto col codice

### 18.1 Simboli Trojnacki

- $I_{Wy}$: inerzia di spin della ruota.
  Nel codice:
  `plant.wheel.I_Wy`
- $r_i$: raggio ruota.
  Nel codice:
  `plant.wheel.r_i`
- $f_r$: coefficiente di rolling resistance.
  Nel codice:
  `plant.wheel.f_r`
- $F_{Aix}$: forza longitudinale di contatto.
  Nel codice:
  `runtime_signals["F_Aix"]`
- $F_{Aiz}$: carico normale sulla ruota.
  Nel codice:
  `runtime_signals["F_Aiz"]`
- $R_d$: resistenza equivalente del drive.
  Nel codice:
  `plant.drive.R_d`
- $L_d$: induttanza equivalente del drive.
  Nel codice:
  `plant.drive.L_d`
- $k_e n_d$: costante di back-EMF moltiplicata per il rapporto di trasmissione.
  Nel codice:
  `plant.drive.k_e * plant.drive.n_d`
- $\eta_d n_d k_m$: guadagno corrente -> coppia.
  Nel codice:
  `plant.drive.eta_d * plant.drive.n_d * plant.drive.k_m`

### 18.2 Simboli Caracciolo

- $d_0$: look-ahead distance.
  Nel codice:
  `config.physical.d0`
- $\eta_1$: pseudo-velocita' longitudinale.
  Nel codice:
  `state.eta1`
- $\eta_2$: pseudo-velocita' associata alla yaw-rate.
  Nel codice:
  `state.eta2`
- $\xi$: stato della dynamic extension.
  Nel codice:
  `state.xi`
- $J_c = m + I_z/d_0^2$: parametro inerziale ridotto.
  Nel codice:
  `reduced_inertial_parameter_vector(...)`
- $B_c$: matrice di input ridotta.
  Nel codice:
  `constrained_dynamics_components(...)[1]`
- $M_c$: massa ridotta.
  Nel codice:
  `constrained_dynamics_components(...)[0]`
- $h_c$: drift/nonlinearita' ridotta.
  Nel codice:
  `constrained_dynamics_components(...)[2]`
- $\alpha(x)$: matrice di decoupling FL.
  Nel codice:
  `decoupling_matrix(...)`
- $\beta(x)$: termine di drift del jerk dell'output.
  Nel codice:
  `beta_vector(...)`

### 18.3 Guadagni piu' importanti

- `lambda_track_*`: tracking di traiettoria sul livello geometrico;
- `k_path_*`: path following;
- `posture_*`: regolazione di postura;
- `k_ct_*`: dinamica desiderata del computed torque;
- `k_bs_*`, `p_bs_*`: livelli e pesi del backstepping;
- `gamma_*`: velocita' di adattamento;
- `sigma_*`: leakage adattativo;
- `ka`, `kv`, `kp`: guadagni della dinamica d'errore FL del terzo ordine;
- `fallback_*`, `governor_*`: protezioni pratiche del ramo FL.

### 18.4 Simboli geometrici di base usati in tutto il report

- $p = [x,y]^T$: posizione attuale del rover nel frame globale.
- $p_r = [x_r,y_r]^T$: posizione di riferimento o target desiderato.
- $p_p$: punto proiettato sul path.
- $t$: vettore tangente unitario del path nel punto proiettato.
- $n$: vettore normale unitario del path nel punto proiettato.
- $e_1$: errore longitudinale espresso nel frame body del rover.
- $e_2$: errore laterale espresso nel frame body del rover.
- $e_3$: errore di heading, cioe' differenza angolare tra orientazione desiderata e orientazione attuale.
- $e_t$: errore tangenziale lungo il path.
- $e_n$: errore normale o laterale rispetto al path.
- $e_\psi$: errore tra heading desiderato del path e heading del rover.
- $\rho$: distanza dal goal nella regolazione di postura.
- $\alpha$: errore di puntamento verso il goal.
- $\beta$: errore di orientazione finale rispetto alla posa desiderata.

### 18.5 Simboli delle superfici e dei comandi interni

- $z_1$, $z_2$: variabili di superficie / errori ricorsivi usati nei backstepping.
- $s$: superficie di tracking interna, spesso differenza tra pseudovelocita' desiderata e reale.
- $u_{cmd}$: simbolo sovraccarico nel codice. A seconda del file puo' significare:
  - accelerazione pseudo-velocita' desiderata nel ramo Caracciolo torque-level;
  - derivata di corrente desiderata o grandezza elettrica intermedia in alcuni rami Trojnacki;
  - input virtuale nel contesto FL.
- $\tau_{cmd}$: coppia ruota desiderata.
- $i_{ref}$ o $i_{cmd}$: corrente motore desiderata.
- $v_{cmd}$, $\omega_{cmd}$: comando cinematico body-level prodotto dagli outer loop.

---
