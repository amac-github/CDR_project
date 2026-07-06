<!--
Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
No license is granted for use, copying, modification, or distribution without prior written permission.
-->

# REPORT_scout_model_caracciolo

## 1. Scopo del pacchetto

Il pacchetto `scout_model_caracciolo` implementa il ramo Caracciolo. A differenza del pacchetto Trojnacki, qui il cuore del modello e' costruito attorno a:

- una rappresentazione ridotta del moto planare con coordinate pseudo-velocita';
- una definizione di output basata su un punto di look-ahead;
- una struttura teorica orientata alla feedback linearization;
- due livelli di utilizzo:
  - ramo ridotto a coppie ruota;
  - ramo esteso con dynamic extension e ingresso virtuale FL.

In termini pratici, il pacchetto fornisce:

- configurazione e validazione parametri;
- contenitori di stato e di comandi;
- cinematica dell'output di look-ahead;
- matrice di decoupling e inversione della legge FL;
- dinamica ridotta vincolata;
- plant esteso a 6 stati per il ramo FL;
- bridge di integrazione/reference handling;
- strumenti di diagnostica, relativo grado e zero dynamics;

## 2. Struttura del pacchetto

### 2.1 Root del pacchetto

Nel root di `ros2_ws/src/scout_model_caracciolo` si trovano:

- `package.xml`
- `setup.py`
- `setup.cfg`
- `config/caracciolo_params.yaml`
- `test/`
- package Python `scout_model_caracciolo/`

### 2.2 Package Python

I moduli principali sono:

- `config.py`
- `state.py`
- `outputs.py`
- `decoupling.py`
- `controller_law.py`
- `validity.py`
- `diagnostics.py`
- `reference_manager.py`
- `zero_dynamics.py`
- `control_step.py`
- `extended_fl_model_bridge.py`
- `plant.py`
- `reduction.py`
- `relative_degree.py`
- `reduced_torque_model_bridge.py`
- `caracciolo_model_check.py`
- `__init__.py`

## 3. Visione d'insieme del flusso software

Il flusso logico del pacchetto puo' essere letto cosi':

1. `caracciolo_params.yaml` definisce geometria, massa, parametri FL e parametri nominali di terreno.
2. `config.py` carica lo YAML e costruisce una configurazione immutabile, distinguendo tra sezione raw e sezione fisica derivata.
3. `state.py` formalizza stato ridotto e stato esteso.
4. `outputs.py` definisce l'output di look-ahead e le sue derivate.
5. `decoupling.py` costruisce `alpha(x)`, `beta(x)` e l'inversione FL.
6. `controller_law.py` costruisce il jerk desiderato in output space e calcola l'ingresso virtuale.
7. `reduction.py` implementa la dinamica planare ridotta, il modello di disturbo e la mappa coppie ruota.
8. `plant.py` usa la dinamica ridotta per propagare il plant esteso a 6 stati.
9. `extended_fl_model_bridge.py` collega plant esteso, riferimenti, integrazione e diagnostica.
10. `reduced_torque_model_bridge.py` fa la stessa cosa per il ramo ridotto torque-level.
11. `relative_degree.py`, `zero_dynamics.py`, `validity.py` e `diagnostics.py` forniscono interpretazione strutturale e strumenti di verifica.

## 4. Idee teoriche centrali del ramo Caracciolo

Le idee teoriche che caratterizzano questo pacchetto sono:

- il rover e' trattato come sistema planare vincolato;
- il controllo non e' costruito direttamente sul centro del rover, ma su un punto di output di look-ahead;
- la parametrizzazione dinamica usa pseudo-velocita' ridotte `eta1`, `eta2`;
- la branch FL usa dynamic extension, introducendo uno stato aggiuntivo `xi`;
- il modello ridotto e il modello esteso convivono nello stesso pacchetto.

## 6. Configurazione e parametri

Il file `config/caracciolo_params.yaml` e il modulo `config.py` fissano la struttura dei parametri.

### 6.1 Blocchi logici della configurazione

Lo YAML e' diviso in:

- `vehicle`
- `terrain_nominal`
- `modeling`
- `fl`

Il modulo `config.py` costruisce poi:

- `CaraccioloVehicleConfig`
- `CaraccioloTerrainNominalConfig`
- `CaraccioloModelingConfig`
- `CaraccioloFLConfig`
- `CaraccioloPhysicalConfig`
- `CaraccioloConfig`

### 6.2 Configurazione fisica derivata

Il punto importante e' che `physical` non e' letto direttamente dallo YAML: viene ricostruito da `vehicle + modeling`.

In particolare:

- `a = wheelbase / 2`
- `b = wheelbase / 2`
- `t = track_width / 2`
- `r = wheel_radius`
- `d0 = modeling.d0`

Questa scelta rende coerenti la geometria dichiarata e quella usata nelle equazioni provenienti dal paper di Caracciolo. 

### 6.3 Valori nominali principali

I valori piu' importanti del file sono:

- `mass = 20.0 kg`
- `inertia_z = 1.0 kg m^2`
- `wheelbase = 0.452 m`
- `track_width = 0.450 m`
- `wheel_radius = 0.10 m`
- `d0 = 0.12 m`

Parametri nominali di terreno:

- `terrain_mu = 0.0`
- `terrain_f_r = 0.0`
- `gravity = 9.81 m/s^2`

Parametri FL:

- `ka = [8, 8]`
- `kv = [14, 14]`
- `kp = [8, 8]`
- `eta1_min = 0.05`
- `max_virtual_input = [30, 30]`
- `max_condition_number = 100`
- `reference_speed_epsilon = 1e-4`

### 6.4 Vincoli geometrici e numerici

`config.py` impone delle regole pratiche:

- massa, inerzia, passo, carreggiata e raggio ruota positivi;
- `d0 > 0`
- `d0 < wheelbase / 2`
- `eta1_min > 0`
- `max_condition_number > 1`
- `reference_speed_epsilon > 0`

## 7. Stato ridotto e stato esteso

Il file `state.py` definisce due rappresentazioni.

### 7.1 Stato ridotto

`CaraccioloReducedState` usa il vettore:

$$
x_r =
\begin{bmatrix}
X & Y & \theta & \eta_1 & \eta_2
\end{bmatrix}^T
$$

dove:

- `X, Y, theta` sono la posa planare del telaio;
- `eta1, eta2` sono pseudo-velocita' del modello ridotto.

### 7.2 Stato esteso

`CaraccioloState` usa il vettore:

$$
x =
\begin{bmatrix}
X & Y & \theta & \eta_1 & \eta_2 & \xi
\end{bmatrix}^T
$$

Lo stato aggiuntivo `xi` e' la dynamic extension usata nel ramo FL.

Il file definisce:

- packing/unpacking vettoriale;
- vista `pose`;
- vista `pseudovelocity`;
- proiezione `reduced` dello stato esteso verso lo stato ridotto.

## 8. Output di look-ahead

Il ramo Caracciolo non controlla direttamente il centro del veicolo, ma un punto di look-ahead definito da `d0`.

### 8.1 Definizione dell'output

Nel file `outputs.py` l'uscita e':

$$
z =
\begin{bmatrix}
X + d_0 \cos\theta \\
Y + d_0 \sin\theta
\end{bmatrix}
$$

Questo punto e' posto davanti al telaio lungo la direzione di heading.

### 8.2 Velocita' dell'output



$$
\dot z =
\begin{bmatrix}
\cos\theta \, \eta_1 \\
\sin\theta \, \eta_1
\end{bmatrix}
$$

Quindi:

- `eta1` agisce come velocita' tangenziale del punto di look-ahead;
- `eta2` non compare direttamente in `z_dot`, ma compare nelle derivate superiori.

### 8.3 Accelerazione dell'output

$$
\ddot z =
\begin{bmatrix}
\cos\theta \, \xi + \sin\theta \, \dfrac{\eta_1 \eta_2}{d_0} \\
\sin\theta \, \xi - \cos\theta \, \dfrac{\eta_1 \eta_2}{d_0}
\end{bmatrix}
$$

Qui il termine

$$
\frac{\eta_1 \eta_2}{d_0}
$$

e' il termine di accoppiamento caratteristico del modello Caracciolo.

### 8.4 Jerk dell'output

Il jerk e' scritto in forma affine:

$$
z^{(3)} = \alpha(x) v + \beta(x)
$$

dove `v` e' l'ingresso virtuale FL.

## 9. Decoupling e feedback linearization

Il file `decoupling.py` e' il cuore teorico del ramo FL.

### 9.1 Matrice di decoupling

$$
\alpha(x) =
\begin{bmatrix}
\cos\theta & \dfrac{\eta_1}{d_0}\sin\theta \\
\sin\theta & -\dfrac{\eta_1}{d_0}\cos\theta
\end{bmatrix}
$$

### 9.2 Termine di drift

$$
\beta(x) =
\begin{bmatrix}
\dfrac{2}{d_0}\xi\eta_2\sin\theta - \dfrac{\eta_1 \eta_2^2}{d_0^2}\cos\theta \\
-\dfrac{2}{d_0}\xi\eta_2\cos\theta - \dfrac{\eta_1 \eta_2^2}{d_0^2}\sin\theta
\end{bmatrix}
$$

### 9.3 Determinante

Fattore strutturale importante è:

$$
\det(\alpha) = -\frac{\eta_1}{d_0}
$$

Quindi la singolarita' teorica della FL compare quando:

$$
\eta_1 = 0
$$

### 9.4 Inversione FL

$ r = z^{(3)}$

Il controller risolve:

$$
\alpha(x) v = r - \beta(x)
$$

quindi:

$$
v = \alpha(x)^{-1}(r - \beta(x))
$$

Il file contiene sia:

- inversione numerica via `np.linalg.solve`;
- formula chiusa esplicita.

## 10. Legge di tracking

Il file `controller_law.py` costruisce il comando FL in due fasi.

### 10.1 Errori in output space

Con riferimento `z_ref`, `z_dot_ref`, `z_ddot_ref`, `z_dddot_ref`, il codice costruisce:

- `e = z_ref - z`
- `e_dot = z_dot_ref - z_dot`
- `e_ddot = z_ddot_ref - z_ddot`

### 10.2 Jerk desiderato

La legge implementata e':

$$
z^{(3)}_{cmd} =
z^{(3)}_{ref}
 + k_a e_{ddot}
 + k_v e_{dot}
 + k_p e
$$

con guadagni applicati component-wise sui due canali dell'output.

### 10.3 Ingresso virtuale

Il comando finale del controller e':

$$
v = \alpha^{-1}(z^{(3)}_{cmd} - \beta)
$$

Scelta software fatta:

- `controller_law.py` restituisce la legge FL esatta;
- clipping, fallback o supervisione non avvengono qui, ma in livelli superiori.

## 11. Validita' operativa della FL

Il file `validity.py` distingue tra validita' teorica e validita' operativa.

I controlli sono:

- `eta1_ok`
- `determinant_ok`
- `condition_ok`
- `input_ok`

### 11.1 Soglia su `eta1`

Si richiede:

$$
|\eta_1| > \eta_{1,min}
$$

### 11.2 Determinante

Si richiede che `det(alpha)` non sia troppo vicino a zero.

### 11.3 Condizionamento numerico

Si richiede:

$$
\kappa(\alpha) \le \text{max\_condition\_number}
$$

$\kappa(\alpha)$ = numero di condizionamento

### 11.4 Ammissibilita' dell'ingresso virtuale

Se viene fornito `v`, si richiede che i suoi valori rispettino i limiti configurati.

## 12. Diagnostica del tracking

Il file `diagnostics.py` impacchetta:

- `z`, `z_dot`, `z_ddot`
- `e`, `e_dot`, `e_ddot`
- determinante del decoupling
- condition number del decoupling

Questo serve per:

- log;
- analisi di tracking;
- ispezione di punti singolari o quasi singolari.

## 13. Reference manager

Il file `reference_manager.py` e' uno dei piu' importanti dal punto di vista pratico.

### 13.1 Due modalita' di costruzione del riferimento

Il manager supporta due casi:

1. il chiamante fornisce direttamente `z`, `z_dot`, `z_ddot`, `z_dddot`;
2. il chiamante fornisce cinematica esplicita del corpo:
   `x, y, yaw, v_x, omega_z, a_x, alpha_z, jerk_x`.

### 13.2 Ricostruzione della cinematica body da `z`

Quando si parte dalla traiettoria di output, il manager ricostruisce:

- heading dal vettore tangente `z_dot`;
- $eta1 = ||z_{dot}||$
- $omega_z$ dalla curvatura istantanea:

$$
\omega_z = \frac{z_{dot,x} z_{ddot,y} - z_{dot,y} z_{ddot,x}}{||z_{dot}||^2}
$$

- $ eta2 = -d_0 \omega_z $

### 13.3 Continuita' dell'angolo

Il metodo `_continuous_heading()` evita salti spurii a $\pm \pi$.

### 13.4 Conversione verso ruote

Il manager genera anche:

$$
\omega_L = \frac{v_x - t \omega_z}{r}
\qquad
\omega_R = \frac{v_x + t \omega_z}{r}
$$

e analogamente le accelerazioni angolari ruota.

### 13.5 Famiglie di traiettorie

Il file include helper per:

- traiettoria rettilinea;
- traiettoria circolare;
- path tracking su cerchio;
- traiettoria figure-8.

## 14. Dinamica ridotta vincolata

Il file `reduction.py` implementa il nucleo meccanico del modello Caracciolo.

### 14.1 Vincolo e mappa di ammissibilita'

Il vincolo e' espresso tramite:

$$
A(q)
$$

e la mappa di ammissibilita' `S(q)` tale che:

$$
\dot q = S(q)\nu
$$

con:

$$
\nu =
\begin{bmatrix}
\eta_1 \\
\eta_2
\end{bmatrix}
$$

e:

$$
A(q)S(q)=0
$$

Nel file:

$$
S(q)=
\begin{bmatrix}
\cos\theta & -\sin\theta \\
\sin\theta & \cos\theta \\
0 & -1/d_0
\end{bmatrix}
$$

### 14.2 Velocita' generalizzate ammissibili

$$
\dot q =
\begin{bmatrix}
\cos\theta \, \eta_1 - \sin\theta \, \eta_2 \\
\sin\theta \, \eta_1 + \cos\theta \, \eta_2 \\
-\eta_2/d_0
\end{bmatrix}
$$

### 14.3 Dinamica ridotta vincolata

Il modello ridotto e':

$$
M_c \dot\nu = B_c \tau - h_c
$$

dove:

- $M_c = S^T M S$ (constrained mass matrix)
- $B_c = S^T E$ (constrained input matrix)
- $h_c = S^T M \dot S \nu + S^T c$     (constrained bias term 'h_c', geometric term `S^T M S_dot nu, projected disturbance contribution `S^T c` )

### 14.4 Matrice di massa completa

$$
M = \mathrm{diag}(m, m, I_z)
$$

### 14.5 Matrice d'ingresso completa

$$
E(q)=
\begin{bmatrix}
\cos\theta / r & \cos\theta / r \\
\sin\theta / r & \sin\theta / r \\
t / r & -t / r
\end{bmatrix}
$$

## 15. Modello di disturbo di terreno

Sempre in `reduction.py` il disturbo di terreno e' rappresentato da:

- `R_x`: longitudinal resistive force;
- `F_y`: lateral disturbance force;
- `M_r`: yaw resisting moment.

### 15.1 Velocita' di contatto ruota

Il file calcola le velocita' ai contatti ruota `x_i`, `y_i` per le quattro ruote.

### 15.2 Disturbo ridotto

Con `mu` e `f_r`, il modello calcola:

$$
R_x = f_r \frac{m g}{2}(s_{x1}+s_{x2})
$$

$$
F_y = \mu \frac{m g}{a+b}(b s_{y1} + a s_{y3})
$$

$$
M_r =
\mu \frac{abmg}{a+b}(s_{y1}-s_{y3})
 + f_r \frac{tmg}{2}(s_{x2}-s_{x1})
$$

dove `s_x`, `s_y` sono i segni delle velocita' di contatto.

Scelta importante:

- e' un modello molto compatto, basato sul segno del moto ai contatti, non su una legge di attrito continua piu' ricca.

## 16. Feedback statico verso le coppie ruota

`reduction.py` implementa due versioni della stessa mappa:

- `static_feedback_torques_general()`
- `static_feedback_torques_explicit()`

### 16.1 Forma generale

$$
\tau = B_c^{-1}(M_c u + h_c)
$$

### 16.2 Forma esplicita

Si riporta una relazione in forma chiusa:

$$
\text{longitudinal} = m u_1 + \frac{m}{d_0}\eta_2^2 + R_x
$$

$$
\text{yaw\_channel} =
\left(m + \frac{I_z}{d_0^2}\right)u_2
- \frac{m}{d_0}\eta_1\eta_2
+ F_y - \frac{M_r}{d_0}
$$

$$
\tau_1 = -\frac{r d_0}{2t}\,\text{yaw\_channel} + \frac{r}{2}\,\text{longitudinal}
$$

$$
\tau_2 = +\frac{r d_0}{2t}\,\text{yaw\_channel} + \frac{r}{2}\,\text{longitudinal}
$$

Questa e' una scelta implementativa, perche' collega:

- dinamica ridotta;
- controlli torque-level;
- plant mismatch;
- ramo FL.

## 17. Regressori e parametri ridotti

`reduction.py` implementa anche strumenti per identificazione e computed torque.

### 17.1 Parametri inerziali ridotti

$$
\pi =
\begin{bmatrix}
m \\
J_c
\end{bmatrix}
\qquad
J_c = m + \frac{I_z}{d_0^2}
$$

### 17.2 Regressore inerziale

Il file costruisce `Y_c(state, u)` tale che:

$$
\tau_c = Y_c(state, u)\,\pi
$$

### 17.3 Parametri terreno ridotti

$$
[k_\mu, k_{fr}] = [m \mu, m f_r]
$$

e il file costruisce anche il regressore di terreno e il regressore esteso completo.

## 18. Plant esteso Caracciolo

Il file `plant.py` implementa il plant a 6 stati usato dal ramo FL.

### 18.1 Caso nominale ideale

Caso ideale:

$$
\dot\eta_1 = \xi
\qquad
\dot\eta_2 = v_2
\qquad
\dot\xi = v_1
$$

### 18.2 Caso perturbato / mismatch

L'implementazione reale:

1. interpreta il comando FL come comando nominale ridotto `[xi, v2]`;
2. calcola le coppie ruota nominali con la mappa Caracciolo;
3. applica quelle coppie al plant ridotto reale con eventuali mismatch e disturbi di terreno.

Questa e' la chiave per gli studi PC1/PC2 del pacchetto.

### 18.3 Derivata di stato

Lo stato e':

$$
[X, Y, \theta, \eta_1, \eta_2, \xi]
$$

La derivata viene costruita come:

$$
\dot X = \cos\theta \eta_1 - \sin\theta \eta_2
$$

$$
\dot Y = \sin\theta \eta_1 + \cos\theta \eta_2
$$

$$
\dot\theta = -\eta_2 / d_0
$$

$$
[\dot\eta_1,\dot\eta_2]^T = \text{reduced\_acceleration}(x,v)
$$

$$
\dot\xi = v_1
$$

## 19. Bridge FL esteso

Il file `extended_fl_model_bridge.py` e' il livello di orchestrazione del ramo FL.

### 19.1 Ruolo

Il bridge:

- possiede il plant esteso;
- costruisce riferimenti;
- crea stato iniziale da riferimento;
- integra un control step;
- converte tra vista body e vista wheel;
- esporta segnali diagnostici.

### 19.2 Separazione `config` / `plant_config`

Scelta software:

- `config` = lato controller/riferimento;
- `plant_config` = lato plant reale.

Questo permette mismatch parametrici controllati.

### 19.3 Bootstrap di `eta1`

Nel caso `reference_mode="path"`, il bridge forza `eta1` a stare sopra una soglia minima per evitare di partire esattamente sulla superficie singolare della FL.

### 19.4 Segnali esportati

Il bridge esporta:

- posa e body state;
- wheel speed state;
- look-ahead output, velocity, acceleration;
- disturbo di terreno;
- errori `z_error`, `z_dot_error`, `z_ddot_error`;
- `decoupling_condition`;
- `decoupling_determinant`.

## 20. Bridge torque-level ridotto

Il file `reduced_torque_model_bridge.py` e' il bridge del ramo ridotto.

Differenze principali rispetto al bridge FL:

- stato a 5 componenti;
- comando fisico `tau = [tau1, tau2]`;
- nessuno stato `xi`;
- nessuna diagnostica FL come `decoupling_condition`.

Restano invece:

- gestione riferimenti;
- conversioni body/wheel;
- supporto a mismatch di plant;
- disturbo di terreno;
- integrazione RK4.

## 21. Validita' strutturale, relativo grado e normal form

Il file `relative_degree.py` formalizza la struttura locale dell'uscita di look-ahead.

### 21.1 Catena dell'output

Il vettore di coordinate esterne e':

$$
[z_1, \dot z_1, \ddot z_1, z_2, \dot z_2, \ddot z_2]
$$

### 21.2 Relativo grado

Fuori dalla superficie singolare `eta1 = 0`,  abbiamo:

$$
r = [3, 3]
$$

quindi:

$$
\sum r_i = 6
$$

che coincide con la dimensione dello stato esteso.

### 21.3 Conseguenza

Se il chart e' valido:

- grado relativo totale pieno;
- nessuna coordinata interna;
- sistema input-state linearizable.

### 21.4 Metodo implementativo

Il file usa:

- matrice di decoupling;
- Jacobiana numerica della catena dell'output;
- rango numerico via SVD.

Quindi non si fa una prova simbolica pura, ma un report con verifica numerica locale.

## 22. Zero dynamics

Il file `zero_dynamics.py` chiarisce un punto teorico molto importante.

### 22.1 Manifold formale di zero output

Per imporre formalmente `z = 0` con l'uscita di look-ahead, viene costruito un campione con:

$$
X = -d_0 \cos\theta
\qquad
Y = -d_0 \sin\theta
\qquad
\eta_1 = 0
\qquad
\xi = 0
$$

### 22.2 Problema strutturale

Ma proprio questa manifold impone:

$$
\eta_1 = 0
$$

e quindi cade sulla singolarita' del decoupling.

### 22.3 Conclusione

Si ha quindi la seguente interpretazione:

- fuori dalla singolarita' il chart FL e' regolare, con relativo grado pieno;
- la manifold formale di zero output cade pero' sulla superficie singolare;
- quindi la zero dynamics va interpretata geometricamente, non come dinamica interna regolare del chart FL valido.

## 23. Control step e interfacce software

Il file `control_step.py` definisce due contenitori:

- `CaraccioloExtendedFLControlStep`
- `CaraccioloTorqueControlStep`

Il primo trasporta:

- `virtual_input`
- riferimenti ruota
- riferimenti body
- `diagnostics`

Il secondo trasporta:

- `torque_cmd`
- `u_cmd`
- riferimenti ruota
- riferimenti body
- `diagnostics`

Scelta architetturale utile:

- controller e bridge scambiano pacchetti dati uniformi, non tuple ad hoc.

## 24. Superficie pubblica del pacchetto

Il file `__init__.py` re-esporta in modo esplicito:

- configurazione;
- contenitori di stato;
- bridge;
- plant;
- riduzione;
- output e decoupling;
- legge di tracking;
- diagnostica;
- validita';
- relativo grado e zero dynamics.

Infatti, il pacchetto e' pensato come libreria riutilizzabile e non solo come insieme di file interni.

## 25. Script di check rapido

Il file `caracciolo_model_check.py` costruisce un piccolo summary JSON con:

- matrici del modello;
- output e derivate;
- torque map generale ed esplicita;
- disturbo di terreno;
- dinamica del plant;
- decoupling e inversione FL.

E' utile come:

- smoke-check;
- audit numerico rapido;
- strumento didattico per vedere tutte le quantita' principali in un solo output.

## 26. Scelte implementative piu' importanti

Le scelte software piu' importanti del pacchetto sono:

- separazione netta tra ramo ridotto torque-level e ramo esteso FL;
- uscita di look-ahead come oggetto centrale del controllo;
- separazione `config` / `plant_config` per mismatch studies;
- validazione esplicita di parametri geometrici e numerici;
- uso di contenitori immutabili (`dataclass(frozen=True)`) per stato e config;
- costruzione di report strutturali espliciti per relativo grado e zero dynamics;
- esportazione API pubblica coerente via `__init__.py`.

## 27. Scelte fisiche e ingegneristiche piu' importanti

Dal punto di vista fisico/ingegneristico, le scelte piu' rilevanti sono:

- modello planare con vincolo nonholonomico;
- uso di un punto di output davanti al telaio (`d0`);
- rappresentazione ridotta del moto con `eta1`, `eta2`;
- estensione dinamica con stato `xi`;
- modello di disturbo di terreno molto compatto, basato sui segni delle velocita' di contatto;
- scelta di trattare il mismatch del plant come applicazione di coppie nominali a un modello reale perturbato;
- bootstrap di `eta1` in path mode per evitare partenze sulla singolarita' FL.

## 28. Limiti attuali del pacchetto

I limiti principali osservabili sono:

- modello planare, non 3D;
- attrito/terreno semplificati rispetto a modelli pneumatici piu' ricchi;
- forte dipendenza strutturale dal punto di singolarita' `eta1 = 0`;
- assenza di stati elettrici o attuatori dettagliati;


