<!--
Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
No license is granted for use, copying, modification, or distribution without prior written permission.
-->

# REPORT_scout_model_trojnacki

## 1. Scopo del pacchetto

Il pacchetto `scout_model_trojnacki` implementa il modello dinamico planare del rover ScoutMini secondo il ramo Trojnacki del progetto. Il suo ruolo non e' soltanto quello di fornire "un insieme di equazioni", ma di mettere a disposizione un vero plant software riutilizzabile da:

- simulazioni open-loop;
- bridge verso controller e scenari;
- generazione di riferimenti;

L'idea architetturale centrale del pacchetto e' la seguente:

1. esistono moduli "paper-faithful", cioe' aderenti il piu' possibile alle equazioni Trojnacki originali;
2. sopra questi moduli esiste un layer di assemblaggio `RoverDynamics` che introduce regolarizzazioni numeriche ingegneristiche per rendere la simulazione robusta;
3. sopra ancora esistono `model_builder`, `model_bridge_trojnacki`, `reference_manager_trojnacki`, `steady_state_trim_trojnacki` e gli script di analisi.

In altre parole: il pacchetto separa il livello "equazioni esatte" dal livello "plant simulabile in modo robusto" senza problematiche numeriche.

## 2. Struttura del pacchetto

### 2.1 Root del pacchetto

Nel root di `ros2_ws/src/scout_model_trojnacki` si trovano:

- `package.xml`
- `setup.py`
- `setup.cfg`
- `config/trojnacki_parameters.yaml`
- `scripts/`
- `test/`
- package Python `scout_model_trojnacki/`

### 2.2 Package Python

Il package Python contiene i moduli principali:

- `state_trojnacki.py`
- `kinematics.py`
- `platform_dynamics.py`
- `wheel_dynamics.py`
- `dugoff.py`
- `drive_unit.py`
- `dynamics.py`
- `model_builder.py`
- `model_bridge_trojnacki.py`
- `reference_manager_trojnacki.py`
- `steady_state_trim_trojnacki.py`
- `control_step_trojnacki.py`
- `__init__.py`

### 2.3 Script

Gli script principali sono:

- `scripts/trojnacki_open_loop.py`
- `scripts/trojnacki_plant_well_posedness.py`

### 2.4 Test

I test attualmente presenti sono:

- `test/test_equation_audit.py`
- `test/test_dynamics_solver.py`
- `test/test_open_loop_validation.py`
- `test/test_plant_well_posedness.py`
- `test/test_pure_spin_invariance.py`

## 3. Visione d'insieme del flusso software

Il flusso logico del pacchetto puo' essere visto cosi':

1. `trojnacki_parameters.yaml` definisce parametri fisici, geometrici e numerici.
2. `model_builder.py` legge il file YAML e costruisce gli oggetti `Kinematics`, `PlatformDynamics`, `WheelDynamics`, `Dugoff`, `DriveUnit`, `RoverDynamics`.
3. `RoverDynamics` e' il cuore del plant: riceve stato e tensioni, calcola la derivata di stato e fornisce snapshot diagnostici.
4. `model_bridge_trojnacki.py` adatta il plant al livello controller/scenario.
5. `reference_manager_trojnacki.py` costruisce riferimenti in coordinate output/body.
6. `steady_state_trim_trojnacki.py` risolve trim (equilibrio dinamico) per moto circolare.
7. `control_step_trojnacki.py` definisce il contenitore di comando controller.
8. Gli script `trojnacki_open_loop.py` e `trojnacki_plant_well_posedness.py` usano il plant per analisi, plot, report e verifiche.

## 4. Assunzioni teoriche di base

Le assunzioni principali del modello sono:

- moto planare del rover;
- telaio rigido;
- quattro ruote con ordine canonico:
  `front_left`, `front_right`, `back_left`, `back_right`;
- frame body `R` fissato al rover;
- frame inerziale `O` per posizione e orientazione;
- terreno orizzontale;
- interazione ruota-terreno ridotta a forze tangenziali, carico normale, coppia di attrito verticale;
- compliance radiale ruota-terreno modellata come molla lineare;
- parte elettrica modellata tramite circuito equivalente armatura motore; 
Il termine "circuito di armatura" (o circuito d'indotto) si riferisce alla parte del motore elettrico in cui viene generata la forza elettromotrice o comunque dove avviene la conversione principale dell'energia elettrica in energia meccanica.
- attrito tangenziale modellato con Dugoff;
- parte di chiusura contatto planare risolta numericamente su un problema ridotto a 2 variabili.

## 5. Rappresentazione dello stato

Il file `state_trojnacki.py` formalizza il vettore di stato canonico a 14 componenti:
$$
x =
\begin{bmatrix}
x & y & \psi &
v_{Rx} & v_{Ry} & \omega_z &
\omega_1 & \omega_2 & \omega_3 & \omega_4 &
i_1 & i_2 & i_3 & i_4
\end{bmatrix}^T
$$
dove:

- `x, y, psi` sono posa planare nel frame inerziale;
- `v_Rx, v_Ry, omega_z` sono velocita' del corpo nel frame `R`;
- `omega_i` sono le velocita' angolari ruota;
- `i_i` sono le correnti di armatura.

`TrojnackiState` e' una vista strutturata di questo vettore, con conversione:

- `from_vector()`: vettore -> oggetto strutturato (cioè estraggo le componenti);
- `as_vector()`: oggetto strutturato -> vettore.

Sono presenti anche viste ridotte:

- `pose = [x, y, yaw]`
- `body = [v_Rx, omega_z]`
- `body_full = [v_Rx, v_Ry, omega_z]`

Questa scelta e' molto importante, perche' tutto il pacchetto assume sempre lo stesso ordine del vettore di stato.

## 7. Cinematica del rover

Il file `kinematics.py` implementa le Eq. (1)-(11) del ramo Trojnacki.

### 7.1 Frame e velocita' generalizzate

Eq. (1):

$$
{}^O\dot q = [\,{}^Ov_{Rx},\; {}^Ov_{Ry},\; {}^O\omega_{0z}\,]^T
$$

$$
{}^R\dot q = [\,{}^Rv_{Rx},\; {}^Rv_{Ry},\; {}^R\omega_{0z}\,]^T
$$

O -> frame inerziale,  
R -> frame rover

### 7.2 Rotazione body -> world

Eq. (2)-(3):

$$
{}^O\dot q = {}^O_RJ \; {}^R\dot q
$$

con jacobiano di rotazione planare

$$
{}^O_RJ =
\begin{bmatrix}
\cos \psi & -\sin \psi & 0 \\
\sin \psi & \cos \psi & 0 \\
0 & 0 & 1
\end{bmatrix}
$$

Questo passo e' usato per trasformare la velocita' generalizzata dal frame del rover al frame inerziale.

### 7.3 Velocita' dei centri ruota

Eq. (4):

$$
{}^Rv_{Ai} = {}^Rv_R + {}^R\omega_0 \times {}^Rr_{Ai}
$$

cioe' ogni centro ruota ha:

- una parte comune dovuta alla traslazione del telaio;
- una parte aggiuntiva dovuta alla rotazione yaw.

### 7.4 Forma matriciale e riduzioni sinistra/destra

Eq. (5) costruisce due matrici `Mx`, `My` che rendono esplicito il legame tra:

- velocita' longitudinali ai lati;
- velocita' trasversali anteriore/posteriore;
- velocita' del corpo e yaw rate.

Eq. (6):

$$
\begin{bmatrix}
v_{Alx}\\
v_{Arx}
\end{bmatrix}
=
\begin{bmatrix}
1 & -W/2\\
1 & \;\;W/2
\end{bmatrix}
\begin{bmatrix}
v_{Rx}\\
\omega_{0z}
\end{bmatrix}
$$

W = track width, distanza tra i centri ruota sullo stesso asse

Eq. (7), forma compatta wheel-by-wheel:

$$
v_{Aix} = v_{Rx} - \omega_{0z}\,\mathrm{sgn}(y_{Ai})\,\frac{W}{2}
$$

### 7.5 Velocita' di slip e ricostruzione inversa

Eq. (9):

$$
{}^Rv_{Si} =
\begin{bmatrix}
v_{Aix} - \omega_i r_i \\
v_{Aiy} \\
0
\end{bmatrix}
$$

Eq. (8), relazione inversa:

$$
{}^Rv_{Ai} =
\begin{bmatrix}
\omega_i r_i + v_{Six} \\
v_{Siy} \\
0
\end{bmatrix}
$$

Interpretazione fisica:

- `v_Aix` e' la velocita' longitudinale del centro ruota;
- `omega_i r_i` e' la velocita' tangenziale imposta dalla rotazione ruota;
- la differenza tra le due quantità produce slip longitudinale.

### 7.6 Slip ratio

Eq. (10):

$$
\lambda_i =
\begin{cases}
0, & \max(|v_{Aix}|,\;|\omega_i r_i|)=0 \\
-\dfrac{v_{Six}}{\max(|v_{Aix}|,\;|\omega_i r_i|)}, & \text{altrimenti}
\end{cases}
$$

Questa scelta normalizza lo slip usando la scala di velocita' dominante tra:

- velocita' del contatto rispetto al suolo;
- velocita' tangenziale imposta dalla ruota.

### 7.7 Slip angle

Eq. (11):

$$
\alpha_i =
\begin{cases}
0, & |v_{Aiy}| = 0 \\
\arctan2(v_{Aiy}, |v_{Aix}|), & \text{altrimenti}
\end{cases}
$$

Il valore assoluto in denominatore e' intenzionale e coerente con la formulazione Trojnacki.

## 8. Modello Dugoff

Il file `dugoff.py` implementa le Eq. (16)-(19).

### 8.1 Riduzione della frizione con slip speed

Eq. (18):

$$
\mu_i = \mu_0 (1 - A_s V_{Si})
$$

$$
V_{Si} = v_{Aix}\sqrt{\lambda_i^2 + \tan^2(\alpha_i)}
$$

Significato:

- `mu_0` e' il coefficiente di aderenza nominale;
- `A_s` riduce l'aderenza disponibile al crescere dello slip combinato;
- `V_Si` misura un'intensita' di slip combinata longitudinale/laterale.

### 8.2 Variabile di saturazione Dugoff

Eq. (17):

$$
z_i =
\frac{
\mu_i F_{Aiz}(1-\lambda_i)
}{
2\sqrt{(C_a\lambda_i)^2 + (C_b\tan\alpha_i)^2}
}
$$

$$
f(z_i)=
\begin{cases}
z_i(2-z_i), & z_i < 1 \\
1, & z_i \ge 1
\end{cases}
$$

Interpretazione:

- `z_i` misura quanto la ruota e' in zona lineare o satura;
- `f(z_i)` e' il fattore che modula le forze tangenziali.

### 8.3 Forze tangenziali

Eq. (16):

$$
F_{Aix} = \frac{C_a \lambda_i}{1-\lambda_i} f(z_i)
$$

$$
F_{Aiy} = -\frac{C_b \tan(\alpha_i)}{1-\lambda_i} f(z_i)
$$

### 8.4 Coefficienti di aderenza normalizzati

Eq. (19):

$$
\mu_{ix} = \frac{F_{Aix}}{F_{Aiz}},
\qquad
\mu_{iy} = \frac{F_{Aiy}}{F_{Aiz}}
$$

### 8.5 Scelta implementativa importante

`dugoff.py` e' il modulo "esatto" del paper. Non introduce:

- clipping;
- smoothing;
- regolarizzazione;
- protezioni per casi singolari.

Queste protezioni sono introdotte piu' tardi in `dynamics.py`.

## 9. Dinamica della piattaforma

Il file `platform_dynamics.py` implementa Eq. (12)-(15), (23)-(24).

### 9.1 Equazione traslazionale completa

Eq. (12):

$$
m_R a_{CM} = \sum_i F_{Ai} + m_R g_R
$$

E' semplicemente la seconda legge di Newton scritta nel frame del rover.

### 9.2 Equazione rotazionale completa

Eq. (13):

$$
I_R \epsilon_0 + \omega_0 \times (I_R \omega_0)
=
\sum_i \left( T_{Ai} + (r_{Ai}-r_{CM}) \times F_{Ai} \right)
$$

Qui compaiono:

- i momenti diretti `T_Ai`;
- i momenti delle forze rispetto al centro di massa;
- il termine giroscopico `omega x (I omega)`.

### 9.3 Ripartizione dei carichi normali sulle quattro ruote

Eq. (14):

$$
F_{Aiz} =
\frac{
m_R(g y_{CM} - a_{CMy}(r+z_{CM})) \,\mathrm{sgn}(y_{Ai})
}{
2W
}
+
\frac{
m_R(g x_{CM} - a_{CMx}(r+z_{CM})) \,\mathrm{sgn}(x_{Ai})
}{
2L
}
+
\frac{m_R g}{4}
$$

Questa equazione distribuisce il carico normale sulle quattro ruote, includendo:

- termine statico di quarto-carico `m_R g / 4`;
- trasferimento di carico longitudinale;
- trasferimento di carico laterale;
- effetto della posizione del centro di massa.

### 9.4 Deformazione radiale

Eq. (15):

$$
F_{Aiz} = k_r \Delta r_i
\qquad \Longleftrightarrow \qquad
\Delta r_i = \frac{F_{Aiz}}{k_r}
$$

Scelta fisica: contatto ruota-terreno ridotto a molla radiale lineare.

### 9.5 Accelerazioni planari ridotte

Eq. (23):

$$
a_{CMx} = \frac{\sum_i F_{Aix}}{m_R},
\qquad
a_{CMy} = \frac{\sum_i F_{Aiy}}{m_R}
$$

Questa e' la riduzione planare dell'equazione traslazionale.

### 9.6 Accelerazione yaw planare

Eq. (24):

$$
\epsilon_{0z} =
\frac{
\sum_{i \in Rw} F_{Airx} w_r
- \sum_{i \in Lw} F_{Ailx} w_l
+ \sum_{i \in Fw} F_{Aify} l_f
- \sum_{i \in Bw} F_{Aiby} l_b
+ \sum_i T_{Aiz}
}{
I_{Rz}
}
$$

Questa equazione ci dice che il momento yaw nasce da:

- forze longitudinali con braccio laterale;
- forze laterali con braccio longitudinale;
- coppie verticali da attrito di contatto.

## 10. Dinamica ruota-contatto

Il file `wheel_dynamics.py` implementa Eq. (20)-(22), (25)-(27).

### 10.1 Angolo di contatto

Eq. (20):

$$
\vartheta_i = \arccos\left(\frac{r_i - \Delta r_i}{r_i}\right)
$$

### 10.2 Lunghezza di contatto

Sempre Eq. (20):

$$
a_i = 2r_i\sin(\vartheta_i)
$$

### 10.3 Raggio efficace del contatto

Eq. (21):

$$
R_{ci} = \frac{\sqrt{a_i^2 + b^2}}{4}
$$

### 10.4 Coppia d'attrito verticale

Eq. (22):

$$
T_{Aiz} = -\mu_k F_{Aiz} R_{ci}\,\mathrm{sgn}(\omega_{0z})
$$

Questa coppia si oppone al moto yaw del rover.

### 10.5 Bilancio di coppia ruota

Eq. (25), lato sinistro:

$$
I_{Wy} \epsilon_i
$$

Eq. (25), lato destro:

$$
\tau_i - F_{Aix}r_i - F_{Aiz}r_i f_r \,\mathrm{sgn}(\omega_i)
$$

Eq. (26), dinamica diretta:

$$
\epsilon_i =
\frac{
\tau_i - F_{Aix}r_i - F_{Aiz}r_i f_r \,\mathrm{sgn}(\omega_i)
}{
I_{Wy}
}
$$

Eq. (27), dinamica inversa:

$$
\tau_i =
I_{Wy}\epsilon_i + F_{Aix}r_i + F_{Aiz}r_i f_r \,\mathrm{sgn}(\omega_i)
$$

Interpretazione:

- `tau_i` accelera la ruota;
- `F_Aix r_i` rappresenta il carico longitudinale resistente;
- `F_Aiz r_i f_r sgn(omega_i)` rappresenta una perdita di tipo rolling resistance.

## 11. Drive unit elettromeccanica

Il file `drive_unit.py` implementa Eq. (28)-(30).

### 11.1 Dinamica di corrente

Eq. (28):

$$
\dot I_i =
\frac{
U_i - k_e n_d \omega_i - R_d I_i
}{
L_d
}
$$

Significato:

- `U_i` spinge la corrente;
- `k_e n_d omega_i` e' la back-EMF;
- `R_d I_i` e' la caduta resistiva.

### 11.2 Conversione corrente -> coppia

Eq. (28):

$$
\tau_i = \eta_d n_d k_m I_i
$$

### 11.3 Inversione coppia -> corrente

Eq. (29):

$$
I_i = \frac{\tau_{di}}{\eta_d n_d k_m}
$$

### 11.4 Inversione feedforward tensione

Eq. (29):

$$
U_i = L_d \dot I_i + k_e n_d \omega_{id} + R_d I_i
$$

### 11.5 Potenza elettrica

Eq. (30):

$$
p_i = |U_i I_i|
$$

Scelta implementativa:

- il modulo restituisce una potenza in modulo, utile come diagnostica.

## 12. Il cuore del pacchetto: `RoverDynamics`

Il file `dynamics.py` e' il punto di integrazione di tutto il plant.

### 12.1 Idea architetturale

`RoverDynamics` non e' una semplice somma di moduli. E' il layer che:

- usa i moduli esatti (`kinematics`, `platform_dynamics`, `wheel_dynamics`, `dugoff`, `drive_unit`);
- costruisce uno strato robusto per simulazione;
- risolve la chiusura planare del contatto;
- assembla la derivata di stato completa.

### 12.2 Stato default e memoria runtime

`RoverDynamics` mantiene una memoria runtime minima:

- `_last_planar_accel`
- `_last_lm_mu`

Questa serve per warm-start del solver planare ridotto.

### 12.3 Regolarizzazioni numeriche introdotte

Il layer robusto introduce diverse scelte ingegneristiche:

- regolarizzazione di `lambda_i` e `alpha_i`;
- bounding del carico normale effettivo;
- regolarizzazione del contatto in prossimita' di slip nullo;
- smoothing del segno con `tanh` per yaw e wheel spin come anche suggerito dal paper;
- fade (cioè smorzamento) delle forze tangenziali vicino a regime quasi fermo;
- clipping del carico normale tramite `contact_deflection_ratio_max`;
- margini su slip e passo di differenze finite.

Quindi la scelta implementativa è: non si simula "l'equazione grezza", ma una sua versione resa numericamente utilizzabile per evitare esplosioni numeriche poco adatte ad una simulazione realistica.

### 12.4 Slip engineering regularized

Il metodo `_regularized_slip_state()` costruisce una versione robusta di:

- slip longitudinale;
- slip laterale;
- slip speed;
- slip activity.

In particolare, `slip_activity` pesa gradualmente l'intensita' del contatto tangenziale:

$$
\mathrm{slip\_activity} =
\frac{V_{slip}}{\sqrt{V_{slip}^2 + V_{floor}^2}}
$$

cioe' 0 vicino allo zero-slip, 1 in regime ben eccitato.

### 12.5 Risposta Dugoff regolarizzata

Il metodo `_regularized_tire_response()` applica una pipeline:

1. slip seeds regolarizzati;
2. carico normale effettivo `F_Aiz_eff`;
3. coefficiente di attrito ridotto `mu_i`;
4. costruzione di `z_i` e `f_z`;
5. calcolo di `F_Aix`, `F_Aiy`;
6. proiezione finale sul limite di trazione;
7. fade delle forze con `slip_activity`.

Scelta implementativa cruciale:

- nel limite di slip nullo, il codice forza `z_i = inf`, `f_z = 1`, ma mantiene forze tangenziali nulle, evitando singolarita' spurie.

### 12.6 Coppia verticale e dinamica ruota regolarizzate

Il layer robusto sostituisce:

- `sgn(omega_0z)` con una smooth sign per la coppia verticale;
- `sgn(omega_i)` con una smooth sign per la dinamica di spin ruota.

Questo evita discontinuita' numeriche esatte durante attraversamenti di zero.

### 12.7 Problema ridotto di chiusura planare

La chiusura planare e' il nucleo numerico del plant.

L'incognita non e' l'intero stato di contatto, ma solo:

$$
a_{xy} = [a_{CMx}, a_{CMy}]^T
$$

Da una guess di `a_xy`, il codice:

1. ricostruisce `F_Aiz` con Eq. (14);
2. ricostruisce `F_Aix, F_Aiy` con Dugoff regolarizzato;
3. ricostruisce l'accelerazione planare implicita via Eq. (23);
4. definisce il residuo:

$$
r(a_{xy}) = a_{xy} - a_{xy}^{rhs}
$$

Il solver cerca quindi il punto fisso coerente tra:

- accelerazione ipotizzata;
- forze che tale accelerazione genera;
- accelerazione che quelle forze implicano.

### 12.8 Jacobiano e solve LM

Il Jacobiano del residuo e' ottenuto a differenze finite.

Il solve usa una variante Levenberg-Marquardt su 2 variabili:

$$
(J^T J + \mu I)\,\Delta = -J^T r
$$

e poi:

$$
a_{trial} = a + \Delta
$$

Se il residuo migliora, la step viene accettata e `mu` diminuisce; altrimenti `mu` aumenta.

### 12.9 Derivata di stato completa

Una volta chiuso il problema planare, `state_derivative()` costruisce:

- `O_qdot` dalla cinematica;
- `a_CMx, a_CMy` dal solve planare;
- `epsilon_0z` da Eq. (24);
- `di_i_dt` da Eq. (28);
- `tau_i` da Eq. (28);
- `epsilon_i` dalla dinamica ruota regolarizzata.

La derivata del corpo in frame `R` e' poi assemblata come:

$$
\dot v_{Rx}
=
a_{CMx} + \epsilon_{0z} y_{CM} + \omega_{0z} v_{Ry} + \omega_{0z}^2 x_{CM}
$$

$$
\dot v_{Ry}
=
a_{CMy} - \epsilon_{0z} x_{CM} - \omega_{0z} v_{Rx} + \omega_{0z}^2 y_{CM}
$$

con:

$$
\dot \omega_{0z} = \epsilon_{0z}
$$

$$
\dot \omega_i = \epsilon_i
$$

$$
\dot i_i = \frac{U_i - k_e n_d \omega_i - R_d i_i}{L_d}
$$

Questa parte e' fondamentale: il pacchetto non usa direttamente `a_CMx, a_CMy` come `dot(v_Rx), dot(v_Ry)`, ma ricostruisce correttamente l'accelerazione nel frame del rover tenendo conto del centro di massa.

### 12.10 Audit snapshot

`audit_snapshot()` espone tutte le quantita' intermedie principali:

- velocita' world/body;
- slip raw ed effective;
- carichi normali raw/effective;
- forze tangenziali;
- coppie verticali;
- accelerazioni planari;
- iterazioni e residuo solver;
- attivita' delle regolarizzazioni.

Questo e' il punto chiave che rende possibile:

- debugging fisico;
- plotting;
- report;
- test di equazione;
- audit numerico che si può fare con dei test a parte.

## 13. Costruzione del modello dai parametri

Il file `model_builder.py` implementa il passaggio:

`YAML -> oggetti modello`.

### 13.1 File parametri di default

`default_parameter_path()` cerca il file in due posti:

1. albero sorgente;
2. `share/` installato ROS tramite `ament_index_python`.

### 13.2 Dotted-path resolution

Le entry nel blocco `constructor_map` del YAML sono riferimenti del tipo:

- `platform.L_m`
- `dugoff.mu_0`
- `drive_unit.k_t_N_m_per_A`

`model_builder.py` risolve questi path puntati dentro lo stesso albero YAML e poi costruisce:

- `Kinematics`
- `Dugoff`
- `PlatformDynamics`
- `WheelDynamics`
- `DriveUnit`
- `RoverDynamics`

### 13.3 Separazione `constructor_map` / `runtime`

Scelta software:

- `constructor_map` = argomenti fisici/geometrici per i sottosistemi;
- `runtime` = parametri numerici del layer `RoverDynamics`.

Questo evita di mischiare costanti fisiche e costanti di solver.

## 14. Parametri nominali e scelte ingegneristiche

Il file `config/trojnacki_parameters.yaml` e' uno degli elementi rilevanti del pacchetto.

### 14.1 Distinzione fra blocchi

Il file separa:

- `metadata`
- `official_datasheet`
- `derived_geometry`
- `platform`
- `wheel`
- `dugoff`
- `drive_unit`
- `runtime`
- `operating_limits`
- `constructor_map`

Non tutti i blocchi sono "attivi" per il builder:

- `official_datasheet` e `operating_limits` sono soprattutto documentativi;
- `constructor_map` e `runtime` sono quelli usati direttamente dal builder.

### 14.2 Scelte geometriche

Scelte nominali importanti:

- wheelbase `L = 0.452 m`
- track `W = 0.450 m`
- raggio ruota `r = 0.0875 m`
- larghezza ruota `b = 0.08 m`
- posizioni ruota centrate in `R`

Ordine ruote:

$$
[FL,\; FR,\; RL,\; RR]
$$

### 14.3 Scelte massa e inerzia

Il modello usa:

- massa piattaforma `m_R = 20 kg`
- tensore d'inerzia diagonale 

Scelta esplicita:

- `I_R` e' diagonalizzato, coerente con l'uso planare del modello.

### 14.4 Centro di massa

Scelta nominale:

- `x_CM = 0`
- `y_CM = 0`

Motivazione:

- il datasheet non pubblica offset orizzontali;
- una baseline centrata evita di introdurre bias arbitrari nei controller e nei test open-loop.

### 14.5 Rigidezza radiale

`k_r = 80000 N/m`

motivata per ottenere deformazioni statiche coerenti con massa rover e payload standard.

### 14.6 Parametri Dugoff

Scelte progettuali:

- `mu_0 = 0.65`
- `C_a = 160`
- `C_b = 110`
- `A_s = 0.03`

Queste scelte cercano di mantenere il modello:

- compatibile con il datasheet;
- fisicamente plausibile;
- sufficientemente "realistico" per simulazioni di controllo.

### 14.7 Drive unit

Scelta ingegneristica esplicita:

- direct-drive equivalente con `n = 1`

perche' il manuale non pubblica rapporto di riduzione e costanti motore dettagliate.

Sono poi definiti:

- `R_a`
- `L_a`
- `k_b`
- `k_t`
- `eta_d`

### 14.8 Parametri runtime

Il blocco `runtime` contiene scelte numeriche:

- tolleranze del solver;
- damping LM;
- margini su slip;
- soglie di regolarizzazione;
- smooth sign gains;
- floor per fade delle forze vicino a zero-slip.

Queste non sono proprieta' fisiche del rover, ma proprieta' del plant simulabile.

## 15. Bridge, riferimenti e trim

### 15.1 `model_bridge_trojnacki.py`

Questo file fa da adattatore tra plant e livelli superiori.

Funzioni principali:

- costruzione/configurazione del plant;
- build di plant ausiliari con override parametrici;
- conversione tra riferimento body e riferimento ruote;
- integrazione RK4 di uno step di controllo;
- estrazione segnali diagnostici;
- supporto a `wheel_bench_mode`;
- accesso al trim circolare.

#### Modalita' `wheel_bench`

In questa modalita':

- si evolvono solo dinamica ruote e correnti;
- lo stato del corpo viene congelato.

E' una scelta molto utile per test di sottosistema e identificazione.

### 15.2 `reference_manager_trojnacki.py`

Questo modulo costruisce riferimenti `TrojnackiReferenceSample`.

Punto concettuale:

- nel ramo Trojnacki l'output `z` e' semplicemente:

$$
z = [x,\; y]
$$

Quando si parte da un moto body esplicito, il manager ricostruisce:

- `z`
- `z_dot`
- `z_ddot`
- `z_dddot`

proiettando velocita', accelerazioni e jerk nel frame world.

Quando invece si parte direttamente da una traiettoria in output space, ricostruisce:

- heading;
- speed;
- yaw rate;
- yaw acceleration.

La continuita' dell'angolo e' garantita da `_continuous_heading()`, che evita salti artificiali a `+-pi`.

### 15.3 `steady_state_trim_trojnacki.py`

Questo file risolve il trim circolare stazionario.

L'incognita scelta e':

$$
[v_{Ry},\; \omega_{left},\; \omega_{right}]
$$

cioe':

- velocita' laterale del corpo;
- velocita' ruota lato sinistro;
- velocita' ruota lato destro.

Da questa tripla il solver:

1. costruisce uno stato di contatto coerente;
2. ricostruisce carichi e forze;
3. ricava la coppia richiesta;
4. ricava corrente e tensione di trim;
5. misura il residuo sulle dinamiche body.

Il solve usa:

- Jacobiano a differenze finite;
- least-squares;
- damping/backtracking;
- warm-start da ultima soluzione.

Questa e' una scelta molto pratica: il trim e' risolto in uno spazio piccolo ma fisicamente significativo.

### 15.4 `control_step_trojnacki.py`

Definisce il pacchetto di controllo di un singolo step:

- `voltage`
- `wheel_theta_ref`
- `wheel_omega_ref`
- `wheel_alpha_ref`
- `torque_cmd`
- `current_cmd`
- `body_reference`
- `body_reference_dot`
- `u_cmd`
- `diagnostics`

E' un contenitore software, ma molto importante architetturalmente: standardizza l'interfaccia tra controller e plant.

## 16. API pubblica del pacchetto

`__init__.py` esporta:

- `build_model`
- `build_model_from_dict`
- `default_parameter_path`
- `load_parameter_dict`
- `TrojnackiControlStep`
- `TrojnackiModelBridge`
- `TrojnackiReferenceManager`
- `TrojnackiReferenceSample`
- `TrojnackiCircleTrimResult`
- `TrojnackiCircleTrimSolver`
- `TrojnackiState`

## 17. Script di analisi

### 17.1 `scripts/trojnacki_open_loop.py`

Questo script esegue scenari open-loop di esplorazione del plant.

Scenari inclusi:

- `rest_equilibrium`
- `common_mode_launch`
- `in_place_spin`
- `forward_brake_reverse`
- `mixed_combined_slip`

Per ciascuno:

1. simula da fermo;
2. integra con RK4;
3. salva log completi in `.npz`;
4. calcola summary metrics;
5. genera figure;
6. scrive `summary.json`, `README.md`, `manifest.json`.

Le metriche includono:

- path length;
- picchi di velocita', corrente, coppia, potenza;
- picchi di slip e forze;
- residui solver;
- attivita' di clipping e zero-slip branch.

Questo script e' utile per capire:

- risposta fisica del plant;
- risposta numerica del layer robusto;
- fragilita' open-loop del modello.

### 17.2 `scripts/trojnacki_plant_well_posedness.py`

Questo e' uno script diagnostico del pacchetto.

Analisi implementate:

- zero-crossing sweep;
- continuita' locale;
- simmetria common-mode;
- dt refinement;
- boundedness scenario-based;
- solver robustness map;
- tail ripple;
- parameter sensitivity;
- linearization diagnostics.

#### Zero-crossing

Verifica che vicino a slip/velocita' minimi:

- residui solver;
- forze tangenziali;
- accelerazioni ruota

rimangano limitati.

#### Continuita' locale

Misura un rapporto di amplificazione del tipo:

$$
\frac{\|df\|}{\|d[x,u]\|}
$$

per piccolissime perturbazioni random di stato e input.

#### Simmetria common-mode

Verifica che un comando perfettamente simmetrico non generi:

- differenze left-right;
- `v_Ry` spurio;
- yaw rate spurio.

#### Time-step refinement

Confronta lo stato finale simulato a:

- `dt`
- `dt/2`
- `dt/4`

per verificare consistenza numerica.

#### Solver robustness map

Campiona casi random di contatto e misura:

- residui;
- iterazioni;
- convergenza;
- slip effective.

#### Tail ripple

Controlla se, in coda a uno scenario common-mode, compaiono oscillazioni persistenti in:

- `epsilon_i`
- `F_Aix`

#### Parameter sensitivity

Applica perturbazioni `+-10%` a parametri selezionati e misura:

$$
\frac{\|f_{varied} - f_{base}\|}{\|f_{base}\|}
$$

#### Linearization diagnostics

Costruisce matrici locali:

- `A = df/dx`
- `B = df/du`

con differenze finite e controlla:

- finitezza;
- scala;
- rango di `B`;
- condizionamento di `B^T B`.

## 18. Strategia di test

Il pacchetto ha una struttura di test.

### 18.1 `test_equation_audit.py`

Scopo:

- verificare che le implementazioni `eq_*` rispettino l'algebra prevista;
- controllare ordine dei termini, segni, matrici e relazioni inverse.

Questo test lavora molto vicino alla matematica del paper.

### 18.2 `test_dynamics_solver.py`

Scopo:

- verificare che il solver planare chiuda coerentemente il loop Eq. (14) + Eq. (23);
- confrontare `state_derivative()` con `audit_snapshot()`;
- garantire consistenza tra solve contatto e solve carichi normali.

### 18.3 `test_open_loop_validation.py`

Scopo:

- stressare la versione regolarizzata del plant in casi numericamente delicati;
- verificare assenza di NaN, spike incontrollati, discontinuita' distruttive;
- testare scenari open-loop rappresentativi.

### 18.4 `test_plant_well_posedness.py`

Scopo:

- replicare in forma test automatica i controlli concettuali dello script di well-posedness;
- validare soglie di continuita', simmetria, boundedness, refinement, ripple, sensibilita'.

### 18.5 `test_pure_spin_invariance.py`

Scopo:

- verificare che lo stato di pure spin sia coerente con la teoria;
- controllare che il plant non introduca accelerazioni planari spurie in pura rotazione;
- distinguere feedforward coerente dal semplice comando simmetrico non coerente.


## 19. Scelte implementative piu' importanti

Le scelte che piu' caratterizzano il pacchetto sono:

- separazione netta tra moduli esatti e layer robusto;
- solve ridotto su `a_CMx, a_CMy` invece di solve contatto piu' grande;
- warm-start del solver planare;
- smoothing del segno per evitare discontinuita' dure;
- fade delle forze vicino a zero-slip;
- clipping fisicamente motivato dei carichi normali;
- bridge software che separa plant, riferimenti, trim e diagnostica;
- copertura di test sia teorici sia numerici.

## 20. Scelte fisiche e ingegneristiche piu' rilevanti

Dal punto di vista fisico/ingegneristico, le scelte piu' importanti sono:

- massa nominale 20 kg coerente con datasheet;
- geometria ruote/assetto nominale esplicitata ;
- centro di massa nominalmente centrato in orizzontale;
- rigidezza radiale lineare scelta per deformazioni plausibili;
- drive unit equivalente direct-drive per mancanza di dati completi;
- parametri Dugoff scelti come stima ingegneristica plausibile;
- runtime thresholds pensati per rendere simulabile il modello in presenza di regimi quasi singolari.

Il pacchetto e' quindi un compromesso tra:

- fedelta' teorica al ramo Trojnacki;
- mancanza di alcuni dati reali di datasheet;
- necessita' di avere un plant numericamente robusto e usabile in controllo e analisi.

## 21. Limiti attuali del pacchetto

I principali limiti osservabili sono:

- modello planare, non 3D completo;
- contatto ruota-terreno semplificato;
- parametri fisici non tutti identificati sperimentalmente;


