<!--
Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
No license is granted for use, copying, modification, or distribution without prior written permission.
-->

# REPORT scout_experiments

## 1. Scopo del pacchetto

Il pacchetto `scout_experiments` e' il livello del progetto in cui i modelli, i controllori, gli scenari e le analisi strutturali vengono messi davvero al lavoro dentro simulazioni ripetibili.

Dal punto di vista architetturale:

- `scout_model_trojnacki` e `scout_model_caracciolo` definiscono i plant e i bridge modello-controllo;
- `scout_controllers` definisce le leggi di controllo;
- `scout_scenarios` definisce i riferimenti e le eccitazioni;
- `scout_structural_analysis` studia accessibilita', osservabilita', identificabilita' e zero dynamics;
- `scout_experiments` costruisce gli esperimenti completi, li esegue, raccoglie i segnali, calcola metriche, salva i JSON, genera figure e produce report finali.

Quindi il pacchetto implementa la pipeline:

$$
\text{scenario} \;\to\; \text{reference generator} \;\to\; \text{controller} \;\to\; \text{model bridge} \\ \to\; \text{simulation engine} \;\to\; \text{report}.
$$

## 2. Idea del pacchetto

L'idea del pacchetto e' la seguente:

1. si sceglie una famiglia di scenari significativi;
2. si esegue il closed-loop con un dato controllore e un dato plant;
3. si registrano stato, riferimenti, comandi, segnali diagnostici e metriche;
4. si riusa questo stesso artifact in report successivi, cosi' non si ricalcola tutto ogni volta;
5. si confrontano le prestazioni con i risultati teorici e strutturali.

Questa scelta ha tre vantaggi:

- separa in modo pulito simulazione e report;
- rende ripetibili gli sperimenti;
- permette di collegare direttamente risultati numerici e teoria del progetto.

## 3. Struttura generale del pacchetto

I file del pacchetto si dividono in sei famiglie principali.

### 3.1 API minima

- `__init__.py`

Esporta i due simulatori chiave:

- `ClosedLoopSimulatorCaracciolo`
- `SimulationResultCaracciolo`
- `ClosedLoopSimulatorTrojnacki`
- `SimulationResultTrojnacki`

La scelta evita di importare subito tutto il sottosistema di modelli, controller, plotting e report.

### 3.2 Helper comuni

- `caracciolo_report_common.py`
- `report_common_trojnacki.py`

Qui si trovano:

- etichette dei controller;
- convenzioni sui path di output;
- serializzazione JSON di array NumPy;
- definizioni dei casi standard;
- compressione dei report strutturali in riassunti riusabili dai report sperimentali.

### 3.3 Motori di simulazione

- `simulation_engine_caracciolo.py`
- `simulation_engine_trojnacki.py`

Questi moduli implementano il nucleo comune di esecuzione del closed-loop.

### 3.4 Launcher e plotting di simulazioni singole

- `closed_loop_simulation_caracciolo.py`
- `closed_loop_simulation_trojnacki.py`

Questi script:

- istanziano plant e controller;
- lanciano una singola simulazione;
- generano le figure standard.

### 3.5 Report tematici e integrati

Ramo Caracciolo:

- `joint_pd_report_caracciolo.py`
- `computed_torque_report_caracciolo.py`
- `backstepping_report_caracciolo.py`
- `adaptive_report_caracciolo.py`
- `feedback_linearization_report_caracciolo.py`
- `caracciolo_identification_report.py`
- `caracciolo_real_rover_identification_report.py`
- `caracciolo_real_rover_report.py`
- `caracciolo_structural_control_report.py`
- `caracciolo_controllability_report.py`
- `caracciolo_observability_gramian_report.py`
- `caracciolo_zero_dynamics_report.py`
- `caracciolo_final_integrated_report.py`

Ramo Trojnacki:

- `closed_loop_report_trojnacki.py`
- `trojnacki_structural_control_report.py`
- `trojnacki_robustness_report.py`

### 3.6 Studi di identificazione

- `pc1_identifiability_sweep_trojnacki.py`
- `pc2_tracking_gain_sweep_trojnacki.py`
- `wheel_drive_identifiability_trojnacki.py`

### 3.7 Real-rover wrapper

- `caracciolo_real_rover_profiles.py`
- `caracciolo_real_rover_bridge.py`

Questi file servono per modellare una simulazione piu' realistica del rover, senza cambiare le equazioni nominali del plant.

## 4. Il cuore operativo: i simulation engine

### 4.1 Perche' esistono due engine

Esistono due engine distinti perche':

- il ramo Caracciolo e il ramo Trojnacki hanno plant diversi;
- i rispettivi controller espongono segnali diversi;
- i bridge di modello hanno API simili ma non identiche.

Tuttavia la logica di esecuzione e' la stessa.

### 4.2 Dati fondamentali

In entrambi gli engine il risultato finale e' una struttura del tipo

$$
\text{SimulationResult} =
(\text{time}, \text{state}, \text{reference}, \text{control}, \text{signals}, \text{diagnostics}, \text{summary}).
$$

con:

- `time`: vettore dei tempi \( t_k \);
- `state`: storia dello stato \( x(t_k) \);
- `reference`: riferimenti scenario/controller;
- `control`: comandi applicati o richiesti;
- `signals`: segnali di stato e segnali derivati dal model bridge;
- `diagnostics`: variabili interne del controller o del wrapper;
- `summary`: metriche finali scalari.

### 4.3 Passo di integrazione

Quando il model bridge non fornisce un integratore dedicato, il pacchetto usa RK4:

$$
k_1 = f(x_k, u_k)
$$

$$
k_2 = f\!\left(x_k + \frac{\Delta t}{2}k_1, u_k\right)
$$

$$
k_3 = f\!\left(x_k + \frac{\Delta t}{2}k_2, u_k\right)
$$

$$
k_4 = f(x_k + \Delta t\, k_3, u_k)
$$

$$
x_{k+1} = x_k + \frac{\Delta t}{6}\left(k_1 + 2k_2 + 2k_3 + k_4\right).
$$

Questa scelta e' molto naturale per il progetto:

- e' accurata per simulazioni offline;
- e' semplice da confrontare con le derivate di stato dei modelli;
- evita di dipendere da solver esterni piu' pesanti.

### 4.4 Logica

Per ogni istante \( t_k \) l'engine fa:

1. campiona il riferimento dallo scenario;
2. costruisce lo stato osservato dal controller;
3. esegue `controller.update(...)`;
4. lascia al model bridge la possibilita' di post-processare il comando;
5. integra il plant;
6. salva stato, segnali, comandi e diagnostica.

Questa struttura e' importante perche' rende i report comparabili: ogni esperimento produce artifact con lo stesso schema logico.

## 5. Chi decide cosa e' “riferimento”, cosa e' “comando” e cosa e' “segnale”

### 5.1 `reference`

`reference` rappresenta il contenuto esterno imposto dallo scenario:

- posa desiderata;
- pseudovelocita' o body reference;
- wheel references;
- look-ahead output reference nel ramo Caracciolo;
- eccitazioni di identificazione nel ramo Trojnacki.

### 5.2 `control`

`control` contiene il comando emesso dal controller.

A seconda del ramo puo' contenere:

- `voltage`
- `torque`
- `current`
- `u_cmd`
- `virtual_input`

Questa distinzione e' fondamentale:

- nel Trojnacki il layer elettrico e' parte naturale del controllo;
- nel Caracciolo il comando e' spesso torque-level o virtual-input-level.

### 5.3 `signals`

`signals` contiene quantita' “fisiche” o “bridge-level”, cioe' segnali derivati dal plant:

- posa;
- velocita' body;
- wheel speed;
- corrente;
- look-ahead output;
- eventuali segnali del wrapper real-rover.

### 5.4 `diagnostics`

`diagnostics` contiene segnali interni di interpretazione:

- errori di tracking;
- governor scale;
- fallback flag;
- parametri stimati;
- condizioni di identifiabilita' locale;
- indicatori di saturazione, delay, lag.

Questa separazione impedisce di confondere:

- variabili fisiche del plant;
- reference cinematici/geometrici;
- segnali interni del controllore;
- metriche riassuntive usate dal report.

## 6. Metriche numeriche usate nel pacchetto

### 6.1 RMS

Una metrica standard e'

$$
\mathrm{RMS}(z) = \sqrt{\frac{1}{N}\sum_{k=1}^{N} z_k^2 }.
$$

Viene usata per:

- errori di posa;
- errori di path;
- errori parametrici;
- grandezze aggregate di tracking.

### 6.2 Picco assoluto

Un'altra metrica ricorrente e'

$$
\|z\|_{\infty,\text{sample}} = \max_k |z_k|.
$$

Serve per misurare:

- overshoot;
- massimo slip;
- massima deviazione;
- picco di comando o di errore.

### 6.3 Errori parametrici

Nei report adattativi o di identificazione compaiono errori del tipo

$$
e_\theta(t) = \hat{\theta}(t) - \theta^\star
$$

oppure

$$
e_{\theta,\text{nom}}(t) = \hat{\theta}(t) - \theta_{\text{nom}}.
$$

Il primo misura la distanza dal parametro “vero” del plant perturbato.

Il secondo misura quanto la stima si e' allontanata dalla configurazione nominale del controller/modello.

### 6.4 Rapporti di degradazione

Nei report comparativi si usa spesso il rapporto

$$
\rho = \frac{J_{\text{mismatch}}}{\max(J_{\text{nominal}}, \varepsilon)}
$$

dove:

- $( J_{\text{mismatch}} $) e' la metrica nel caso perturbato;
- $( J_{\text{nominal}} $) e' la metrica nel caso nominale;
- $( \varepsilon $) evita divisioni numericamente instabili.

Questo rapporto rende immediato il confronto robustezza/nominale.

## 7. Ramo Caracciolo: filosofia sperimentale

### 7.1 Idee centrali

Nel ramo Caracciolo il pacchetto sperimentale vuole mostrare quattro cose:

1. che i controller chiudono i task nominali;
2. che i controller reduced-model reagiscono in modo diverso ai mismatch PC1 e PC2;
3. che la feedback linearization va letta insieme a validita', governore e zero dynamics;
4. che l'adattativo puo' essere usato sia per tracking sia per identificazione.

### 7.2 Report controller-specifici

I file:

- `joint_pd_report_caracciolo.py`
- `computed_torque_report_caracciolo.py`
- `backstepping_report_caracciolo.py`
- `adaptive_report_caracciolo.py`
- `feedback_linearization_report_caracciolo.py`

hanno una struttura comune:

- definiscono casi standard;
- eseguono `run_closed_loop(...)`;
- generano figure standard;
- sintetizzano le metriche in un JSON;
- producono un Markdown di lettura.

La scelta progettuale è che ogni controllore deve avere un report “autonomo”, leggibile isolatamente, prima di essere messo dentro confronti piu' integrati.

### 7.3 Report di identificazione

I file:

- `caracciolo_identification_report.py`
- `caracciolo_real_rover_identification_report.py`

studiano l'uso dell'adattativo su scenari derivati da:

- PC1: parametri inerziali ridotti;
- PC2: parametri di terreno ridotti.

Qui l'idea e' collegare:

- eccitazione strutturalmente favorevole;
- errore di tracking;
- qualita' della convergenza parametrica;
- attivazione reale del meccanismo adattativo.

### 7.4 Report real-rover

I file:

- `caracciolo_real_rover_profiles.py`
- `caracciolo_real_rover_bridge.py`
- `caracciolo_real_rover_report.py`

introducono una simulazione di “realtà pratica” senza riscrivere il plant.

Il wrapper inserisce:

- ritardo sensori;
- ritardo comandi;
- lag attuatori;
- saturazioni;
- rumore di misura.

Formalmente, se il controller produce un comando ideale $( u_c(t) $), il bridge costruisce un comando applicato $( u_a(t) $) attraverso tre passaggi:

1. delay:

$$
u_d(t_k) = u_c(t_{k-n_d})
$$

2. primo ordine attuativo:

$$
u_\text{lag}(k+1) = u_\text{lag}(k) + \alpha\big(u_d(k) - u_\text{lag}(k)\big)
$$

3. saturazione:

$$
u_a = \mathrm{clip}(u_\text{lag}, -u_{\max}, u_{\max})
$$

con

$$
\alpha = 1 - e^{-\Delta t/\tau_a}.
$$

Lo stato osservato dal controller non e' lo stato vero \( x \), ma uno stato ritardato e rumoroso:

$$
x_{\text{obs}}(t_k) = x(t_{k-n_s}) + \nu_k
$$

dove $ \nu_k $ e' rumore gaussiano per-canale.

Questa e' una scelta molto importante: il progetto non modifica le equazioni nominali del modello, ma modella gli effetti pratici alla frontiera sensori/attuatori.

### 7.5 Report strutturali specializzati

I file:

- `caracciolo_controllability_report.py`
- `caracciolo_observability_gramian_report.py`
- `caracciolo_zero_dynamics_report.py`

non rifanno la teoria, ma la trasformano in artifact sperimentali leggibili.

Per esempio:

- il Gramiano di osservabilita' lungo traiettoria viene confrontato con i ranghi locali;
- la zero dynamics viene riassunta con figure che mostrano relativo grado, dimensione interna e geometria del manifold;
- la controllabilita' viene letta distinguendo accessibilita' nonlineare e reachability linearizzata.

### 7.6 Structural-control bridge

`caracciolo_structural_control_report.py` e' uno dei file piu' importanti del pacchetto.

Il suo scopo e' collegare:

- mismatch di parametri;
- ricchezza/povertà di eccitazione;
- comportamento dei controller;
- risultati strutturali PC1/PC2 e FL.

Qui la scelta sperimentale non e' “testare tutto contro tutto”, ma costruire casi significativi:

- PC1 poor vs PC1 rich;
- PC2 poor vs PC2 rich;
- casi FL nominali e casi FL strutturalmente delicati.

### 7.7 Final integrated report

`caracciolo_final_integrated_report.py` e' il livello di sintesi massimo del ramo Caracciolo.

Costruisce una matrice:

$$
(\text{profilo fisico}) \times (\text{task}) \times (\text{controller})
$$

e la usa per:

- heatmap di performance;
- degradazione rispetto al nominale;
- lettura dei casi-ponte strutturali;
- interpretazione finale controller-per-controller.

## 8. Ramo Trojnacki: filosofia sperimentale

### 8.1 Idee centrali

Nel ramo Trojnacki il pacchetto sperimentale vuole mostrare:

1. il comportamento closed-loop sul rover full-order;
2. la differenza tra task di tracking/path-following e task di wheel-bench identification;
3. il collegamento fra adattamento elettrico e sottosistema ridotto strutturale;
4. la robustezza dei controller a mismatch fisici.

### 8.2 Closed-loop report principale

`closed_loop_report_trojnacki.py` definisce due famiglie di casi:

- casi rover-level:
  `posture`, `straight`, `circle`, `figure8`, `track_circle`, `track_figure8`
- casi wheel-bench di identificazione:
  `PC1 common reversal`, `PC1 differential reversal`, `PC2 highspeed multisine`, `PC2 highspeed broadband`

La logica piu' interessante e' l'identificazione adattativa:

- prima si usano i casi PC1 per ottenere un buon seed del termine resistivo;
- poi si passano i casi PC2 con questo seed gia' disponibile.

Questa scelta e' coerente con la struttura del problema: il parametro resistivo e il parametro back-EMF non sono eccitati allo stesso modo.

### 8.3 Metriche di identificabilita' elettrica

`wheel_drive_identifiability_trojnacki.py` costruisce metriche dal regressore elettrico.

Se si interpreta il regressore locale come

$$
\phi(t) = \begin{bmatrix} i(t) & \omega(t) \end{bmatrix},
$$

allora il pacchetto costruisce un Gramiano campionato del tipo

$$
G = \int \phi(t)^T \phi(t)\, dt
\approx
\Delta t
\sum_k
\begin{bmatrix}
i_k^2 & i_k \omega_k \\
i_k \omega_k & \omega_k^2
\end{bmatrix}.
$$

Da qui estrae:

- norma della colonna corrente;
- norma della colonna velocita';
- rapporto tra le due norme;
- correlazione;
- condizionamento del Gramiano;
- determinante del Gramiano.

Queste grandezze servono a capire se il dataset e' buono per separare:

- effetto resistivo;
- effetto back-EMF.

### 8.4 Sweep PC1

`pc1_identifiability_sweep_trojnacki.py` costruisce una famiglia di candidati di eccitazione.

Ogni candidato e' un set di parametri di scenario:

- frequenza di profilo;
- ampiezza ruota;
- armoniche;
- sharpness delle inversioni;
- bias;
- durata.

La scelta progettuale qui e':

- non si assume a priori che un solo scenario sia il migliore;
- si genera una famiglia di candidati;
- si valuta ognuno con metriche di identificabilita' e tracking;
- si selezionano i migliori compromessi.

### 8.5 Sweep PC2

`pc2_tracking_gain_sweep_trojnacki.py` non cambia lo scenario, ma i gain del ramo adattativo PC2.

Quindi qui l'oggetto dell'esperimento non e' l'eccitazione, ma il compromesso:

- tracking quality;
- corrente/comando;
- qualita' dell'identificazione.

### 8.6 Structural-control bridge

`trojnacki_structural_control_report.py` collega:

- report nominali rover-level;
- casi wheel-bench adattativi;
- finestre strutturali `rest`, `current_rich`, `speed_rich`, `mixed_excitation`;
- osservabilita' per output `I`, `W`, `Z`.

La tesi centrale del file e' questa:

- il controllo del rover avviene sul plant full-order;
- l'adattamento elettrico vive invece nel sottosistema ridotto ruota-drive;
- serve quindi un report-ponte che spieghi perche' i risultati closed-loop e quelli strutturali non vanno letti sullo stesso oggetto dinamico, ma si riferiscono a due livelli diversi dello stesso sistema fisico.

### 8.7 Robustness report

`trojnacki_robustness_report.py` costruisce matrici di mismatch su parametri fisici selezionati.

L'idea e' confrontare:

- caso nominale;
- casi perturbati;
- eventuale tenuta dell'identificazione adattativa.

La logica di interpretazione usa spesso il rapporto di degradazione

$$
\rho = \frac{J_{\text{perturbato}}}{\max(J_{\text{nominale}}, \varepsilon)},
$$

gia' visto sopra.

## 9. Scelte implementative importanti del pacchetto

### 9.1 Riuso degli artifact

Molti report cercano prima artifact gia' presenti e solo dopo rilanciano la simulazione.

Questo evita:

- ricalcoli inutili;
- incoerenza fra report diversi;
- differenze accidentali dovute a rigenerazioni separate.

### 9.2 Distinzione tra report specifici e report integrati

Il pacchetto separa:

- report controller-specifici;
- report metodologici/strutturali;
- report finali integrati.

Questa scelta e' didatticamente ottima:

- prima si capisce il singolo controllore;
- poi si capisce il confronto tra controllori;
- infine si collega il tutto alla teoria strutturale.

### 9.3 Wrapper real-rover invece di nuovo plant

Nel ramo Caracciolo si poteva costruire un nuovo plant “sporco”.

Nel progetto si sceglie invece di:

- tenere il plant nominale invariato;
- aggiungere nonidealita' solo alla frontiera di misura e attuazione.

Questo e' molto sensato perche' separa:

- teoria di controllo/modello;
- realta' pratica di sensori e attuatori.

### 9.4 Metriche salvate come summary

Ogni esperimento salva un `summary` scalare.

Questo permette ai report di livello piu' alto di lavorare su dati gia' ridotti, senza dover reinterpretare ogni volta tutta la storia temporale.

### 9.5 Figure standardizzate

I launcher di simulazione generano figure standard, che poi i report riusano o citano.

Questa standardizzazione rende le simulazioni facilmente confrontabili.

## 10. Significato dei simboli piu' usati nei report

- \( t \): tempo
- \( \Delta t \): passo di integrazione/campionamento
- \( x \): stato del plant
- \( u \): comando applicato al plant
- \( u_c \): comando ideale del controller
- \( u_a \): comando effettivamente applicato dopo realism wrapper
- \( y \): output misurato o osservato
- \( \hat{\theta} \): parametro stimato
- \( \theta^\star \): parametro vero del plant perturbato
- \( \theta_{\text{nom}} \): parametro nominale del modello/controller
- \( G \): Gramiano o matrice informativa del regressore
- `PC1`: gruppo parametrico inerziale del ramo Caracciolo o gruppo “current-rich / low-speed reversal” nel ramo Trojnacki, a seconda del contesto
- `PC2`: gruppo parametrico di terreno nel ramo Caracciolo o gruppo “speed-rich / back-EMF” nel ramo Trojnacki, a seconda del contesto

## 11. Come questo pacchetto si collega agli altri

### 11.1 Collegamento con `scout_scenarios`

`scout_experiments` non inventa i riferimenti: li riceve dai generatori scenario.

### 11.2 Collegamento con `scout_controllers`

`scout_experiments` non cambia le leggi di controllo: le istanzia e ne osserva il comportamento.

### 11.3 Collegamento con `scout_model_*`

`scout_experiments` non ridefinisce il modello: usa i bridge e le API del model package.

### 11.4 Collegamento con `scout_structural_analysis`

Questo e' il collegamento piu' importante:

- i report integrati rileggono l'esperienza numerica alla luce di accessibilita', osservabilita', identificabilita' e zero dynamics;
- quindi il pacchetto e' il punto in cui la teoria strutturale diventa evidenza sperimentale.

## 12. File principali e loro ruolo sintetico

### 12.1 Core

- `simulation_engine_caracciolo.py`: motore base Caracciolo
- `simulation_engine_trojnacki.py`: motore base Trojnacki
- `closed_loop_simulation_caracciolo.py`: simulazione singola + plotting Caracciolo
- `closed_loop_simulation_trojnacki.py`: simulazione singola + plotting Trojnacki

### 12.2 Helper

- `caracciolo_report_common.py`: helper condivisi Caracciolo
- `report_common_trojnacki.py`: helper condivisi Trojnacki
- `caracciolo_real_rover_profiles.py`: catalogo profili realism wrapper
- `caracciolo_real_rover_bridge.py`: wrapper delay/lag/noise/saturation

### 12.3 Report Caracciolo

- `joint_pd_report_caracciolo.py`
- `computed_torque_report_caracciolo.py`
- `backstepping_report_caracciolo.py`
- `adaptive_report_caracciolo.py`
- `feedback_linearization_report_caracciolo.py`
- `caracciolo_identification_report.py`
- `caracciolo_real_rover_identification_report.py`
- `caracciolo_real_rover_report.py`
- `caracciolo_controllability_report.py`
- `caracciolo_observability_gramian_report.py`
- `caracciolo_zero_dynamics_report.py`
- `caracciolo_structural_control_report.py`
- `caracciolo_final_integrated_report.py`

### 12.4 Report Trojnacki

- `closed_loop_report_trojnacki.py`
- `trojnacki_structural_control_report.py`
- `trojnacki_robustness_report.py`
- `pc1_identifiability_sweep_trojnacki.py`
- `pc2_tracking_gain_sweep_trojnacki.py`
- `wheel_drive_identifiability_trojnacki.py`

## 13. Lettura concettuale finale del pacchetto

`scout_experiments` ha come funzioni fondamentali:

- orchestrare esperimenti;
- raccogliere dati in forma coerente;
- riusare artifact e metriche;
- costruire confronti controller-per-controller;
- collegare risultati numerici e teoria strutturale.

Se i pacchetti di modello e controllo rispondono alla domanda:

> quale sistema sto controllando e con quale legge?

allora `scout_experiments` risponde alla domanda:

> come dimostro in modo sistematico, ripetibile e convincente che il controllore funziona, dove funziona, dove e' fragile e come questo si collega alla teoria?

