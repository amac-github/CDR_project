<!--
Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
No license is granted for use, copying, modification, or distribution without prior written permission.
-->

# REPORT scout_structural_analysis

## 1. Obiettivo del pacchetto

Il pacchetto `scout_structural_analysis` ha il compito di studiare, con strumenti di teoria dei sistemi nonlineari e di identificazione parametrica, le proprieta' strutturali dei due modelli del rover presenti nel workspace:

- il ramo **Trojnacki**, studiato qui in una forma ridotta wheel-drive elettrica;
- il ramo **Caracciolo**, studiato sia come plant dinamico esteso a 6 stati sia come modello ridotto torque-level utile per l'identificazione.

Le domande principali a cui il pacchetto risponde sono:

1. **Accessibilita'/reachability**: da un certo punto operativo, il sistema riesce localmente a muoversi in tutte le direzioni dello spazio di stato?
2. **Osservabilita'**: dato un certo insieme di misure, lo stato e' ricostruibile localmente?
3. **Identificabilita' parametrica**: i parametri ignoti entrano nel modello in modo tale da poter essere stimati, almeno localmente o su finestre temporali finite?
4. **Qualita' numerica**: anche quando una proprieta' strutturale vale in teoria, quanto e' ben condizionata numericamente?

Il pacchetto prende modelli gia' presenti nel progetto e li traduce in:

- distribuzioni di Lie;
- codistribuzioni di osservabilita';
- regressori di identificazione;
- metriche di rango e di condizionamento;
- report JSON;
- figure riassuntive.

---

## 2. Posizione del pacchetto nel progetto

Il pacchetto si appoggia soprattutto a:

- `scout_model_trojnacki`, da cui eredita i parametri del drive unit Trojnacki;
- `scout_model_caracciolo`, da cui eredita configurazione, modello ridotto, output di look-ahead, plant esteso e disturbi di terreno.

Il flusso logico e':

1. il modello fisico fornisce equazioni del moto;
2. `scout_structural_analysis` costruisce da quelle equazioni oggetti geometrici e algebrici;
3. i risultati vengono serializzati in JSON;
4. script di plot trasformano i JSON in figure;
5. `structural_node.py` espone tutto questo come nodo ROS2.

### 2.1 Criterio generale con cui sono state scelte le analisi

Il pacchetto non studia "tutto il modello" sempre allo stesso livello, ma
adotta un criterio molto preciso:

1. si sceglie il **modello minimo** che conserva il fenomeno strutturale da
   analizzare;
2. si riscrivono le equazioni in coordinate in cui stato, uscita o parametri di
   interesse compaiono nel modo piu' leggibile possibile;
3. si costruisce l'oggetto matematico corretto per la domanda posta:
   distribuzione di Lie per l'accessibilita', codistribuzione per
   l'osservabilita', regressore o stato aumentato per l'identificabilita';
4. si accompagna sempre la teoria con una lettura **numerica** basata su rango,
   valori singolari, condition number, Gramiani e metriche di eccitazione.

Questo spiega molte scelte del pacchetto:

- nel ramo **Trojnacki** non si analizza il rover completo, ma il sottosistema
  wheel-drive elettrico, perche' la domanda strutturale del milestone riguarda
  la separabilita' dei parametri elettrici;
- nel ramo **Caracciolo** si usano due livelli diversi:
  - il **plant esteso a 6 stati** per accessibilita', osservabilita' e
    proprieta' strutturali dell'output di look-ahead;
  - il **modello ridotto torque-level** per PC1 e PC2, perche' e' li' che le
    coppie ruota e i parametri ignoti entrano in una forma adatta alla
    regressione.

In altre parole, il modello viene ridotto quando la riduzione rende esplicita
la struttura matematica che si vuole testare.
---

## 3. Struttura interna del pacchetto

Il pacchetto puo' essere letto in 5 blocchi.

### 3.1 Strumenti matematici generali

- `lie_tools.py`
- `numerical_tools.py`
- `anisotropy_metrics.py`
- `identification_window_metrics.py`
- `accessibility_lie_words.py`

Qui vivono:

- bracket di Lie;
- derivate di Lie;
- Jacobiane a differenze finite;
- selezione di basi ortonormali indipendenti;
- rango numerico via SVD;
- metriche di anisotropia e condizionamento;
- generazione combinatoria delle parole di Lie.

### 3.2 Ramo Trojnacki

- `trojnacki_wheel_drive_model.py`
- `trojnacki_operating_points.py`
- `trojnacki_outputs.py`
- `accessibility_trojnacki.py`
- `observability_trojnacki.py`
- `trojnacki_wheel_drive_identifiability.py`
- `augmented_identifiability_trojnacki.py`

### 3.3 Ramo Caracciolo

- `caracciolo_outputs.py`
- `caracciolo_operating_points.py`
- `accessibility_caracciolo.py`
- `observability_caracciolo.py`
- `observability_gramian_caracciolo.py`
- `controllability_caracciolo.py`
- `caracciolo_identifiability.py`
- `caracciolo_pc2_identifiability.py`
- `caracciolo_pc1_regression.py`
- `caracciolo_pc2_regression.py`
- `caracciolo_pc2_mode_filters.py`
- `caracciolo_identification_rollout.py`
- `caracciolo_identification_scenarios.py`
- `caracciolo_pc2_scenarios.py`
- `caracciolo_measurement_models.py`

### 3.4 API pubbliche

- `api_trojnacki.py`
- `api_caracciolo.py`
- `__init__.py`
- `observability.py`
- `reachability.py`

### 3.5 Nodo ROS2 e layer report/figure

- `structural_node.py`
- `caracciolo_structural_plot_report.py`
- `caracciolo_identifiability_plot_report.py`
- `caracciolo_pc2_plot_report.py`
- `trojnacki_structural_plot_report.py`

---

## 4. Fondamenti teorici usati nel pacchetto

## 4.1 Sistema nonlineare affine in controllo

Molti moduli ragionano su sistemi scritti come

$$
\dot{x} = f(x) + \sum_{i=1}^m g_i(x) u_i
$$

dove:

- $x \in \mathbb{R}^n$ e' il vettore di stato;
- $u \in \mathbb{R}^m$ e' il vettore di ingresso;
- $f(x)$ e' il **drift**, cioe' la dinamica a ingresso nullo;
- $g_i(x)$ sono i **campi vettoriali di ingresso**.


## 4.2 Bracket di Lie

Per due campi vettoriali $a(x)$ e $b(x)$, il bracket di Lie e'

$$
[a,b](x) = D b(x)\,a(x) - D a(x)\,b(x)
$$

dove:

- $D a(x)$ e' la Jacobiana del campo $a$;
- $D b(x)$ e' la Jacobiana del campo $b$.

Interpretazione:

- se $a$ e $b$ sono due "direzioni di moto infinitesime", allora $[a,b]$ misura una nuova direzione che compare combinando in modo non commutativo i due movimenti;
- e' il cuore della teoria di accessibilita' nonlineare.

Nel codice:

- `lie_tools.py` definisce il bracket simbolico;
- `accessibility_*` lo valuta numericamente su parole di Lie.

## 4.3 Derivata di Lie di un'uscita

Se $h(x)$ e' una funzione scalare di uscita, la derivata di Lie lungo un campo $f$ e'

$$
L_f h(x) = \nabla h(x)^T f(x) = \frac{\partial h}{\partial x}(x)\,f(x)
$$

Interpretazione:

- dice come cambia l'uscita $h$ quando il sistema evolve secondo il campo $f$.

Le derivate iterate

$$
h,\quad L_f h,\quad L_f^2 h,\quad L_f^3 h,\dots
$$

sono il cuore della costruzione della codistribuzione di osservabilita'.

## 4.4 Accessibilita' locale

La distribuzione di accessibilita' locale e' generata dai campi:

$$
g_i,\quad [f,g_i],\quad [g_i,g_j],\quad [f,[f,g_i]],\dots
$$

Il rango della matrice costruita impilando queste direzioni dice quante direzioni indipendenti dello spazio di stato sono localmente raggiungibili.

Nel pacchetto compaiono due nozioni:

- **strong rank**: distribuzione costruita senza usare il drift come direzione indipendente finale. Si ha cioè la **Strong Accessibility Rank Condition (SARC)**. 
Questa distribuzione è generata prendendo i campi di ingresso $g_i$ e tutte le parentesi di Lie che contengono **almeno un campo di ingresso** $g_i$.
In questa costruzione:

    * si può calcolare $[f, g_i]$
    * si può calcolare $[f, [f, g_i]]$
    * **NON** si può usare $f(x)$ da solo come vettore base della distribuzione.

    Il drift viene usato *solo come operatore* per ruotare e piegare i campi di ingresso tramite le parentesi di Lie, ma non gli è permesso di essere una direzione di moto indipendente nel calcolo finale del rango.

    Se il rango di questa distribuzione $\mathcal{C}_0$ è pari a $n$ senza l'aiuto del drift "puro", significa che possiediamo un controllo totale sulle direzioni dello spazio indipendentemente dall'evoluzione naturale del sistema. Di conseguenza, il sistema può raggiungere un insieme di dimensione $n$ in un tempo **esatto** $T > 0$, per quanto piccolo esso sia. Non è necessario aspettare che il drift faccia il suo corso.

- **accessibility rank**: distribuzione completa che include il ruolo del drift. Si ha cioè la **Lie Algebra Rank Condition (LARC)**. Si costruisce l'algebra di Lie generata da **tutti** i campi vettoriali del sistema: $\{f, g_1, \dots, g_m\}$.
In questo caso, il drift $f(x)$ viene contato come una direzione a sé stante per raggiungere la dimensione dello spazio di stato $n$.
Poiché il drift agisce da solo quando gli ingressi sono nulli, potremmo dover aspettare che il drift ci porti in una determinata regione. 

- **linearized rank**: rango della reachability matrix del sistema linearizzato.

## 4.5 Osservabilita' locale nonlineare

La codistribuzione locale di osservabilita' e' generata da:

$$
d h,\quad d L_f h,\quad d L_{g_i} h,\quad d L_f^2 h,\dots
$$

dove:

- $d h$ e' il gradiente dell'uscita;
- $d L_f h$ e' il gradiente della sua derivata di Lie;
- e cosi' via.

Se il rango di questa codistribuzione e' $n$, localmente lo stato e' osservabile.

## 4.6 Versione linearizzata

Linearizzando il sistema in un punto operativo $(x^\star,u^\star)$ si ottiene

$$
\delta \dot{x} = A \delta x + B \delta u,\qquad \delta y = C \delta x
$$

con

$$
A = \left.\frac{\partial f}{\partial x}\right|_{x^\star,u^\star},\qquad
B = \left.\frac{\partial f}{\partial u}\right|_{x^\star,u^\star},\qquad
C = \left.\frac{\partial h}{\partial x}\right|_{x^\star}
$$

e quindi:

- matrice di reachability/controllability:
$$
\mathcal{R} = [B\;\;AB\;\;A^2B\;\;\dots]
$$
- matrice di osservabilita':
$$
\mathcal{O} =
\begin{bmatrix}
C \\
CA \\
CA^2 \\
\vdots
\end{bmatrix}
$$

## 4.7 Gramiano di osservabilita'

Per il sistema linearizzato tempo-variante, il pacchetto usa la forma

$$
W_o(T) = \int_0^T \Phi(t)^T C(t)^T C(t)\,\Phi(t)\,dt
$$

dove $\Phi(t)$ e' la matrice di transizione dello stato.

Nel caso discretizzato del file `observability_gramian_caracciolo.py`, la formula viene approssimata come

$$
W_o \approx \sum_k \Phi_k^T C_k^T C_k \Phi_k \,\Delta t
$$

e poi si studiano:

- rango;
- autovalore minimo;
- numero di condizionamento;
- anisotropia.

## 4.8 Identificabilita' parametrica

Nel pacchetto compaiono due approcci.

### 4.8.1 Identificabilita' via regressore

Si porta il modello nella forma

$$
\Phi \theta = y
$$

dove:

- $\theta$ e' il vettore dei parametri ignoti;
- $\Phi$ e' il regressore;
- $y$ e' il termine noto.

Se $\Phi$ ha rango pieno rispetto al numero di parametri, la stima LS e' localmente unica.

### 4.8.2 Identificabilita' strutturale via stato aumentato

Si costruisce

$$
x_{aug} = \begin{bmatrix} x \\ \theta \end{bmatrix},\qquad \dot{\theta}=0
$$

e si studia l'osservabilita' locale del sistema aumentato. Se le colonne aggiuntive dovute ai parametri aumentano il rango della codistribuzione, i parametri sono strutturalmente osservabili/identificabili.

---

## 5. Infrastruttura numerica comune

## 5.1 Jacobiane a differenze finite

`numerical_tools.py` costruisce Jacobiane numeriche con differenze centrate. Il passo e' scalato in funzione della magnitudine della variabile:

$$
\Delta x_i = \max(\varepsilon_{abs}, \varepsilon_{rel} |x_i|)
$$

Questo evita:

- passi troppo piccoli su variabili grandi;
- passi troppo grandi vicino allo zero.

## 5.2 Rango numerico via SVD

Per una matrice $M$, il pacchetto calcola i valori singolari

$$
\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0
$$

e decide il rango numerico come numero di valori singolari maggiori di una soglia:

$$
\sigma_i > \tau
$$

dove $\tau$ dipende da:

- `abs_tol`;
- `rel_tol`;
- scala della matrice.

## 5.3 Metriche di anisotropia

`anisotropy_metrics.py` riassume una matrice con:

- $\sigma_{min}$;
- $\sigma_{max}$;
- numero di condizionamento
$$
\kappa = \frac{\sigma_{max}}{\sigma_{min}}
$$
- indice di isotropia
$$
\iota = \frac{\sigma_{min}}{\sigma_{max}}
$$

Queste metriche non dicono solo se una proprieta' strutturale vale, ma **quanto e' robusta numericamente**.

## 5.4 Metriche di eccitazione dei regressori

`identification_window_metrics.py` calcola su un regressore $\Phi$:

- rango;
- $\sigma_{min}(\Phi)$;
- Gramiano
$$
G = \Phi^T \Phi
$$
- autovalore minimo
$$
\lambda_{min}(G)
$$
- determinante di $G$;
- trace di $G$.

Interpretazione:

- rango pieno: informazione teoricamente sufficiente;
- $\sigma_{min}$ piccolo: stima possibile ma fragile;
- $\lambda_{min}$ piccolo: eccitazione debole lungo almeno una direzione parametrica.

---

## 6. Ramo Trojnacki: modello strutturale ridotto

## 6.1 Stato, ingressi e parametri

Nel pacchetto, Trojnacki non viene analizzato come rover completo a 14 stati, ma come sottosistema ridotto wheel-drive:

$$
x = \begin{bmatrix} i \\ \omega \end{bmatrix}
$$

dove:

- $i$ = corrente di armatura;
- $\omega$ = velocita' angolare della ruota.

Gli ingressi sono:

$$
u = \begin{bmatrix} V \\ \dot{\omega}_{cmd} \end{bmatrix}
$$

dove:

- $V$ = tensione applicata;
- $\dot{\omega}_{cmd}$ = eccitazione esogena sulla dinamica di velocita' ruota.

I parametri strutturalmente studiati sono:

$$
\theta_T = \begin{bmatrix} R_d \\ \kappa \end{bmatrix},
\qquad \kappa = k_e n_d
$$

con:

- $R_d$ = resistenza di armatura;
- $L_d$ = induttanza di armatura;
- $k_e$ = costante di back-EMF;
- $n_d$ = rapporto del drive;
- $\kappa$ = coefficiente aggregato back-EMF.

La scelta di identificare proprio

$$
\theta_T = [R_d,\ \kappa]^T
$$

non e' arbitraria. Deriva dal fatto che, nel modello ridotto usato qui, i due
parametri compaiono come coefficienti lineari distinti dei due segnali
misurabili $i$ e $\omega$, mentre:

- $L_d$ viene assunto noto e fissato dal modello nominale del drive;
- $k_e$ e $n_d$ non compaiono separatamente nella dinamica ridotta, ma solo nel
  prodotto $\kappa = k_e n_d$.

Quindi, dal punto di vista strutturale di questo sottomodello:

- ha senso chiedersi se siano identificabili $R_d$ e $\kappa$;
- non ha senso chiedersi se siano separabili $k_e$ e $n_d$ senza introdurre un
  modello piu' ricco o misure addizionali;
- non e' prioritario stimare $L_d$ nel milestone corrente, perche'
  congeliamo esplicitamente l'assunzione "induttanza nota" nelle analisi di
  identificabilita'.

## 6.2 Equazioni del modello

Il file `trojnacki_wheel_drive_model.py` parte dalla classica equazione
elettrica del motore DC ridotto all'albero ruota:

$$
V = R_d i + L_d \dot{i} + k_e n_d\,\omega
$$

dove:

- $V$ e' la tensione di armatura;
- $R_d i$ e' la caduta ohmica;
- $L_d \dot{i}$ e' il contributo induttivo;
- $k_e n_d\,\omega$ e' la back-EMF riportata alla ruota.

Portando a sinistra il termine induttivo si ottiene

$$
L_d \dot{i} = V - R_d i - k_e n_d\,\omega
$$

e dividendo per $L_d$:

$$
\dot{i} = \frac{V - R_d i - \kappa \omega}{L_d}
$$

$$
\dot{\omega} = \dot{\omega}_{cmd}
$$

La seconda equazione non nasce da una fisica completa ruota-suolo, ma da una
scelta metodologica: nel milestone strutturale Trojnacki si vuole studiare il
sottosistema elettrico senza mescolarlo alla complessita' del contatto
ruota-suolo. Per questo:

- la velocita' ruota $\omega$ viene trattata come coordinata dinamica;
- la sua derivata viene pilotata da un ingresso esogeno $\dot{\omega}_{cmd}$;
- il problema di identificazione elettrica viene separato dal problema di
  dinamica meccanica/contact.

Questa scelta ha un significato preciso:

- la prima equazione isola la fisica elettrica;
- la seconda non tenta di modellare il contatto ruota-suolo del rover completo;
- al suo posto introduce un canale esogeno di eccitazione, cosi' l'analisi strutturale si concentra sui parametri elettrici.

La linearizzazione e' esatta, perche' il modello e' gia' lineare in stato:

$$
A =
\begin{bmatrix}
-R_d/L_d & -\kappa/L_d \\
0 & 0
\end{bmatrix},
\qquad
B =
\begin{bmatrix}
1/L_d & 0 \\
0 & 1
\end{bmatrix}
$$

## 6.3 Punti operativi Trojnacki

`trojnacki_operating_points.py` definisce 4 regimi:

- `rest`: $i=0,\ \omega=0$
- `current_rich`: $i$ grande, $\omega \approx 0$
- `speed_rich`: $\omega$ grande, $i \approx 0$
- `mixed_excitation`: entrambi attivi

Questi punti servono per capire:

- se una colonna del regressore dipende soprattutto da $i$;
- se una colonna dipende soprattutto da $\omega$;
- se servono entrambi per stimare il vettore completo $\theta_T$.

Il ragionamento e' il seguente. Nel regressore Trojnacki compare la riga

$$
\Phi = \begin{bmatrix} i & \omega \end{bmatrix}
$$

quindi:

- a **riposo** entrambe le colonne collassano, e non c'e' informazione;
- in regime **current-rich** domina la colonna associata a $R_d$;
- in regime **speed-rich** domina la colonna associata a $\kappa$;
- in regime **mixed** le due colonne possono diventare indipendenti.

Questi quattro punti non sono quindi esempi generici, ma i quattro casi minimi
utili per capire se il regressore e':

- cieco;
- monodirezionale su $R_d$;
- monodirezionale su $\kappa$;
- oppure pienamente eccitante.

## 6.4 Set di uscita Trojnacki

`trojnacki_outputs.py` definisce:

- `I = [i]`
- `W = [\omega]`
- `Z = [i,\omega]`

Interpretazione:

- `I`: sensore di corrente soltanto;
- `W`: encoder di velocita' soltanto;
- `Z`: stato ridotto completo misurato.

## 6.5 Accessibilita' Trojnacki

Il sistema affine e':

$$
\dot{x} = f(x) + g_1 u_1 + g_2 u_2
$$

con

$$
f(x) =
\begin{bmatrix}
(-R_d i - \kappa \omega)/L_d \\
0
\end{bmatrix},
\qquad
g_1(x) =
\begin{bmatrix}
1/L_d \\
0
\end{bmatrix},
\qquad
g_2(x) =
\begin{bmatrix}
0 \\
1
\end{bmatrix}
$$

Siccome $g_1$ e $g_2$ sono gia' linearmente indipendenti, il rango accessibile puo' saturare rapidamente a 2. Il pacchetto comunque costruisce parole di Lie fino a una profondita' finita, per:

- confermare la chiusura del rango;
- confrontare il risultato con la reachability linearizzata;
- misurare il condizionamento della base ottenuta.

## 6.6 Osservabilita' Trojnacki

### Output `I`

Con

$$
h_I(x)=i
$$

la matrice di osservabilita' linearizzata e'

$$
\mathcal{O}_I=
\begin{bmatrix}
1 & 0 \\
-R_d/L_d & -\kappa/L_d
\end{bmatrix}
$$

Quindi:

- se $\kappa \neq 0$, la velocita' ruota entra nella derivata della corrente via back-EMF, e il rango puo' diventare 2;
- se il coupling back-EMF fosse nullo, l'uscita corrente non vedrebbe $\omega$.

### Output `W`

Con

$$
h_W(x)=\omega
$$

la linearizzazione da sola tende a produrre una matrice osservabile debole rispetto alla corrente, perche' $\omega$ non dipende dallo stato nella seconda riga di $A$. Questo e' uno dei motivi per cui il pacchetto confronta sistematicamente:

- osservabilita' nonlineare numerica;
- osservabilita' linearizzata;
- output completi `Z`.

### Output `Z`

Con

$$
h_Z(x)=\begin{bmatrix} i \\ \omega \end{bmatrix}
$$

lo stato e' direttamente misurato, quindi l'osservabilita' e' la baseline migliore.

## 6.7 Identificabilita' locale via regressore Trojnacki

Dalla dinamica elettrica:

$$
L_d \dot{i} = V - R_d i - \kappa \omega
$$

si ricava

$$
V - L_d \dot{i} = R_d i + \kappa \omega
$$

cioe'

$$
y = \Phi \theta_T
$$

con

$$
y = V - L_d \dot{i},
\qquad
\Phi = \begin{bmatrix} i & \omega \end{bmatrix},
\qquad
\theta_T = \begin{bmatrix} R_d \\ \kappa \end{bmatrix}
$$

Questo passaggio va letto come una vera operazione di
**linearizzazione nei parametri**. Il punto di vista dell'identificazione non
e' "lineare nello stato", ma "lineare nei parametri ignoti". Per questo si
separano:

- lato sinistro: termini noti o misurati;
- lato destro: coefficienti ignoti moltiplicati da funzioni note.

Nel dettaglio:

1. si assume noto $L_d$;
2. si misura o si ricostruisce $\dot{i}$;
3. si definisce
   $$
   y := V - L_d \dot{i};
   $$
4. si raccolgono i parametri ignoti nei coefficienti di $i$ e $\omega$.

Si ottiene cosi' un campione algebrico del tipo

$$
y_k = \begin{bmatrix} i_k & \omega_k \end{bmatrix}
\begin{bmatrix} R_d \\ \kappa \end{bmatrix}.
$$

Accumulando molti campioni nel tempo si costruisce la matrice stacked

$$
\underbrace{\begin{bmatrix}
i_1 & \omega_1 \\
i_2 & \omega_2 \\
\vdots & \vdots \\
i_N & \omega_N
\end{bmatrix}}_{\Phi_N}
\underbrace{\begin{bmatrix} R_d \\ \kappa \end{bmatrix}}_{\theta_T}
=
\underbrace{\begin{bmatrix}
y_1 \\ y_2 \\ \vdots \\ y_N
\end{bmatrix}}_{Y_N}
$$

e la domanda strutturale diventa:

- le due colonne di $\Phi_N$ sono linearmente indipendenti?
- oppure una colonna e' quasi combinazione dell'altra?

Questa e' la ragione profonda per cui il pacchetto insiste tanto sulle finestre
`current_rich`, `speed_rich`, `mixed_excitation`: servono a controllare se la
geometria del regressore separa davvero le due direzioni parametriche.

Questa e' la formula centrale dei file:

- `trojnacki_wheel_drive_identifiability.py`
- `trojnacki_operating_points.py`

Interpretazione:

- finestra `current_rich`: eccita soprattutto la colonna di $R_d$;
- finestra `speed_rich`: eccita soprattutto la colonna di $\kappa$;
- finestra `mixed_excitation`: eccita entrambe.

## 6.8 Identificabilita' strutturale aumentata Trojnacki

Il file `augmented_identifiability_trojnacki.py` costruisce

$$
x_{aug} = \begin{bmatrix} i \\ \omega \\ R_d \\ \kappa \end{bmatrix},
\qquad
\dot{R}_d = 0,\qquad
\dot{\kappa}=0
$$

e poi studia l'osservabilita' locale di questo sistema aumentato sotto gli output `I`, `W`, `Z`.

L'idea e':

- se l'osservabilita' delle sole due variabili di stato vale ma quella del sistema aumentato no, allora i parametri non sono separabili;
- se il rango cresce anche nelle colonne parametrice, l'identificabilita' strutturale e' favorevole.

La ragione per cui si usa questa seconda analisi, oltre al regressore, e' che i
due test rispondono a domande diverse:

- il **regressore** dice se, localmente o su una finestra, i parametri entrano
  in forma algebricamente separabile;
- lo **stato aumentato** dice se quei parametri, trattati come stati costanti
  con dinamica nulla, lasciano tracce osservabili nell'evoluzione del sistema.

Per questo i due strumenti sono complementari e non ridondanti.

---

## 7. Ramo Caracciolo: plant completo e modello ridotto

## 7.1 Stato esteso del plant Caracciolo

Il plant strutturale principale del ramo Caracciolo e' il 6-stati:

$$
x =
\begin{bmatrix}
X \\ Y \\ \theta \\ \eta_1 \\ \eta_2 \\ \xi
\end{bmatrix}
$$

dove:

- $X, Y$ = coordinate del telaio nel piano;
- $\theta$ = yaw;
- $\eta_1$ = pseudovelocita' longitudinale ridotta;
- $\eta_2$ = pseudovelocita' trasversale/yaw ridotta;
- $\xi$ = stato di dynamic extension.

L'ingresso del plant esteso e'

$$
v =
\begin{bmatrix}
v_1 \\ v_2
\end{bmatrix}
$$

con:

- $v_1 = \dot{\xi}$;
- $v_2$ = ingresso della seconda catena ridotta.

## 7.2 Kinematica e vincolo non olonomo

Il modello ridotto usa:

$$
q = \begin{bmatrix} X \\ Y \\ \theta \end{bmatrix},
\qquad
\nu = \begin{bmatrix} \eta_1 \\ \eta_2 \end{bmatrix}
$$

e la mappa di ammissibilita'

$$
\dot{q} = S(q)\nu
$$

con

$$
S(\theta)=
\begin{bmatrix}
\cos\theta & -\sin\theta \\
\sin\theta & \cos\theta \\
0 & -1/d_0
\end{bmatrix}
$$

Il vincolo di Pfaff (per cui $A(q)\dot{q} = 0$) associato e'

$$
A(q)=\begin{bmatrix}
-\sin\theta & \cos\theta & d_0
\end{bmatrix}
$$

e vale

$$
A(q)S(q)=0
$$

quindi le pseudovelocita' generano solo velocita' compatibili col vincolo nonolonomo.

## 7.3 Dinamica ridotta vincolata

Dal file `reduction.py`, la dinamica ridotta e'

$$
M_c(\theta)\dot{\nu} = B_c(\theta)\tau - h_c(x)
$$

dove:

$$
M_c = S^T M S,\qquad
B_c = S^T E,\qquad
h_c = S^T M \dot{S}\nu + S^T c
$$

con:

- $M = \mathrm{diag}(m,m,I_z)$ = matrice di massa planare;
- $E(\theta)$ = matrice di ingresso coppie ruota;
- $c$ = disturbo ridotto proiettato.

Il motivo per cui il ramo Caracciolo usa proprio questa riduzione e' che il
vincolo non olonomo viene incorporato direttamente nella scelta delle
coordinate $\nu = [\eta_1,\eta_2]^T$. Invece di lavorare con coordinate
lagrangiane con moltiplicatori di vincolo, si parametrizzano solo le velocita'
ammissibili:

$$
\dot{q} = S(q)\nu, \qquad A(q)\dot{q}=0.
$$

Sostituendo $\dot{q}=S\nu$ nell'energia cinetica planare

$$
T = \frac{1}{2}m(\dot{X}^2+\dot{Y}^2)+\frac{1}{2}I_z\dot{\theta}^2
$$

si ottiene, usando

$$
\dot{X} = \cos\theta\,\eta_1 - \sin\theta\,\eta_2,\qquad
\dot{Y} = \sin\theta\,\eta_1 + \cos\theta\,\eta_2,\qquad
\dot{\theta} = -\frac{\eta_2}{d_0},
$$

la relazione

$$
\dot{X}^2+\dot{Y}^2 = \eta_1^2+\eta_2^2.
$$

Quindi

$$
T = \frac{1}{2}m\eta_1^2 + \frac{1}{2}\left(m+\frac{I_z}{d_0^2}\right)\eta_2^2.
$$

Qui compare in modo naturale il parametro composto

$$
J_c := m+\frac{I_z}{d_0^2}.
$$

Questa e' la vera ragione teorica per cui il pacchetto non usa direttamente la
coppia parametrica $[m, I_z]$ nelle regressioni ridotte, ma la coppia
$[m, J_c]$:

- $m$ pesa il canale longitudinale $\eta_1$;
- $J_c$ pesa il canale laterale/yaw $\eta_2$ dopo la proiezione sul vincolo.

Il pacchetto usa anche la parametrizzazione inerziale ridotta

$$
\pi_{PC1} =
\begin{bmatrix}
m \\ J_c
\end{bmatrix},
\qquad
J_c = m + \frac{I_z}{d_0^2}
$$

che e' la forma naturale delle equazioni ridotte.

## 7.4 Disturbo di terreno ridotto

Il modello ridotto di terreno usa la terna

$$
d =
\begin{bmatrix}
R_x \\ F_y \\ M_r
\end{bmatrix}
$$

dove:

- $R_x$ = forza resistente longitudinale;
- $F_y$ = forza laterale;
- $M_r$ = momento resistente in yaw.

Questi termini entrano nel vettore di bias tramite la proiezione $S^T c$.

---

## 8. Output Caracciolo e loro significato strutturale

`caracciolo_outputs.py` definisce:

### `Y1`

$$
Y_1 = [X,\ Y,\ \theta,\ \eta_1,\ \eta_2,\ \xi]
$$

Stato completo misurato. E' la baseline strutturalmente piu' ricca.

### `Y2`

$$
Y_2 = [X,\ Y,\ \theta,\ \eta_1,\ \eta_2]
$$

Si perde solo $\xi$.

### `Y3`

$$
Y_3 = [X,\ Y,\ \theta]
$$

Sono disponibili solo le coordinate di posa.

### `Z`

E' il punto di look-ahead usato dalla feedback linearization:

$$
Z =
\begin{bmatrix}
z_1 \\ z_2
\end{bmatrix}
=
\begin{bmatrix}
X + d_0\cos\theta \\
Y + d_0\sin\theta
\end{bmatrix}
$$

Questo e' un output geometrico costruito per esibire la struttura FL del modello Caracciolo.

La scelta di studiare proprio questi quattro set di uscita non e' casuale:

- `Y1` e' la **baseline massima**: tutto lo stato del plant esteso e' misurato;
- `Y2` toglie solo $\xi$, cioe' testa quanto pesa perdere la dynamic extension
  ma mantenere le pseudovelocita';
- `Y3` tiene solo la posa, quindi rappresenta il caso in cui le velocita'
  devono essere ricostruite indirettamente;
- `Z` non e' scelto per sensing realistico, ma perche' e' l'output strutturale
  che genera la feedback linearization del modello Caracciolo.

Questa progressione rende possibile una lettura ordinata:

1. cosa si vede se misuro tutto;
2. cosa si perde se tolgo stati interni;
3. cosa resta dalla sola posa;
4. come cambia tutto se studio l'output speciale costruito per la FL.

---

## 9. Punti operativi Caracciolo

`caracciolo_operating_points.py` usa:

- `rest`
- `straight_cruise`
- `turn_cruise`
- `near_singularity`

Il punto critico e' `near_singularity`, perche' la matrice di decoupling della feedback linearization e' singolare quando

$$
\eta_1 = 0
$$

Nel ramo FL del progetto vale infatti

$$
\det(\alpha(x)) = -\frac{\eta_1}{d_0}
$$

quindi:

- se $|\eta_1|$ e' ben lontano da zero, il punto di look-ahead e' regolare;
- se $\eta_1 \to 0$, il conditioning peggiora;
- per questo accessibilita', osservabilita' e Gramian vengono sempre letti insieme alle metriche di validita' del decoupling.

Anche qui la scelta dei punti ha un perché:

- `rest` testa il comportamento in un equilibrio banale;
- `straight_cruise` isola il regime di marcia in cui domina la catena
  longitudinale;
- `turn_cruise` attiva anche la componente yaw/laterale;
- `near_singularity` spinge il modello vicino alla superficie in cui la FL
  perde regolarita'.

In questo modo il pacchetto non risponde solo alla domanda "il rango e'
pieno?", ma anche alla domanda piu' ingegneristica:

- il rango pieno resta affidabile quando il modello entra in una zona
  strutturalmente delicata?

---

## 10. Accessibilita' Caracciolo

Il file `accessibility_caracciolo.py` studia il plant esteso come sistema affine:

$$
\dot{x}=f(x)+g_1(x)v_1+g_2(x)v_2
$$

e costruisce:

- la reachability linearizzata;
- la distribuzione locale di accessibilita' via parole di Lie.

### 10.1 Strong rank e accessibility rank

Il report distingue:

- **strong rank**: rango della parte controllabile "pura";
- **accessibility rank**: rango che include pienamente il drift;
- **linearized rank**: rango della costruzione lineare con Krylov columns.

### 10.2 Profondita' delle parole di Lie

Il parametro `max_depth` nei report di accessibilita' conta l'ordine delle parole di Lie:

- depth 1: generatori $\{f,g_1,g_2\}$;
- depth 2: bracket del primo ordine;
- depth 3: bracket iterati;
- eccetera.

Il file `accessibility_lie_words.py` costruisce la base combinatoria delle parole, mentre `accessibility_caracciolo.py` ne valuta numericamente i campi.

---

## 11. Osservabilita' Caracciolo

`observability_caracciolo.py` costruisce la codistribuzione locale nonlineare e la confronta con l'osservabilita' linearizzata.

Per ogni output set $Y1,Y2,Y3,Z$:

1. si costruiscono gli osservabili scalari;
2. si calcolano i gradienti $dh$;
3. si aggiungono derivate di Lie lungo il drift e, opzionalmente, gli ingressi;
4. si conserva solo la parte numericamente indipendente.

Questa procedura e' molto importante soprattutto per:

- `Y3`, dove le pseudovelocita' non sono misurate direttamente;
- `Z`, dove l'osservabilita' dipende fortemente dalla regolarita' del look-ahead.

---

## 12. Gramiano di osservabilita' Caracciolo

`observability_gramian_caracciolo.py` aggiunge una terza lettura:

- osservabilita' nonlineare locale;
- osservabilita' linearizzata;
- Gramiano di osservabilita' su orizzonte finito.

Questo e' utile perche':

- il rango puo' essere teoricamente pieno;
- ma il Gramiano puo' essere quasi singolare;
- quindi la ricostruzione numerica puo' essere molto fragile.

Il report usa sia:

- **frozen-time Gramian**, linearizzando in un punto operativo fissato;
- **trajectory Gramian**, quando si segue l'evoluzione lungo una traiettoria.

---

## 13. Controllabilita' Caracciolo

`controllability_caracciolo.py` chiarisce una distinzione molto importante:

- l'accessibilita' nonlineare e' una proprieta' locale del sistema nonlineare;
- la controllabilita' linearizzata si legge dalla matrice di raggiungibilita';
- un claim di **local weak controllability** viene promosso esplicitamente solo in prossimita' di un equilibrio a ingresso nullo.

Questo evita una semplificazione pericolosa:

- un rango linearizzato alto lontano dall'equilibrio non viene automaticamente dichiarato "controllabile" in senso forte.

---

## 14. Identificabilita' PC1 del modello Caracciolo

## 14.1 Parametri PC1

Il gruppo PC1 e':

$$
\theta_{PC1} =
\begin{bmatrix}
m \\ J_c
\end{bmatrix}
$$

con

$$
J_c = m + \frac{I_z}{d_0^2}
$$

Il punto decisivo e' che `PC1` nasce dalla
forma stessa della dinamica ridotta dopo la proiezione del vincolo. Come visto
in Sezione 7.3, l'energia cinetica ridotta dipende da:

- $m$ nel canale longitudinale;
- $J_c = m + I_z/d_0^2$ nel canale yaw/laterale.

Questo significa che, nel modello torque-level realmente usato per la
regressione:

- $m$ e $I_z$ non compaiono come due coefficienti completamente indipendenti in
  tutte le equazioni;
- la combinazione strutturalmente naturale del secondo canale e' proprio $J_c$.

Quindi il pacchetto sceglie come gruppo PC1

$$
\theta_{PC1} = [m,\ J_c]^T
$$

perche' e' il vettore di parametri che rende il modello ridotto **lineare nei
parametri** senza introdurre ridondanze inutili.

## 14.2 Regressore locale PC1

Dal modello ridotto torque-level, costruiamo:

$$
y =
\begin{bmatrix}
s_\tau \\
d_\tau
\end{bmatrix}
=
\begin{bmatrix}
\tau_L + \tau_R \\
\tau_R - \tau_L
\end{bmatrix}
$$

e la matrice

$$
\Phi_{PC1}(x,\dot{\eta})=
\begin{bmatrix}
r u_1 + \frac{r}{d_0}\eta_2^2 & 0 \\
-\frac{r}{t}\eta_1\eta_2 & \frac{r d_0}{t}u_2
\end{bmatrix}
$$

in modo che

$$
\Phi_{PC1}\theta_{PC1}=y
$$

dove:

- $u_1 = \dot{\eta}_1$;
- $u_2 = \dot{\eta}_2$;
- $r$ = raggio ruota;
- $t$ = meta' carreggiata;
- $d_0$ = distanza del punto di look-ahead/offset cinematico.

### Da dove viene questa formula

Le equazioni ridotte equivalenti si ottengono dalla forma esplicita della mappa
di feedback statico ruota:

$$
\tau = B_c^{-1}(M_c u + h_c).
$$

Nel caso nominale senza disturbo terreno, si semplifica questa formula
nelle due combinazioni fisicamente naturali:

$$
s_\tau := \tau_L+\tau_R,
\qquad
d_\tau := \tau_R-\tau_L.
$$

Questa scelta e' molto importante:

- $s_\tau$ e' il canale **common mode**, che alimenta soprattutto la dinamica
  longitudinale;
- $d_\tau$ e' il canale **differential mode**, che alimenta soprattutto la
  dinamica yaw/laterale.

Le equazioni ridotte equivalenti sono:

$$
u_1 = \frac{\tau_L+\tau_R}{r m} - \frac{\eta_2^2}{d_0}
$$

quindi

$$
\tau_L+\tau_R = m\left(r u_1 + \frac{r}{d_0}\eta_2^2\right)
$$

e

$$
u_2 = \frac{(t/r)(\tau_R-\tau_L)+m\eta_1\eta_2}{d_0 J_c}
$$

quindi

$$
\tau_R-\tau_L = -\frac{r}{t}m\eta_1\eta_2 + \frac{r d_0}{t}J_c u_2
$$

che porta esattamente alla matrice usata.

Questa derivazione spiega anche la scelta progettuale degli scenari PC1:

- per stimare bene $m$ occorre eccitare soprattutto $s_\tau$ e il canale $u_1$;
- per stimare bene $J_c$ occorre eccitare soprattutto $d_\tau$ e il canale
  $u_2$;
- per stimare congiuntamente entrambi serve una traiettoria che renda
  indipendenti le due righe del regressore.

## 14.3 Regressore interval-integral PC1

Per evitare derivate numeriche rumorose, `caracciolo_pc1_regression.py` integra le equazioni su un intervallo:

$$
\int_{t_k}^{t_{k+1}} (\tau_L+\tau_R)\,dt
=
m\left(r\Delta\eta_1 + \frac{r}{d_0}\int \eta_2^2 dt\right)
$$

$$
\int_{t_k}^{t_{k+1}} (\tau_R-\tau_L)\,dt
=
-\frac{r}{t}m\int \eta_1\eta_2 dt
 + \frac{r d_0}{t}J_c\Delta\eta_2
$$

Questa e' la forma implementata nei blocchi `phi_rows` e `y_rows`.

## 14.4 Stato aumentato PC1

Per la versione strutturale si usa

$$
x_{aug} =
\begin{bmatrix}
X \\ Y \\ \theta \\ \eta_1 \\ \eta_2 \\ m \\ J_c
\end{bmatrix},
\qquad
\dot{m}=0,\qquad
\dot{J}_c=0
$$

e si studia l'osservabilita' locale di questo sistema con output `R1`.

Anche qui la logica e' importante: PC1 non viene validato solo con il
regressore torque-level, ma anche come problema di osservabilita' di un sistema
in cui i parametri sono stati costanti ignoti. Questo permette di distinguere:

- un caso in cui il regressore locale appare buono solo in certe finestre;
- da un caso in cui la struttura del modello rende davvero osservabili anche le
  direzioni parametriche aggiunte.

---

## 15. Identificabilita' PC2 del modello Caracciolo

## 15.1 Parametri PC2

Il pacchetto distingue:

- `PC2A`: $\theta_{PC2A}=[f_r]$
- `PC2B`: $\theta_{PC2B}=[\mu]$
- `PC2`: $\theta_{PC2}=[f_r,\mu]$

dove:

- $f_r$ = rolling resistance;
- $\mu$ = coefficiente di attrito/aderenza efficace nel modello ridotto.

La scelta di separare `PC2A`, `PC2B` e `PC2` nasce dal fatto che i due
parametri di terreno non si manifestano con la stessa chiarezza in ogni regime
di moto:

- $f_r$ agisce soprattutto come resistenza longitudinale;
- $\mu$ entra soprattutto nei contributi laterali e nei momenti di yaw;
- il problema congiunto $[f_r,\mu]$ e' quindi piu' delicato del problema
  monodimensionale su uno solo dei due parametri.

Per questo il progetto non tenta subito una stima "tutto insieme", ma costruisce
prima due sottoproblemi fisicamente leggibili:

- `PC2A`: canale rolling resistance;
- `PC2B`: canale attrito laterale/yaw;
- `PC2`: problema completo, affrontato solo dopo aver chiarito i due
  sottoproblemi.

## 15.2 Residuo terreno

La filosofia del codice e':

1. si calcola l'accelerazione ridotta reale $\dot{\eta}$;
2. si sottrae dalla coppia totale il contributo inerziale noto;
3. il residuo viene attribuito ai parametri di terreno.

Il residuo e'

$$
y_{full} =
\begin{bmatrix}
\tau_L+\tau_R \\
\tau_R-\tau_L
\end{bmatrix}
-
y_{inertial}(x,\dot{\eta})
$$

e viene messo nella forma

$$
y_{full} = \Phi_{full}(x)\begin{bmatrix} f_r \\ \mu \end{bmatrix}
$$

Il ragionamento teorico e' questo. La dinamica torque-level esplicita del
modello ridotto, con disturbo terreno, puo' essere scritta come

$$
\begin{aligned}
s_\tau &= m\left(r u_1 + \frac{r}{d_0}\eta_2^2\right) + r R_x, \\
d_\tau &= m\left(\frac{r d_0}{t}u_2 - \frac{r}{t}\eta_1\eta_2\right)
       + \frac{r}{t d_0} I_z u_2
       + \frac{r d_0}{t}F_y - \frac{r}{t}M_r .
\end{aligned}
$$

I primi termini sono **inerziali noti** nel milestone PC2, perche' $m$ e $I_z$
sono assunti fissati dal modello nominale o gia' trattati nel ramo PC1. I
termini $R_x$, $F_y$, $M_r$ sono invece il contributo del terreno. Quindi il
codice costruisce il residuo proprio come:

$$
\text{residuo terreno} =
\text{coppia totale} - \text{parte inerziale nota}.
$$

Questo e' il motivo per cui in `caracciolo_pc2_regression.py` compare la
funzione `_known_inertial_channels(...)`: il suo scopo non e' introdurre una
nuova teoria, ma isolare il blocco delle equazioni in cui rimangono soltanto i
parametri di terreno.

## 15.3 Costruzione del regressore completo

Il file `caracciolo_pc2_regression.py` non scrive a mano una formula chiusa fragile per tutte le condizioni di segno. Invece costruisce le due colonne del regressore usando il disturbo ridotto del modello:

- colonna `f_r`: si valuta il disturbo con $f_r=1,\ \mu=0$;
- colonna `\mu`: si valuta il disturbo con $f_r=0,\ \mu=1$.

In questo modo

$$
\Phi_{full}(x) = \begin{bmatrix} \phi_{fr}(x) & \phi_\mu(x) \end{bmatrix}
$$

e il modello resta lineare nei parametri ignoti, pur usando una fisica di disturbo dipendente dallo stato.

La ragione per cui si costruisce il regressore per colonne è che il disturbo di terreno implementato in
`terrain_disturbance_from_state(...)` contiene:

$$
R_x = f_r \,\frac{m g}{2}(s_{x1}+s_{x2}),
$$

$$
F_y = \mu \,\frac{m g}{a+b}(b\,s_{y1}+a\,s_{y3}),
$$

$$
M_r = \mu \,\frac{a b m g}{a+b}(s_{y1}-s_{y3})
     + f_r \,\frac{t m g}{2}(s_{x2}-s_{x1}),
$$

dove:

- $g$ e' la gravita';
- $a,b$ sono le distanze del baricentro dagli assi anteriore/posteriore;
- $t$ e' la meta carreggiata;
- $s_{x1}, s_{x2}, s_{y1}, s_{y3} \in \{-1,0,+1\}$ sono i segni delle
  velocita' di contatto longitudinali e laterali.

Queste formule mostrano che:

- il modello e' **lineare in $f_r$ e $\mu$**;
- ma i coefficienti di tali parametri dipendono dal regime di contatto tramite
  i segni delle velocita'.

Invece di manipolare a mano tutte le combinazioni di segni, il pacchetto adotta
una procedura piu' robusta:

1. valuta il disturbo con $f_r=1,\mu=0$;
2. valuta il disturbo con $f_r=0,\mu=1$;
3. usa i risultati come colonne del regressore.

Questa scelta mantiene trasparente il legame

$$
\text{modello di disturbo} \longrightarrow \text{colonne del regressore}.
$$

## 15.4 Proiezione sui sottogruppi

Per `PC2A` il codice tiene la colonna di $f_r$ e sottrae il contributo noto di $\mu$:

$$
y_{PC2A} = y_{full} - \phi_\mu(x)\,\mu_{nom}
$$

Per `PC2B` fa l'opposto:

$$
y_{PC2B} = y_{full} - \phi_{fr}(x)\,f_{r,nom}
$$

Per `PC2` usa entrambe le colonne.

La logica di questa proiezione e' la seguente:

- se si vuole stimare solo $f_r$, allora $\mu$ viene trattato come noto e il
  suo contributo viene spostato nel lato noto dell'equazione;
- se si vuole stimare solo $\mu$, allora si fa il contrario;
- se si vogliono stimare entrambi, nessuna colonna viene eliminata.

In questo modo i sottoproblemi `PC2A` e `PC2B` sono ottenuti in modo coerente
dal problema completo, non costruiti con formule scollegate.

## 15.5 Filtri mode-aware

Il punto piu' delicato di PC2 e' che non ogni intervallo temporale e' informativo.

`caracciolo_pc2_mode_filters.py` calcola:

- segni longitudinali di velocita' di contatto;
- segni laterali;
- medie di $|\eta_1|$ e $|\eta_2|$;
- etichette `straight_like` / `turning_like`.

Le regole sono:

### PC2A

Valida una finestra se:

- $|\eta_1|$ e' abbastanza grande;
- i segni longitudinali sono coerenti e stabili;
- il moto e' quasi rettilineo.

### PC2B

Valida una finestra se:

- $|\eta_1|$ e' abbastanza grande;
- i segni laterali sono opposti e stabili;
- il moto e' di svolta.

### PC2

Valida una finestra se:

- valgono contemporaneamente condizioni longitudinali e laterali;
- il moto e' in regime di turning.

Questi filtri sono centrali: senza di essi la regressione PC2 sarebbe formalmente costruibile, ma spesso poco significativa o male condizionata.

Qui sta una delle decisioni piu' importanti del pacchetto. Dal solo punto di
vista algebrico, si potrebbe costruire una riga di regressore PC2 in ogni
intervallo. Ma il progetto sceglie di **non fidarsi della sola esistenza della
formula**. Chiede anche che la finestra sia fisicamente informativa:

- per `PC2A` il moto deve assomigliare a una marcia rettilinea, altrimenti il
  canale di rolling resistance si confonde con effetti laterali;
- per `PC2B` il moto deve avere una chiara componente di svolta, altrimenti la
  colonna di $\mu$ resta debole;
- per `PC2` serve una finestra capace di informare entrambe le direzioni.

I filtri mode-aware sono quindi il ponte tra:

- la correttezza formale del regressore;
- e la sua utilita' pratica come strumento di identificazione.

## 15.6 Forma interval-integral PC2

Come in PC1, il codice integra il regressore su intervalli finiti. Pero' qui usa una forma numericamente piu' robusta:

- costruisce il campione locale al tempo iniziale e finale;
- integra con trapezi il residuo e il regressore completi;
- poi applica la proiezione di gruppo;
- infine filtra la finestra con la logica mode-aware.

Questo e' il motivo per cui nel codice compaiono:

- `row_validity_history`
- `accepted_mask`
- espansione delle progressioni cumulative/sliding su tutta la timeline

anche dove alcune finestre vengono scartate.

---

## 16. Modelli di misura e scenari di eccitazione

## 16.1 Modelli di misura

`caracciolo_measurement_models.py` formalizza l'ipotesi di milestone:

$$
R1 = [X,Y,\theta,\eta_1,\eta_2]
$$

misurato direttamente.

Questo significa:

- niente osservatore interno nel ramo di identificazione;
- niente derivazione numerica di $\eta_1,\eta_2$ da sole pose;
- le regressioni lavorano su uno stato ridotto noto.

Questa e' una scelta di milestone molto importante. Senza la misura diretta di
$\eta_1,\eta_2$:

- PC1 richiederebbe derivate numeriche piu' rumorose o un osservatore;
- PC2 diventerebbe ancora piu' fragile, perche' i filtri mode-aware e il
  modello di terreno dipendono proprio dai regimi di pseudovelocita'.

Il pacchetto congela quindi volutamente il problema di sensing e concentra
l'analisi sul problema strutturale di regressione ed eccitazione.

## 16.2 Scenari PC1

`caracciolo_identification_scenarios.py` genera:

- common-mode multisine;
- differential-mode multisine;
- combined multisine;
- chirp sum/diff.

Sono progettati per eccitare selettivamente:

- il canale longitudinale/massa;
- il canale yaw/inertia;
- oppure entrambi.

Nel dettaglio:

- gli scenari **common-mode** fanno crescere soprattutto $s_\tau$, quindi
  informano la riga del regressore legata a $m$;
- gli scenari **differential-mode** fanno crescere soprattutto $d_\tau$, quindi
  informano la riga del regressore legata a $J_c$;
- gli scenari **combined** e **chirp sum/diff** servono a distribuire
  informazione su un intervallo piu' ricco di frequenze e accoppiamenti, cosi'
  da testare la robustezza del rango del regressore e non solo la sua validita'
  in un punto.

## 16.3 Scenari PC2

`caracciolo_pc2_scenarios.py` separa scenari:

- rettilinei/common-mode per `PC2A`;
- turning/differential per `PC2B`;
- misti per `PC2`.

Questo riflette la fisica del problema:

- rolling resistance emerge soprattutto in moto rettilineo;
- attrito laterale emerge soprattutto in svolta;
- il problema congiunto richiede entrambe le componenti.

Questo e' il motivo per cui gli scenari non vengono generati come semplici
input casuali, ma in famiglie progettate:

- `common-mode multisine` o `accel/decel` per dare energia al canale
  longitudinale;
- `differential-mode multisine`, `yaw chirp` o `turn const` per rendere visibile
  la componente laterale/yaw;
- scenari misti o `figure8` per testare il caso congiunto.

La teoria che guida questa scelta e' quella dell'**eccitazione persistente
direzionale**: non basta muovere il sistema, bisogna muoverlo nelle direzioni
che rendono indipendenti le colonne del regressore.

## 16.4 Rollout

`caracciolo_identification_rollout.py` integra il modello ridotto con RK4.

Scelta implementativa importante:

- il passo interno RK4 e' piu' fine della griglia di campionamento esterna;
- questo evita di confondere errori di integrazione con problemi di eccitazione o identificabilita'.

Anche questa e' una decisione strutturale, non solo numerica: se il rollout
fosse troppo grossolano, un cattivo condizionamento del regressore potrebbe
essere scambiato per semplice errore di integrazione. Separare:

- griglia fisica di campionamento;
- e passo numerico interno del simulatore

serve quindi a proteggere il significato delle conclusioni strutturali.

---

## 17. Layer di report, plotting e ROS2

I moduli `*_plot_report.py` prendono i JSON prodotti e producono figure ordinate secondo:

- studio di eccitazione;
- validazione estimatore;
- confronto rank/conditioning/output set;
- summary finali di milestone.

`structural_node.py`:

- legge i parametri;
- richiama la funzione giusta del ramo Trojnacki o Caracciolo;
- scrive il JSON finale.

---

## 18. Glossario dei simboli principali

- $x$: stato
- $u$: ingresso
- $y$: uscita
- $f(x)$: drift
- $g_i(x)$: campo vettoriale di ingresso
- $[a,b]$: bracket di Lie
- $L_f h$: derivata di Lie
- $A,B,C$: matrici del sistema linearizzato
- $\mathcal{R}$: matrice di reachability
- $\mathcal{O}$: matrice di osservabilita'
- $W_o$: Gramiano di osservabilita'
- $\Phi$: regressore di identificazione
- $\theta$: vettore di parametri ignoti
- $\hat{\theta}$: stima dei parametri
- $\sigma_{min}$: minimo valore singolare
- $\lambda_{min}$: minimo autovalore del Gramiano $\Phi^T\Phi$
- $\kappa$: numero di condizionamento

### Simboli Trojnacki

- $i$: corrente
- $\omega$: velocita' angolare ruota
- $V$: tensione
- $R_d$: resistenza
- $L_d$: induttanza
- $k_e$: costante di back-EMF
- $n_d$: rapporto del drive
- $\kappa = k_e n_d$

### Simboli Caracciolo

- $X,Y$: coordinate planari
- $\theta$: yaw
- $\eta_1$: pseudovelocita' longitudinale
- $\eta_2$: pseudovelocita' laterale/yaw
- $\xi$: stato di dynamic extension
- $d_0$: offset del punto di look-ahead
- $m$: massa
- $I_z$: inerzia yaw
- $J_c = m + I_z/d_0^2$
- $r$: raggio ruota
- $t$: meta carreggiata
- $a$: distanza del baricentro dall'asse anteriore
- $b$: distanza del baricentro dall'asse posteriore
- $\tau_L,\tau_R$: coppie ruote sinistra/destra
- $s_\tau = \tau_L+\tau_R$: canale common-mode delle coppie
- $d_\tau = \tau_R-\tau_L$: canale differential-mode delle coppie
- $u_1 = \dot{\eta}_1$: accelerazione ridotta longitudinale
- $u_2 = \dot{\eta}_2$: accelerazione ridotta yaw/laterale
- $R_x$: forza resistente longitudinale
- $F_y$: forza laterale
- $M_r$: momento resistente yaw
- $f_r$: rolling resistance
- $\mu$: coefficiente di attrito efficace
- $R1 = [X,Y,\theta,\eta_1,\eta_2]$: ipotesi di misura del milestone di identificazione
- $z=[z_1,z_2]^T$: output di look-ahead

---

## 19. Zero dynamics

La zero dinamica **non e' sviluppata come modulo nativo di questo pacchetto**.
`scout_structural_analysis` lavora su proprieta' strutturali vicine:

- accessibilita';
- osservabilita';
- Gramiani;
- controllabilita' linearizzata;
- identificabilita' parametrica.

La teoria della **relative degree** e della **zero dynamics** del ramo
Caracciolo vive invece principalmente in:

- `scout_model_caracciolo/scout_model_caracciolo/relative_degree.py`
- `scout_model_caracciolo/scout_model_caracciolo/zero_dynamics.py`

e viene poi richiamata a livello di report in:

- `scout_experiments/scout_experiments/caracciolo_zero_dynamics_report.py`

Per capire bene il ruolo di questa sezione conviene pero' chiarire prima la
teoria generale.

### 19.1 Che cos'e' un manifold

Un **manifold** e' un
insieme di punti dello spazio di stato definito da uno o piu' vincoli
regolari. In pratica, e' una "superficie" immersa nello spazio degli stati.

Se il sistema ha stato $x \in \mathbb{R}^n$ e imponiamo un vincolo

$$
\psi(x)=0,
$$

allora l'insieme

$$
\mathcal{M} = \{x \in \mathbb{R}^n : \psi(x)=0\}
$$

e' la manifold definita da quel vincolo, a patto che il gradiente di $\psi$
non degeneri.

Esempi intuitivi:

- in $\mathbb{R}^3$, l'equazione $x^2+y^2+z^2-1=0$ definisce la sfera unitaria;
- nello spazio di stato di un sistema dinamico, l'equazione `output = 0`
  definisce la **manifold di zero output**;
- l'equazione `vincolo non olonomo = 0` definisce una famiglia di velocita'
  ammissibili.

Nel contesto del controllo, una manifold e' importante soprattutto quando e'
**invariante** con la dinamica: cioe' quando il
sistema puo' muoversi restando su quella superficie.

### 19.2 Che cos'e' la zero dynamics in teoria

Consideriamo un sistema nonlineare affine

$$
\dot{x} = f(x) + \sum_{i=1}^m g_i(x)u_i,
\qquad
y = h(x),
$$

dove:

- $x$ e' lo stato;
- $u$ e' l'ingresso;
- $y$ e' l'uscita che vogliamo regolare.

Se il sistema ha grado relativo ben definito, si puo' introdurre una
trasformazione di coordinate di tipo:

$$
(\xi,\eta) = T(x),
$$

dove:

- $\xi$ raccoglie le **catene esterne dell'uscita**, cioe' l'uscita e le sue
  derivate fino al relativo grado;
- $\eta$ raccoglie le **coordinate interne**, cioe' la parte di stato non vista
  direttamente dall'uscita.

Nel caso SISO, la forma normale classica e':

$$
\begin{aligned}
\dot{\xi}_1 &= \xi_2 \\
\dot{\xi}_2 &= \xi_3 \\
&\vdots \\
\dot{\xi}_r &= \alpha(x) + \beta(x)u \\
\dot{\eta} &= q(\eta,\xi).
\end{aligned}
$$

La **zero dynamics** e' la dinamica interna ottenuta imponendo che l'uscita sia
identicamente nulla, cioe' imponendo

$$
\xi = 0.
$$

Quindi la dinamica interna associata e'

$$
\dot{\eta} = q(\eta,0).
$$

Interpretazione:

- la parte $\xi$ descrive come si muove l'uscita;
- la parte $\eta$ descrive cosa succede "dietro le quinte" mentre l'uscita
  viene tenuta a zero;
- la zero dynamics dice se il sistema resta benigno o instabile quando
  l'uscita e' perfettamente annullata.

Se il grado relativo totale vale

$$
r_{tot} < n,
$$

allora restano coordinate interne e la zero dynamics ha dimensione

$$
n-r_{tot}.
$$

Se invece

$$
r_{tot} = n,
$$

allora non restano coordinate interne e si dice che la zero dynamics ha
dimensione zero.

### 19.3 Zero manifold e zero dynamics non sono la stessa cosa

1. la **zero-output manifold**, cioe' l'insieme degli stati per cui l'uscita
   e la sua catena richiesta sono nulle;
2. la **zero dynamics**, cioe' la dinamica interna che resta su quella
   manifold quando il sistema viene vincolato a mantenere l'uscita a zero.

Nel caso di relativo grado ben definito, la zero-output manifold si puo'
pensare come

$$
\mathcal{Z} = \{x : \xi(x)=0\}.
$$

La zero dynamics e' allora la dinamica "dentro" $\mathcal{Z}$ sulle coordinate
interne $\eta$.

Questa distinzione e' essenziale nel progetto, perche' nel caso Caracciolo la
manifold formale di zero output esiste come oggetto geometrico, ma cade
esattamente sulla superficie dove la feedback linearization perde validita'.

### 19.4 Come questa teoria appare nel progetto Caracciolo

Nel progetto, l'uscita usata per la feedback linearization e'

$$
Z =
\begin{bmatrix}
X + d_0\cos\theta \\
Y + d_0\sin\theta
\end{bmatrix}.
$$

Questa e' l'uscita di look-ahead gia' discussa nelle sezioni strutturali del
ramo Caracciolo.

Il file `relative_degree.py` mostra che, **fuori dalla superficie singolare**

$$
\eta_1 = 0,
$$

l'uscita $Z$ ha relativo grado vettoriale

$$
[3,3].
$$

Poiche' lo stato esteso Caracciolo ha dimensione 6,

$$
n = 6,
\qquad
r_{tot} = 3+3 = 6,
$$

quindi nel chart FL regolare si ha:

- grado relativo totale pieno;
- nessuna coordinata interna residua;
- zero dynamics di dimensione
  $$
  n-r_{tot}=0.
  $$

Questo e' il motivo per cui nel progetto si dice che, **lontano dalla
singolarita'**, il modello e' input-state linearizable e non lascia dinamica
interna non banale.

### 19.5 La manifold formale di zero output nel caso Caracciolo

Il file `zero_dynamics.py` costruisce un campione sulla manifold di
zero output imponendo:

$$
X = -d_0\cos\theta,
\qquad
Y = -d_0\sin\theta,
\qquad
\eta_1 = 0,
\qquad
\xi = 0.
$$

Queste condizioni non sono scelte arbitrarie: nascono dal voler imporre che il
punto di look-ahead e la sua catena esterna risultino annullati.

Il punto cruciale e' che questa costruzione forza proprio

$$
\eta_1 = 0.
$$

Ma nel modello Caracciolo la matrice di decoupling della FL soddisfa

$$
\det(\alpha(x)) = -\frac{\eta_1}{d_0}.
$$

Quindi, sulla manifold di zero output:

$$
\det(\alpha(x)) = 0.
$$

In altre parole:

- il chart FL e' regolare solo per $\eta_1 \neq 0$;
- la manifold di zero output cade invece su $\eta_1 = 0$;
- quindi il luogo in cui si vorrebbe leggere la zero dynamics coincide con la
  superficie in cui la mappa di decoupling perde rango.

Questa e' la sottigliezza teorica piu' importante del caso Caracciolo.

### 19.6 Cosa significa questo, fisicamente e geometricamente

Il significato non e' che "la zero dynamics non esiste" in senso assoluto, ma
che **la lettura standard tramite il chart FL regolare non e' valida proprio
sulla manifold di zero output**.

Nel linguaggio del progetto:

- lontano da $\eta_1=0$, l'uscita di look-ahead ha pieno relativo grado e
  nessuna coordinata interna residua;
- ma appena si impone formalmente zero output, si scivola sulla superficie
  singolare del decoupling;
- percio' la zero dynamics va interpretata soprattutto come fatto geometrico:
  la formal zero manifold collassa sulla singolarita' della FL.

Questo e' il motivo per cui `zero_dynamics.py` non integra una "dinamica
interna nascosta" classica, ma costruisce un **report interpretativo** che
mette insieme:

- relativo grado locale nel punto corrente;
- campione formale sulla zero manifold;
- validita' o meno del decoupling su quella manifold.

### 19.7s Come questa teoria viene usata nelle analisi del progetto

Anche se il modulo zero-dynamics non vive in `scout_structural_analysis`, la
sua teoria influenza direttamente questo pacchetto.

Infatti:

1. l'output `Z` studiato qui e' lo stesso output di look-ahead della FL;
2. il punto operativo `near_singularity` viene introdotto proprio per studiare
   cosa succede quando $\eta_1$ si avvicina a zero;
3. i report di osservabilita', accessibilita' e Gramiano del ramo Caracciolo
   vanno letti insieme alle metriche di validita' del decoupling;
4. il fatto che la zero manifold cada su $\eta_1 = 0$ spiega perche' nel
   progetto c'e' tanta attenzione a:
   - determinante della matrice di decoupling;
   - condition number;
   - vicinanza alla soglia `eta1_min`;
   - distinzione tra punti regolari e punti quasi singolari.

Quindi la teoria della zero dynamics viene usata nel progetto non per
progettare un controllore interno separato, ma per dare una lettura corretta
del limite strutturale della feedback linearization Caracciolo.


## 20. Conclusione

`scout_structural_analysis` e' il pacchetto che fornisce la giustificazione teorica delle scelte di sensing, eccitazione e identificazione usate nel progetto.

Nel ramo Trojnacki mostra, in forma molto pulita, come un sottosistema elettrico ridotto possa essere:

- accessibile;
- osservabile;
- identificabile rispetto ai parametri $R_d$ e $\kappa$.

Nel ramo Caracciolo mostra invece un quadro piu' ricco:

- accessibilita' del plant esteso;
- osservabilita' sotto output diversi;
- ruolo cruciale del punto di look-ahead;
- identificazione separata di parametri inerziali (`PC1`) e di terreno (`PC2`);

