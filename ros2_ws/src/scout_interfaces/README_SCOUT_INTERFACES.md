<!--
Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
No license is granted for use, copying, modification, or distribution without prior written permission.
-->

# `scout_interfaces`

## A cosa serve questo Pacchetto

`scout_interfaces` e' il pacchetto ROS 2 che definisce i tipi di messaggio
custom usati dal resto del workspace per scambiare dati legati al rover.

In questo progetto serve scambiare dati strutturati del rover, per esempio:

- stato completo del robot
- stato a livello ruote
- riferimenti ruota
- comandi di attuazione
- informazioni di slip/contatto
- un insieme compatto di parametri del modello

## File Nel Pacchetto

Il pacchetto e' volutamente piccolo:

- `package.xml`
- `CMakeLists.txt`
- `msg/Actuation.msg`
- `msg/ModelParams.msg`
- `msg/RobotState.msg`
- `msg/SlipState.msg`
- `msg/WheelRef.msg`
- `msg/WheelState.msg`

Qui non ci sono nodi Python e non ci sono nodi C++.

## Convenzioni Di Progetto Dei Messaggi

- la maggior parte degli array legati alle ruote ha lunghezza 4;
- l'ordine delle ruote e' coerente con il modello Trojnacki:
  `[front_left, front_right, back_left, back_right]`;
- le unita' non sono codificate da ROS in modo esplicito, quindi vanno dedotte
  dai nomi dei campi e dalle convenzioni del progetto;
- nessuno di questi messaggi include attualmente un `std_msgs/Header`.

Senza header, un messaggio non trasporta:

- timestamp
- frame id

## `msg/RobotState.msg`

Campi:

- `x`, `y`, `yaw`
- `v_x`, `v_y`, `omega_z`
- `wheel_omega[4]`
- `wheel_current[4]`

Interpretazione:

- `x`, `y`, `yaw` descrivono la posa del rover nel frame mondo/inerziale;
- `v_x`, `v_y`, `omega_z` descrivono il moto del corpo;
- `wheel_omega` contiene le velocita' angolari delle ruote;
- `wheel_current` contiene la corrente elettrica del drive per ciascuna ruota.

Questo messaggio e' concettualmente molto vicino alla rappresentazione di stato
Trojnacki in `scout_model_trojnacki/state_trojnacki.py`, dove il vettore di
stato e':

`[x, y, yaw, v_Rx, v_Ry, omega_z, wheel_omega(4), current(4)]`

Quindi `RobotState.msg` e' sostanzialmente la versione ROS di quella stessa
idea.

## `msg/WheelState.msg`

Campi:

- `omega[4]`
- `current[4]`
- `torque[4]`

Rispetto a `RobotState`, questo messaggio isola soltanto la parte a livello
ruota.

## `msg/WheelRef.msg`

Campi:

- `omega_ref[4]`
- `domega_ref[4]`

Interpretazione:

- `omega_ref` e' la velocita' ruota desiderata;
- `domega_ref` e' l'accelerazione angolare ruota desiderata.

## `msg/Actuation.msg`

Questo e' il messaggio di attuazione lato comando.

Campi:

- `voltage[4]`

Interpretazione:

- un comando di tensione per ciascuna ruota;
- unita' di misura: volt.

Questo e' coerente con la formulazione della drive unit Trojnacki, dove la
tensione e' un ingresso diretto della dinamica elettrica.

Questo livello e' piu' basso di `WheelRef.msg`:

- `WheelRef` dice che moto vogliamo ottenere dalle ruote;
- `Actuation` dice quale comando elettrico applichiamo per cercare di ottenerlo.

## `msg/SlipState.msg`

Questo messaggio espone le quantita' di interazione ruota-terreno.

Campi:

- `slip_ratio[4]`
- `slip_angle[4]`
- `f_long[4]`
- `f_lat[4]`
- `f_normal[4]`

Interpretazione:

- `slip_ratio` e' lo slip longitudinale;
- `slip_angle` e' l'angolo di slip laterale;
- `f_long` e' la forza longitudinale della ruota;
- `f_lat` e' la forza laterale della ruota;
- `f_normal` e' il carico normale.

Questo messaggio e' strettamente collegato al lato pneumatico/contatto del ramo
Trojnacki, in particolare al modello Dugoff e ai termini di interazione tra
ruote e piattaforma.

E' molto utile per:

- diagnostica
- valutazione dei controllori
- analisi di trazione
- generazione di report

## `msg/ModelParams.msg`

Questo messaggio trasporta un insieme compatto di parametri del modello.

Campi:

- `mu_0`
- `c_a`
- `c_b`
- `r_d`
- `k_m`
- `eta_d`
- `n_d`

Interpretazione:

- `mu_0`: coefficiente d'attrito nominale o parametro equivalente del terreno;
- `c_a`, `c_b`: parametri legati alla modellazione di contatto/slip;
- `r_d`: resistenza elettrica del drive;
- `k_m`: costante elettromeccanica del motore;
- `eta_d`: efficienza del drive;
- `n_d`: rapporto di trasmissione.

Questo messaggio e' utile quando si vogliono pubblicare o loggare parametri di
modello senza trasportare configurazioni molto grandi.

## Perche' Questi Messaggi Sono Importanti Nel Progetto

Questo pacchetto e' piccolo, ma e' fondamentale perche' crea l'interfaccia
comune tra:

- modelli
- controllori
- nodi ROS
- strumenti di logging
- eventuali visualizzazioni o bridge verso hardware

In pratica:

- `RobotState` e `WheelState` descrivono cosa il rover sta facendo;
- `WheelRef` descrive cosa il controllore vorrebbe far fare alle ruote;
- `Actuation` descrive quale comando fisico viene applicato;
- `SlipState` descrive come stanno lavorando i contatti ruota-terreno;
- `ModelParams` descrive con quali parametri stiamo interpretando il sistema.

