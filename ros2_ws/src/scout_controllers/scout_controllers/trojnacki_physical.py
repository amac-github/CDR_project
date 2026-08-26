# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Controllers for the actual 14-state Trojnacki/Dugoff plant.

Unlike ``scout_controllers.trojnacki`` this module never replaces the contact
model by a full-rank algebraic map H.  The outer loop produces only the two
admissible differential-drive commands (v, yaw_rate); lateral body velocity is
not directly actuated.  The inner laws are derived from the wheel and DC-drive
subsystem

    Jw*w_dot = kt*i - tau_L(x)
    L*i_dot  = u - R*i - kb*w.

Backstepping uses
    z_w = w-w_d,
    i_d = (tau_L + Jw*w_d_dot - K_w*z_w)/kt,
    z_i = i-i_d,
    u   = R*i + kb*w + L*i_d_dot - K_i*z_i - kt*z_w,
which gives W_dot=-z_w^T K_w z_w-z_i^T K_i z_i for
W=1/2 Jw||z_w||^2+1/2 L||z_i||^2 when saturation is inactive and reference
 derivatives are exact.  The adaptive version replaces [R,kb] by estimates and
uses the matching Lyapunov update law.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from scout_model_trojnacki import TrojnackiPlant

Array=np.ndarray


# Normalizza l'angolo nell'intervallo principale per rendere continui gli errori di orientamento del controllore.
def wrap(a: float) -> float:
    return (float(a)+math.pi)%(2*math.pi)-math.pi


# Raccoglie i guadagni dell'outer loop e dei diversi inner loop usati quando i controllori Trojnacki pilotano
# direttamente il plant fisico.
@dataclass
class PhysicalGains:
    kx: float=1.8
    ky: float=4.0
    kth: float=3.0
    krho: float=1.0
    kalpha: float=3.5
    kbeta: float=-1.0
    wheel_k: float=0.18
    current_k: float=0.20
    derivative_tau: float=0.025
    voltage_limit: float=24.0
    gamma_R: float=0.10
    gamma_kb: float=0.015
    R_bounds: tuple[float,float]=(0.2,4.0)
    kb_bounds: tuple[float,float]=(0.05,1.5)


# Implementa la base comune dei controllori sul plant fisico: genera riferimenti di posa, corpo, ruote e correnti e
# prepara le grandezze condivise dai diversi metodi.
class PhysicalTrojnackiController:
    name='base'
    # Inizializza `PhysicalTrojnackiController` memorizzando i parametri di costruzione (model, gains) e preparando
    # cache, guadagni o stato interno necessari ai passi successivi.
    def __init__(self, model: TrojnackiPlant, gains: PhysicalGains|None=None):
        self.model=model
        self.g=gains or PhysicalGains()
        self.prev_wref=None
        self.prev_wref_dot=None
        self.prev_iref=None
        self.theta_hat=np.array([model.params.drive.resistance,
                                 model.params.drive.back_emf*model.params.drive.gear_ratio],float)
        self.last={}
        self._theta_dot=np.zeros(2)

    # Calcola il riferimento di velocità del corpo a partire dall'errore di posa, combinando feedforward del task e
    # feedback geometrico dell'outer loop.
    def _outer(self,state,sample):
        b=self.model.unpack(state)
        x,y,psi=b.pose
        dx=float(sample.q_ref[0]-x); dy=float(sample.q_ref[1]-y)
        ex= math.cos(psi)*dx + math.sin(psi)*dy
        ey=-math.sin(psi)*dx + math.cos(psi)*dy
        eth=wrap(float(sample.q_ref[2]-psi))
        if sample.mode=='posture':
            rho=math.hypot(dx,dy)
            if rho<1e-9:
                alpha=0.0
            else:
                alpha=wrap(math.atan2(dy,dx)-psi)
            beta=wrap(float(sample.q_ref[2])-psi-alpha)
            v=self.g.krho*rho*math.cos(alpha)
            om=self.g.kalpha*alpha+self.g.kbeta*beta
        else:
            vd=math.hypot(float(sample.q_ref_dot[0]),float(sample.q_ref_dot[1]))
            omd=float(sample.q_ref_dot[2])
            v=vd*math.cos(eth)+self.g.kx*ex
            om=omd+self.g.ky*vd*ey+self.g.kth*math.sin(eth)
        v=float(np.clip(v,-0.8,0.8)); om=float(np.clip(om,-2.0,2.0))
        r=float(np.mean(self.model.params.geometry.wheel_radius)); half=0.5*self.model.params.geometry.track_width
        wl=(v-half*om)/r; wr=(v+half*om)/r
        return np.array([wl,wr,wl,wr]), np.array([ex,ey,eth]), np.array([v,om])

    # Stima una derivata numerica filtrata del segnale di riferimento, riducendo il rumore che entrerebbe negli
    # inner loop dinamici.
    def _filtered_derivative(self,value,previous,previous_derivative,dt):
        if previous is None:
            raw=np.zeros_like(value)
        else:
            raw=(value-previous)/dt
        if previous_derivative is None:
            derivative=raw
        else:
            a=dt/(self.g.derivative_tau+dt)
            derivative=previous_derivative+a*(raw-previous_derivative)
        return derivative

    # Costruisce in cascata riferimenti di velocità corpo, velocità ruota, accelerazioni e correnti richiesti dal
    # controllore fisico al passo corrente.
    def _references(self,state,sample,dt):
        b=self.model.unpack(state)
        wref,epose,body_cmd=self._outer(state,sample)
        wref_dot=self._filtered_derivative(wref,self.prev_wref,self.prev_wref_dot,dt)
        load=self.model.wheel_load(state)
        p=self.model.params
        zw=b.wheel_speed-wref
        iref=(load+p.wheel.spin_inertia*wref_dot-self.g.wheel_k*zw)/p.drive.torque_gain
        iref_dot=self._filtered_derivative(iref,self.prev_iref,None if self.prev_iref is None else self.last.get('iref_dot'),dt)
        self.prev_wref=wref.copy(); self.prev_wref_dot=wref_dot.copy(); self.prev_iref=iref.copy()
        return b,wref,wref_dot,iref,iref_dot,zw,epose,body_cmd,load

    # Hook chiamato dopo l'integrazione del plant per aggiornare eventuali parametri adattativi; nella classe base
    # non introduce adattamento.
    def adapt_after_step(self,*args):
        pass


# Implementa il computed torque sul plant fisico, usando il modello nominale per compensare la dinamica meccanica ed
# elettrica e produrre quattro tensioni motore.
class ComputedTorquePhysical(PhysicalTrojnackiController):
    name='computed_torque'
    # Calcola le quattro tensioni del computed torque fisico a partire da stato e riferimenti, compensando contro-
    # EMF, resistenza e dinamica ruota prevista.
    def command(self,state,sample,dt):
        b,wref,wref_dot,iref,iref_dot,zw,epose,body_cmd,load=self._references(state,sample,dt)
        p=self.model.params; zi=b.current-iref
        # Exact electrical inversion plus stable current loop.  Wheel error is
        # stabilized by the virtual current definition above.
        u=p.drive.resistance*b.current+p.drive.back_emf*p.drive.gear_ratio*b.wheel_speed \
          +p.drive.inductance*iref_dot-self.g.current_k*zi
        self.last={'w_ref':wref,'i_ref':iref,'iref_dot':iref_dot,'e_pose':epose,
                   'body_cmd':body_cmd,'theta_hat':self.theta_hat.copy(),'z_w':zw,'z_i':zi}
        return np.clip(u,-self.g.voltage_limit,self.g.voltage_limit)


# Implementa il backstepping fisico in cascata corpo-ruote-correnti, stabilizzando progressivamente ogni errore
# prima di calcolare le tensioni motore.
class BacksteppingPhysical(PhysicalTrojnackiController):
    name='backstepping'
    # Propaga il backstepping lungo i livelli meccanico ed elettrico e restituisce le quattro tensioni necessarie a
    # stabilizzare corpo, ruote e correnti.
    def command(self,state,sample,dt):
        b,wref,wref_dot,iref,iref_dot,zw,epose,body_cmd,load=self._references(state,sample,dt)
        p=self.model.params; zi=b.current-iref
        u=p.drive.resistance*b.current+p.drive.back_emf*p.drive.gear_ratio*b.wheel_speed \
          +p.drive.inductance*iref_dot-self.g.current_k*zi-p.drive.torque_gain*zw
        self.last={'w_ref':wref,'i_ref':iref,'iref_dot':iref_dot,'e_pose':epose,
                   'body_cmd':body_cmd,'theta_hat':self.theta_hat.copy(),'z_w':zw,'z_i':zi}
        return np.clip(u,-self.g.voltage_limit,self.g.voltage_limit)


# Estende il backstepping fisico con stima online dei parametri elettrici incerti, mantenendo le stime entro limiti
# fisicamente ammissibili.
class AdaptiveBacksteppingPhysical(BacksteppingPhysical):
    name='adaptive_backstepping'
    # Calcola le tensioni usando le stime correnti dei parametri elettrici e salva i regressori necessari
    # all'aggiornamento adattativo dopo il passo di simulazione.
    def command(self,state,sample,dt):
        b,wref,wref_dot,iref,iref_dot,zw,epose,body_cmd,load=self._references(state,sample,dt)
        p=self.model.params; zi=b.current-iref
        Rhat,kbhat=self.theta_hat
        u=Rhat*b.current+kbhat*b.wheel_speed+p.drive.inductance*iref_dot \
          -self.g.current_k*zi-p.drive.torque_gain*zw
        reg=np.array([float(b.current@zi),float(b.wheel_speed@zi)])
        self._theta_dot=-np.array([self.g.gamma_R,self.g.gamma_kb])*reg
        lo=np.array([self.g.R_bounds[0],self.g.kb_bounds[0]]); hi=np.array([self.g.R_bounds[1],self.g.kb_bounds[1]])
        for j in range(2):
            if self.theta_hat[j]<=lo[j] and self._theta_dot[j]<0: self._theta_dot[j]=0
            if self.theta_hat[j]>=hi[j] and self._theta_dot[j]>0: self._theta_dot[j]=0
        self.last={'w_ref':wref,'i_ref':iref,'iref_dot':iref_dot,'e_pose':epose,
                   'body_cmd':body_cmd,'theta_hat':self.theta_hat.copy(),'theta_dot':self._theta_dot.copy(),
                   'z_w':zw,'z_i':zi}
        return np.clip(u,-self.g.voltage_limit,self.g.voltage_limit)
    # Aggiorna le stime dei parametri elettrici usando errore osservato e regressori memorizzati, quindi applica la
    # proiezione nei limiti ammessi.
    def adapt_after_step(self,state,voltage,next_state,dt):
        self.theta_hat += dt*self._theta_dot
        self.theta_hat[0]=np.clip(self.theta_hat[0],*self.g.R_bounds)
        self.theta_hat[1]=np.clip(self.theta_hat[1],*self.g.kb_bounds)


CONTROLLERS={'computed_torque':ComputedTorquePhysical,
             'backstepping':BacksteppingPhysical,
             'adaptive_backstepping':AdaptiveBacksteppingPhysical}

# Factory che istanzia il controllore fisico richiesto dal nome, condividendo plant nominale e guadagni senza
# duplicare la logica di selezione.
def create_physical_controller(name,model):
    return CONTROLLERS[name](model)
