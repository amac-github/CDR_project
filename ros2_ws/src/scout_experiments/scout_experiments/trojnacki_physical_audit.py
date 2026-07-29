# Copyright (c) 2026 Alexandru Mina Amariei Cojocaru. All rights reserved.
# No license is granted for use, copying, modification, or distribution without prior written permission.

"""Severe validation campaign on the actual Trojnacki/Dugoff plant."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scout_model_trojnacki import TrojnackiPlant
from scout_controllers.trojnacki_physical import create_physical_controller
from .trojnacki_tasks import TASKS


def simulate(controller_name,task_name,dt=0.002,true_plant=None):
    model=TrojnackiPlant(); plant=true_plant or TrojnackiPlant()
    ctrl=create_physical_controller(controller_name,model)
    task=TASKS[task_name]; task.reset()
    state=plant.pack(task.initial_pose(),np.zeros(3),np.zeros(4),np.zeros(4))
    t=np.arange(int(task.duration/dt)+1)*dt
    X=np.zeros((len(t),14)); Q=np.zeros((len(t),3)); E=np.zeros((len(t),3)); U=np.zeros((len(t),4)); W=np.zeros((len(t),4)); I=np.zeros((len(t),4)); TH=np.zeros((len(t),2)); S=np.zeros((len(t),2))
    for k,tk in enumerate(t):
        sample=task.sample(float(tk),state,plant)
        u=ctrl.command(state,sample,dt)
        b=plant.unpack(state)
        dx=sample.q_ref[0]-b.pose[0]; dy=sample.q_ref[1]-b.pose[1]; c=np.cos(b.pose[2]); s=np.sin(b.pose[2])
        E[k]=[c*dx+s*dy,-s*dx+c*dy,(sample.q_ref[2]-b.pose[2]+np.pi)%(2*np.pi)-np.pi]
        X[k]=state; Q[k]=sample.q_ref; U[k]=u; W[k]=ctrl.last['w_ref']-b.wheel_speed; I[k]=ctrl.last['i_ref']-b.current; TH[k]=ctrl.last['theta_hat']
        contact=plant.snapshot(state); S[k]=[np.max(np.abs(contact['slip_ratio'])),np.max(np.abs(contact['slip_angle']))]
        if k+1<len(t):
            nxt=plant.rk4(state,u,dt)
            ctrl.adapt_after_step(state,u,nxt,dt)
            state=nxt
            if not np.all(np.isfinite(state)): raise RuntimeError((controller_name,task_name,tk))
    return dict(t=t,X=X,Q=Q,E=E,U=U,W=W,I=I,TH=TH,S=S)


def metrics(log,task):
    t=log['t']; E=log['E']; moving=(t>=min(3,0.2*task.duration))&(t<=getattr(task,'motion_duration',getattr(task,'stop_start',task.duration)))
    return {'final_position':float(np.linalg.norm(E[-1,:2])),'final_yaw':float(abs(E[-1,2])),
            'moving_position_rms':float(np.sqrt(np.mean(np.sum(E[moving,:2]**2,axis=1)))),
            'moving_yaw_rms':float(np.sqrt(np.mean(E[moving,2]**2))),
            'wheel_rms':float(np.sqrt(np.mean(np.sum(log['W'][moving]**2,axis=1)))),
            'current_rms':float(np.sqrt(np.mean(np.sum(log['I'][moving]**2,axis=1)))),
            'max_voltage':float(np.max(abs(log['U']))),'max_slip_ratio':float(np.max(log['S'][:,0])),
            'max_slip_angle':float(np.max(log['S'][:,1]))}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',default='figs_physical'); ap.add_argument('--dt',type=float,default=0.002); a=ap.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    allm={}
    for cn in ('computed_torque','backstepping','adaptive_backstepping'):
        logs={}; allm[cn]={}
        for tn in ('posture','trajectory8','path8'):
            logs[tn]=simulate(cn,tn,a.dt); allm[cn][tn]=metrics(logs[tn],TASKS[tn])
        fig,ax=plt.subplots(1,3,figsize=(14,4))
        for aa,tn in zip(ax,('posture','trajectory8','path8')):
            l=logs[tn]; aa.plot(l['Q'][:,0],l['Q'][:,1],'--',label='riferimento'); aa.plot(l['X'][:,0],l['X'][:,1],label='robot'); aa.axis('equal'); aa.grid(); aa.set_title(tn)
        ax[0].legend(); fig.suptitle('Plant Trojnacki fisico - '+cn); fig.tight_layout(); fig.savefig(out/f'troj_physical_{cn}_geom.png',dpi=180); plt.close(fig)
        fig,ax=plt.subplots(3,1,figsize=(10,8))
        for aa,tn in zip(ax,('posture','trajectory8','path8')):
            l=logs[tn]; aa.semilogy(l['t'],np.maximum(np.linalg.norm(l['E'][:,:2],axis=1),1e-10),label='posizione'); aa.semilogy(l['t'],np.maximum(abs(l['E'][:,2]),1e-10),label='yaw'); aa.semilogy(l['t'],np.maximum(np.linalg.norm(l['W'],axis=1),1e-10),label='ruote'); aa.grid(which='both'); aa.legend(); aa.set_title(tn)
        fig.tight_layout(); fig.savefig(out/f'troj_physical_{cn}_errors.png',dpi=180); plt.close(fig)
    (out/'metriche_fisiche.json').write_text(json.dumps(allm,indent=2),encoding='utf-8')
    print(json.dumps(allm,indent=2))
if __name__=='__main__': main()
