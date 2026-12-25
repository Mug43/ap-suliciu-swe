"""Regenerate supplementary diagnostics and all journal panels after reproduce.py."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import numpy as np
from src.lib.swe_solver import _euler_stage_1d_hr2, cell_energy_1d, solve_1d_ap_suliciu

ROOT = Path(__file__).resolve().parent
data = ROOT / "artifacts"
out = data / "manuscript"
out.mkdir(exist_ok=True)
J = json.loads((data / "paper_metrics.json").read_bytes())
Z = np.load(data / "paper_experiments.npz", allow_pickle=False)
G = 9.81
b=J['bench_1d'];w=J['work_precision']['stiff']
D={};N={}
def put(k,x,fmt='#.4g',old=True):
 (D if old else N)[k]=format(x,fmt)
def pct(k,x,old=False):
 (D if old else N)[k]=f'{100*x:.1f}'+r'\%'
for ab,key in zip(['Base','APHLL','MHLL','HRone','HRtwo','HRtwoEC','Hfour','Hthree','Hfive'],['rus','aphll','mhll','hr1','hr2','ec','h04','h03','h05']):
 a=b[key] if key!='ec' else J['hr2_ec']['per_case']
 for end,item in zip(['DBErr','APErr','ThackerErr','SmoothErr'],['dambreak_dry','ap_diffusive','thacker_bowl','smooth_topo']):
  if item=='smooth_topo':put(ab+'WaveScaled',a[item]*1e4,'.4g',False)
  else:put(ab+end,a[item])
 put(ab+'Composite',sum(a.values())/4)
g=(sum(b['rus'].values())-sum(b['hr2'].values()))/4
put('GainAbs',g);pct('GainRel',4*g/sum(b['rus'].values()),True)
pct('SlopeShare',(b['rus']['ap_diffusive']-b['hr2']['ap_diffusive'])/(4*g))
pct('MoundPct',J['bench_2d']['ellip_err_250'])
for key,ab in [('hr2','HRtwo'),('mhll','MHLL')]:
 for j,end in [(0,'Coarse'),(-1,'Fine')]:put('WP'+ab+'Err'+end,w[key]['err'][j])
 put('Time'+ab,w[key]['cpu_ms'][-1]/1000,'.3g',False)
put('WorkFactor',w['hr2']['flux_evals'][-1]/w['mhll']['flux_evals'][-1],'.3g',False)
for key,ab in [('hr2','HR'),('mhll','Mus'),('rus','Rus')]:
 a=np.abs(Z['prof_dambreak_dry_h_'+key]-Z['prof_dambreak_dry_h_ref']);put('Tail'+ab,np.sort(a)[-int(np.ceil(.10*len(a))):].mean())

x = (np.arange(80) + 0.5) * 0.125
bed = np.where((x > 4) & (x < 6), 0.35, 0.)
depth = 0.9 - bed
result = solve_1d_ap_suliciu(depth, 2.5*depth, bed, 0.125, 0.3, 0., "periodic", G, order=1, cfl=0.38)
minimum, increment = result["min_h_ever"], result["max_energy_increase"]
put("StepMin", minimum)
D["StepPos"] = f"+{increment*1000:.3f}"+r"\times 10^{-3}"
zero = np.zeros(4)
_, _, sharp = _euler_stage_1d_hr2(np.array([1.,0.,0.,0.]), np.array([-.7,0.,0.,0.]), zero, .1,.001,.05,"reflective",G,sharp_hi=True)
h = np.array([1.,1.,1.+1e-8,1.])
h1,q1,f1 = _euler_stage_1d_hr2(h,zero,zero,.1,.002,0.,"periodic",G)
h2,q2,f2 = _euler_stage_1d_hr2(h1,q1,zero,.1,.002,0.,"periodic",G)
energy = float(np.sum(cell_energy_1d(h,zero,zero,G)))
flux = .5*(f1[3]+f2[3])
phi = float(np.sum(cell_energy_1d(.5*(h+h2),.5*q2,zero,G)))-energy+.02*(flux[-1]-flux[0])
tol = 1e-13*energy
if not (abs(phi)<=tol and sharp[5][1]==0 and abs(sharp[0][1]-.3691736023)<1e-10
        and round(minimum,6)==.520218 and abs(increment-.003031666)<5e-10):
    raise ValueError("Check the dry-face, round-off and submerged-step diagnostics")
diagnostics = dict(StepMin=minimum,StepPos=increment,FpPos=phi,FpTol=tol,SharpFlux=sharp[0][1])
(out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2,default=float),encoding='utf8')
raw = {}
for key,ab in [('rus','Rus'),('hr2','HR'),('mhll','Mus')]:
    error = np.abs(Z['prof_dambreak_dry_h_'+key]-Z['prof_dambreak_dry_h_ref'])
    raw['Tail'+ab] = format(np.sort(error)[-int(np.ceil(.10*len(error))):].mean(),'.6f')
raw['GainAbs'] = format(g,'.6f')
raw['GainRel'] = format(400*g/sum(b['rus'].values()),'.2f')+r'\%'
raw['StepMin'] = format(minimum,'.6f')
raw['SharpFlux'] = format(sharp[0][1],'.10f')
for key,fmt in [('StepPos','+.6e'),('FpPos','.3e'),('FpTol','.3e')]:
    m,e = format(diagnostics[key],fmt).split('e')
    raw[key] = m+r'\times10^{'+str(int(e))+'}'
base = (ROOT/'report/generated/paper_metrics.tex').read_text(encoding='utf8')
(out/'metrics.tex').write_text(base+'\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in raw.items()),encoding='utf8')
lines=[]
for command,items in [('renewcommand',D),('newcommand',N)]:
    for k,val in items.items():
        lines.append('\\'+command+'{\\'+k+'}{'+val+'}')
(out/'presentation.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
rows=[]
for i,n in enumerate(J['work_precision']['N']):
    values=[str(n)]
    for key in ('aphll','mhll','hr1','hr2'):
        values.extend([format(w[key]['err'][i],'.4g'),str(w[key]['flux_evals'][i])])
    rows.append(' & '.join(values)+r'\\')
(out/'cost_rows.tex').write_text('\n'.join(rows)+'\n',encoding='utf8')
for script in ['render_panels.py','render_detail.py']:
    subprocess.run([sys.executable,str(ROOT/'tools'/script)],check=True)
shutil.copyfile(ROOT/'tools/fig_fv_stencil_tikz.tex',out/'figures/fig_fv_stencil_tikz.tex')
print("Journal figures and diagnostics written to artifacts/manuscript")
