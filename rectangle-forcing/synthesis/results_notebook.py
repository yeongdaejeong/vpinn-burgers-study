"""Build and execute the portable companion using the measured rollout data."""
import base64
import io
import json
import inspect
import zipfile

import nbformat as nb
from nbclient import NotebookClient
from paper import D,L,N,B,vals,np
from research_narrative import diagnostic_plot, stages, snips, snippet, questions, spec, short
from layer_diagnostics import grid
from velocity_maps import load_snapshots, steps, gradient_figure, final_field_figure, paired_figure

import paired_diagnostics as paired
from observation_design import notebook_intro, render_diagram

tags=[tag for row in grid for tag in row]+['presence_all400','profile_all400']
archive=io.BytesIO()
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    # Shape: method, case, time, component, seed, relative/absolute, norm.
    a=np.array([[[[vals(tag,i,j/8,c) for c in 'uvU'] for j in range(1,13)] for i in range(4)] for tag in tags])
    buf=io.BytesIO();np.save(buf,a,allow_pickle=False);z.writestr('norms.npy',buf.getvalue())
    buf=io.BytesIO();np.savez_compressed(buf,**paired.collect());z.writestr('paired.npz',buf.getvalue())
    z.writestr('methods.json',json.dumps(tags))
    for name in ['first_events','detection_summary','error_decomposition_time','overall_norms']:
        z.write(L/'presence_study'/f'{name}.csv',f'{name}.csv')
    z.write(N.parent/'step_diagnostics/by_group.csv','first_step.csv')
    z.write(B/'four_case_mean.csv','budget.csv')
    z.write(L/'compression/time_summary.csv','shape_history.csv')
    z.write(N/'questions_summary.csv','questions.csv')
    buf=io.BytesIO()
    np.save(buf,load_snapshots(),allow_pickle=False)
    z.writestr('spatial.npy',buf.getvalue())
    z.writestr('spatial_steps.json',json.dumps(steps))

cells=[]
def md(s): cells.append(nb.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nb.v4.new_code_cell(s.strip()))
md("""# Conditional prediction of forcing-induced viscous layers
## Does predicting first detection also recover the velocity field?
Four held-out forcings, five matched seeds, twelve free CN steps. The notebook contains the measurements and runs independently of the training repository. Use Python 3 with NumPy, Matplotlib, IPython and a Jupyter kernel. Run the cells in order. The collapsed first input holds a compressed data archive.

The evidence runs from the training objective through twelve diagnostic controls, free-rollout optimization, phase correction, shape supervision and event timing. Each comparison uses training P3 only where its objective calls for it; excluded-forcing P3 supplies the evaluation target.\n\nThe norm array preserves the per-seed absolute and relative P3 discrepancies from the saved evaluation files. The spatial illustrations use P3 and both frozen models at four recorded times per forcing, using seed 1009. No training or reference solve is needed to reproduce these comparisons.""")
cells.append(notebook_intro(render_diagram()))
code("payload = "+repr(base64.b64encode(archive.getvalue()).decode('ascii')))
cells[-1].metadata['jupyter']={'source_hidden':True}
code("""import base64, csv, io, json, zipfile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from IPython.display import display, Markdown
%matplotlib inline

data = zipfile.ZipFile(io.BytesIO(base64.b64decode(payload)))
def csv_rows(name):
    return list(csv.DictReader(io.StringIO(data.read(name + '.csv').decode('utf-8-sig'))))
def table(head, rows):
    lines = [head, ['---'] * len(head), *rows]
    display(Markdown('\\n'.join('| '+' | '.join(map(str,row))+' |' for row in lines)))

tags = json.loads(data.read('methods.json'))
errors = np.load(io.BytesIO(data.read('norms.npy')), allow_pickle=False)
cases = ['Smooth', 'u only', 'v only', 'Both layers']
norms = ['L²', 'H¹', 'H¹ seminorm', 'L∞']
seeds = [1009, 1013, 1019, 1021, 1031]
times = np.arange(1,13)/8
assert errors.shape == (18,4,12,3,5,2,4) and np.isfinite(errors).all()
print('18 methods × 4 forcings × 12 times × 3 fields × 5 seeds × 2 error scales × 4 norms')""")
def render_math(text):
    return text.replace(r'\[','$$').replace(r'\]','$$').replace(r'\%','%').replace('--','–')

def stage(key):
    title, parts = stages[key]
    body=['## '+title]
    fence=chr(96)*3
    for part in parts:
        if part in snips:
            ref,src=snippet(part)
            body.extend(['**Solver excerpt.** '+ref,fence+'python\n'+src+'\n'+fence])
        else:
            body.append(render_math(part))
    md('\n\n'.join(body))

md(r"""## Physical experiment and measurement
We advance $U_t+(U\cdot\nabla)U-0.035\Delta U=F_{a,b}$ on $[0,4]\times[-1,1]$ from $U=(0.6(1-y^2),0)$. Both components vanish on the walls. The left end prescribes the horizontal velocity and $\partial_xv=0$; the right end uses $\partial_xu=\partial_xv=0$. The four excluded parameter pairs are $(0.15,0.15)$, $(1.25,0.15)$, $(0.15,2.20)$ and $(2.50,2.20)$. The nine training pairs form the Cartesian product of $(0.08,1.30,2.75)$ and $(0.08,1.15,2.45)$.

P3 means continuous piecewise cubic finite elements. The graded 128 × 64 reference uses 960 fine steps. At each scored time compute velocity, gradient and pointwise errors against this reference. A layer is detected when its directional compression peak is at least 10 and its connected full width at half maximum is at most 0.15. The horizontal cut uses $-u_x(x,0)$ and the vertical cut uses $-v_y(2,y)$. First detection refers to the first sampled output satisfying **both** criteria.""")
stage('training')
md(r"""For a spatial test $\phi$, define $A(U,\phi)=((U\cdot\nabla)U,\phi)+\nu(\nabla U,\nabla\phi)$. The global Crank–Nicolson (CN) moment is $R_n=((U_n-U_{n-1})/\Delta t,\phi)+(A(U_n,\phi)+A(U_{n-1},\phi))/2-(F,\phi)$. Velocity training uses a variational physics-informed neural network (VPINN). The initial discretization uses 14 × 10 tests per component, 30 × 22 Gauss points, and twelve time steps. The L-BFGS cap limits the iterations of the quasi-Newton optimizer after Adam at each step.""")
stage('cost')
md("""## Twelve diagnostic experiments
Read each comparison within its own test population. Q1–Q8 examine choices in representation or numerical resolution. Q9–Q12 also include auxiliary forcings, history resets, specialist fits and a separate time-coordinate architecture. Values are percentages except where time units are given. Each uncertainty is a sample standard deviation across five seeds. Differences between those auxiliary results and the four-case baseline have different denominators or conditions.""")
code("""q={(r['tag'],r['metric']):r for r in csv_rows('questions')}
def diagnostic_table(specifications):
    rows=[]
    for j,definition,conditions,measures in specifications:
        for metric in measures:
            unit = 1000 if metric=='latency' else 1 if metric.endswith('seconds') else 100
            values=[]
            for tag in conditions:
                r=q[tag,metric]
                assert int(r['value_n'])==5
                values.append(f"{unit*float(r['value_mean']):.2f} ± {unit*float(r['value_sd']):.2f}")
            rows.append([j,definition,measure_names[metric],' / '.join(values)])
    table(['Q','Settings (in order)','Measure','Five-seed means ± SD'],rows)
measure_names = """+repr(short))
for lo,hi in [(1,3),(4,6),(7,9),(10,12)]:
    md('\n\n'.join(f'**Q{j}. {q}** {render_math(answer)}' for j,(q,answer) in enumerate(questions,1) if lo<=j<=hi))
    code('diagnostic_table('+repr([item for item in spec if lo<=item[0]<=hi])+')')
code(inspect.getsource(diagnostic_plot))
code("""for group in ['resources','auxiliary']:
    diagnostic_plot(csv_rows('questions'),group)
    plt.show()""")
md("""**Decision from the controls.** Recovering the second independent forcing coordinate gained 36.37 percentage points against a deficient one-coordinate model. Joint numerical refinement gained 14.11 points against the two-coordinate baseline. Denoising, sampling and time mixing supplied little comparable gain. A P3 history reset improved an auxiliary solve by 16.89 points, suggesting history propagation. To test the deployable solver, retain two coordinates, remove resets and isolate the optimization budget.""")
md("""## Does the first CN step already fail?
Compare training and held-out **vector** fields at the first step from the exact initial state. Pool forcings within each seed before comparing the five-seed means. The two groups have different forcings, so their ordering cannot estimate a generalization penalty on arbitrary forces.""")
code("""step=[r for r in csv_rows('first_step') if r['step']=='1' and r['component']=='U' and r['method'] in ('original','first_more_iterations')]
assert len(step)==4
table(['First-step condition','Forcing group','Relative L² (%)','Absolute L²'],
      [[r['method'],r['group'],f"{100*float(r['rel']):.2f} ± {100*float(r['rel_sd']):.2f}",
        f"{float(r['abs']):.4f} ± {float(r['abs_sd']):.4f}"] for r in step])""")
md("""A large error is visible in both groups before history can accumulate. Increasing the first budget cuts both first-step errors by more than half. In the free trajectories below, the initial gain partially erodes with 40 later iterations. At the last output the 40-throughout, first-400 and all-400 conditions give 42.04%, 35.71% and 25.08%. We retain all-400 to study which spatial information the remaining loss lacks.""")
md("""Increasing only the global test space gave 42.65 ± 3.73% terminal relative velocity error, while increasing only quadrature gave 37.19 ± 1.82%. The all-400 model lowered velocity error to 25.08% but still had 86.10% gradient error. A translated P3 profile minimized the coarse-quadrature loss at a +0.035 displacement, opposite in sign to the measured network lag. This test does not explain the observed displacement direction.""")
stage('spatial')
stage('shape')
md("""## Which objective improves which field norm?
Global uses only the global weak CN residual. Local adds compact tests. Location fits positive-component peak locations. Combined adds both. Width, Peak and Both each build on Combined. Presence uses a two-component presence penalty and applies position and peak penalties only on training-P3 positives. The shapes in the plot distinguish the four norms.

For each norm, divide by its corresponding P3 norm at the same time, average the four cases within each seed, and then compute the five-seed mean and sample SD. Error bars show one SD.""")
code("""labels = ['Global','+Local','Presence','+Location','+Combined','Width','Peak','Both']
shown = [tags.index(x) for x in ['grid_global_none_all400','grid_local_none_all400','presence_all400',
    'grid_location_none_all400','grid_combined_none_all400','grid_combined_width_all400',
    'grid_combined_peak_all400','grid_combined_both_all400']]
per_seed = 100*errors[shown,:,-1,2,:,0,:].mean(axis=1)
mu, sd = per_seed.mean(axis=1), per_seed.std(axis=1,ddof=1)
source = {(r['method'],r['norm']): r for r in csv_rows('overall_norms') if r['component']=='U'}
for row, tag_index in enumerate(shown):
    for j, norm in enumerate(['L2','H1','H1semi','Linf']):
        ref = source[tags[tag_index],norm]
        np.testing.assert_allclose([mu[row,j],sd[row,j]], [float(ref['mean']),float(ref['sd'])])
fig, (left,right) = plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
for tag,lab in [('all40','40 at each step'),('first400','400 first'),('all400','400 at each step')]:
    r = sorted((r for r in csv_rows('budget') if r['tag']==tag),key=lambda x:float(x['t']))
    m = np.array([100*float(x['rel_L2_mean']) for x in r]); s = np.array([100*float(x['rel_L2_sd']) for x in r])
    left.plot(times,m,label=lab); left.fill_between(times,m-s,m+s,alpha=.12)
left.set(xlabel='Time',ylabel='Relative vector L² (%)'); left.legend()
for j,n in enumerate(norms):
    right.errorbar(mu[:,j],np.arange(8)+(j-1.5)*.17,xerr=sd[:,j],fmt=['o','s','^','D'][j],ms=4,capsize=2,label=n)
right.set(yticks=range(8),yticklabels=labels,xlabel='Final relative vector error (%)')
right.invert_yaxis();right.legend(ncol=4,fontsize=8,loc='lower center',bbox_to_anchor=(.5,1))
plt.show()
table(['Loss',*norms], [[name,*[f'{a:.2f} ± {b:.2f}' for a,b in zip(m,s)]] for name,m,s in zip(labels,mu,sd)])""")
md("""## Vertical compression and case-by-case field accuracy
The left curves compare shape objectives at fixed Combined loss. The right panel compares matched five-seed means for the eight models at the final output. Units in the heatmap are percent.""")
code("""fig,(left,right)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for tag,label in [('combined','Combined'),('width','Width'),('compression','Peak'),('widthpeak','Both')]:
    series=sorted((r for r in csv_rows('shape_history') if r['case']=='2' and r['method']==tag),key=lambda r:float(r['t']))
    m=np.array([float(r['peak_mean']) for r in series]);s=np.array([float(r['peak_sd']) for r in series])
    left.plot(times,m,label=label);left.fill_between(times,m-s,m+s,alpha=.1)
left.plot(times,[float(r['p3_peak']) for r in series],'k--',label='P3')
left.set(xlabel='Time',ylabel='Maximum vertical compression',title='Vertical-only forcing');left.legend()
mat=100*errors[shown,:,-1,2,:,0,0].mean(axis=-1)
im=right.imshow(mat,cmap='Blues',aspect='auto')
for (r,c),v in np.ndenumerate(mat):
    right.text(c,r,f'{v:.1f}',ha='center',va='center',color='white' if im.norm(v)>.54 else 'black')
right.set(xticks=range(4),xticklabels=cases,yticks=range(8),yticklabels=labels,title='Final relative vector L² (%)')
plt.show()""")
md("""## Explore all sixteen crossed losses
Edit the four selections below. The heatmaps use one colour scale across the four cases. Absolute mode uses the physical norm. Relative mode uses percent. The table beneath gives the SD for each cell of the chosen forcing.""")
code("""time_index, field, norm_index, relative = 11, 'U', 0, True
case_for_table = 3
scale = 100 if relative else 1
sample = scale*errors[:16,:,time_index,'uvU'.index(field),:,0 if relative else 1,norm_index]
avg = sample.mean(axis=-1).reshape(4,4,4)
spread = sample.std(axis=-1,ddof=1).reshape(4,4,4)
row_names = ['Global','Local','Location','Combined']; col_names=['None','Peak','Width','Both']
fig, axes = plt.subplots(2,2,figsize=(9,5.8),layout='constrained')
for i, ax in enumerate(axes.flat):
    im=ax.imshow(avg[:,:,i],cmap='YlGnBu' if relative else 'inferno',vmin=avg.min(),vmax=avg.max(),aspect='auto')
    ax.set(xticks=range(4),xticklabels=col_names,yticks=range(4),yticklabels=row_names,title=cases[i])
    for (r,c),v in np.ndenumerate(avg[:,:,i]):
        ax.text(c,r,f'{v:.2f}',ha='center',va='center',color='white' if im.norm(v)>.56 else 'black')
fig.colorbar(im,ax=list(axes.flat),label=norms[norm_index]+(' (%)' if relative else ' (absolute)'))
fig.suptitle(f'{field}, t = {times[time_index]:g}');plt.show()
i = case_for_table
table([cases[i],*col_names],[[r,*[f'{avg[k,j,i]:.3f} ± {spread[k,j,i]:.3f}' for j in range(4)]] for k,r in enumerate(row_names)])""")
stage('followup')
code("MODEL_NAMES = "+repr(paired.MODEL_NAMES)+"\nMODEL_COLORS = "+repr(paired.MODEL_COLORS)+"\nCASE_NAMES = "+repr(paired.CASE_NAMES)+"\nT = times\nfrom matplotlib.lines import Line2D\n"+'\n'.join(inspect.getsource(fn) for fn in (paired.ribbon,paired.legend,paired.event_norm_plot,paired.time_plot,paired.shape_plot,paired.maps_plot,paired.profile_plot)))
md("""## 6. Why train for first onset?
The first onset is the earliest common output with peak ≥ 10 and connected half-height width ≤ 0.15. A physical crossing can occur between outputs. Combined + Peak fits vertical compression without directly penalizing incorrect event decisions. Presence therefore trains both components on positive and negative frames and supervises location and height on positive components. The top row compares first detection against P3. The bottom row shows the four terminal relative vector errors and between-seed sample SD.""")
code("""with np.load(io.BytesIO(data.read('paired.npz')),allow_pickle=False) as saved:
    paired_data={key:saved[key] for key in saved.files}
for idx,tag in enumerate(['presence_all400','grid_combined_peak_all400']):
    np.testing.assert_allclose(paired_data['norm'][idx],100*errors[tags.index(tag),:,:,:,:,0,:],rtol=2e-5)
event_norm_plot(csv_rows('first_events'),csv_rows('overall_norms'));plt.show()""")
md("""Presence matches 19/20 onsets on the common grid. Its final four-case L² error drops from 42.04% (initial model) to 17.55%, above the 10% velocity target. Full H¹, gradient seminorm and sampled maximum errors remain 59.89%, 63.50% and 61.44%. The gain supports event screening; it leaves substantial local field error.""")
md("""## First event vs. field accuracy
Exact timing is evaluated on the common 0.125 output grid. There are 20 positive and 20 negative component–seed instances. Frame counts include all 480 component–seed–time decisions. The table lists the eight plotted methods and the separate profile-supervised control.""")
code("""events={r['method']:r for r in csv_rows('detection_summary')}
cols=['exact','early','late','FN','FP','frame_FN','frame_FP']
table(['Loss','Exact','Early','Late','Missed events','False events','Missed frames','False frames'],
      [[name,*[events[tags[idx]][k] for k in cols]] for name,idx in zip(labels+['Profile'],shown+[17])])
late=[r for r in csv_rows('first_events') if r['method']=='presence_all400' and r['outcome']=='late']
assert len(late)==1
print('Single late presence event:',{k:late[0][k] for k in ['case','component','seed','p3_common','model_first']})""")
md("""### Which constraint delayed the first horizontal event?
At the two-layer P3 onset, compare the two conditions separately. Each model entry below is a mean and sample SD over the five seeds; the event counts above use the individual trajectories.""")
code("""r=next(r for r in csv_rows('shape_history') if r['method']=='compression' and r['case']=='3' and float(r['t'])==.625)
s=next(r for r in csv_rows('error_decomposition_time') if r['case']=='3' and r['component']=='u' and float(r['t'])==.625)
fmt=lambda row,key:f"{float(row[key+'_mean']):.4f} ± {float(row[key+'_sd']):.4f}"
table(['At t = 0.625','Peak (threshold ≥ 10)','Width (threshold ≤ 0.15)'],
      [['P3',f"{float(s['p3_compression']):.4f}",f"{float(s['p3_width']):.4f}"],
       ['Combined + Peak',fmt(r,'upeak'),fmt(r,'uwide')],['Presence',fmt(s,'compression'),fmt(s,'width')]])""")
md("""All five Combined + Peak horizontal peaks crossed the height threshold, but all five widths remained above 0.15. All five Presence runs detected the horizontal event on time, even though their mean peak was higher and their mean layer narrower than P3. The sole late Presence event was vertical. A more accurate first detection can coexist with a less accurate peak height at that output.""")
md("""## 7. When and where do the free rollouts differ?
Blue solid lines denote Presence; orange dash-dot lines denote Combined + Peak. Matching bands show one sample SD across the five saved seeds. All time panels use the same twelve output times. Rows distinguish component and vector denominators; values are percentages.""")
code("""time_plot(paired_data);plt.show()""")
md("""### 7.1 Spatial errors at t = 1.5
Each quantity is shown for both models on the 192 × 96 midpoint grid. Colours measure root mean squared error over seeds. In each case both models and components share one velocity scale and one gradient scale. White dotted lines mark the measurement cuts.""")
code("""maps_plot(paired_data);plt.show()""")
md("""### 7.2 Horizontal velocity and compression through the front
Compare each five-seed mean and pointwise SD band with the black dashed P3 cut. In horizontal-only flow the y = 0.45 cut exposes the off-centre mismatch. A shifted peak can flatten the mean profile.""")
code("""profile_plot(paired_data);plt.show()""")
md("""### 7.3 and 7.4 Horizontal and vertical layers through time
Each row is a held-out forcing. The columns give the peak coordinate, connected half-height width, maximum directional compression and velocity drop. The vertical dotted line marks first P3 detection on the common grid. Width curves use finite two-sided crossings; a band requires at least two seeds. The drop uses P3-centred endpoints for u and y = ±0.15 for v.""")
code("""for k in range(2):
    shape_plot(paired_data,k);plt.show()""")
md("""## Component-wise evolution and transect shape
Select a case or change the metric between the relative and absolute scales in the array. The upper curves below use the P3 norm of each individual field as denominator. The second figure compares the two velocity components on their measurement cuts. The u velocity drop uses a 0.30 interval centred on the P3 peak. The v drop uses y = ±0.15. Bands are one sample SD.""")
code("""case = 3
fig,axes=plt.subplots(1,4,figsize=(12,3.2),layout='constrained')
for j,ax in enumerate(axes):
    for c,field in enumerate('uvU'):
        a=100*errors[16,case,:,c,:,0,j]
        m,s=a.mean(1),a.std(1,ddof=1)
        ax.plot(times,m,label=field);ax.fill_between(times,m-s,m+s,alpha=.12)
    ax.set(title=norms[j]+' (%)',xlabel='Time')
axes[0].legend();fig.suptitle(cases[case]+' | Presence');plt.show()
fig,axes=plt.subplots(2,4,figsize=(12,5),layout='constrained')
for k,c in enumerate('uv'):
    group=[r for r in csv_rows('error_decomposition_time') if int(r['case'])==case and r['component']==c]
    for ax,metric in zip(axes[k],['position','width','compression','jump']):
        series=lambda key:np.array([float(r[key]) for r in group])
        m=series(metric+'_mean');s=series(metric+'_sd')
        ax.plot(times,series('p3_'+metric),'k--',label='P3')
        ax.plot(times,m,label='Presence');ax.fill_between(times,m-s,m+s,alpha=.15)
        ax.set(title=c+' '+metric,xlabel='Time')
axes[0,0].legend();plt.show()""")
md("""**Where the error starts.** In smooth flow, between 0.500 and 0.625, vector gradient error rose from 26% to 52% and the horizontal component's share rose from 38% to 70%. In horizontal-only flow, $u$ supplied 86% of squared gradient error at 0.625, before the P3 event. In vertical-only flow, $v$ supplied 94% at the first output. In two-layer flow the horizontal component supplied 99.8% of the final squared velocity error at the worst point. These shares use absolute squared errors; separately normalized component percentages answer a different question.""")
md("""## Velocity, speed and absolute error
Select a forcing with spatial_case (0–3) to show four outputs on the original 192 × 96 midpoint grid. Each row compares P3, Combined + Peak and Presence at the same time. Hot encodes gradient magnitude and the cyan arrows have a common speed scale. The final speed plot uses a symmetric blue–white–red scale centred at zero. Speed is nonnegative, so its panels use white through red. The absolute vector-error figure uses inferno. They show all four cases at the final time for seed 1009.""")
code(chr(10).join(inspect.getsource(fn) for fn in [gradient_figure, final_field_figure, paired_figure]))
code("""snapshots=np.load(io.BytesIO(data.read('spatial.npy')),allow_pickle=False)
steps=json.loads(data.read('spatial_steps.json'))
spatial_case=3
assert snapshots.shape==(4,4,3,3,96,192)
# Check the seed-1009 L² integral directly against the stored field errors.
for i,step_numbers in enumerate(steps):
    for j,step in enumerate(step_numbers):
        err=snapshots[i,j,1:,:2]-snapshots[i,j,:1,:2]
        l2=np.sqrt(8*(err**2).sum(axis=1).mean(axis=(1,2)))
        expected=errors[[tags.index('grid_combined_peak_all400'),tags.index('presence_all400')],i,step-1,2,0,1,0]
        np.testing.assert_allclose(l2,expected,rtol=2e-5,atol=1e-7)
gradient_figure(snapshots,steps,spatial_case);plt.show()
final_field_figure(snapshots);plt.show()
final_field_figure(snapshots,absolute=True);plt.show()""")
md("""## Is Combined + Peak closer to P3 than Presence?
Subtract the two final relative vector errors within each case and seed. Negative differences favour Combined + Peak. Positive differences favour Presence. The four-case comparison averages within seed before computing sample SD. Dots represent individual seeds; diamonds mark means.""")
code("""peak=100*errors[tags.index('grid_combined_peak_all400'),:,-1,2,:,0,:]
presence=100*errors[tags.index('presence_all400'),:,-1,2,:,0,:]
delta=peak-presence
paired_figure(delta);plt.show()
table(['Case',*norms], [[name,*[f'{v:+.2f} ± {s:.2f}' for v,s in zip(d.mean(0),d.std(0,ddof=1))]]
                        for name,d in zip(cases+['Four-case mean'],[*delta, delta.mean(0)])])
table(['Terminal four-case score',*norms],[[name,*[f'{v:.2f} ± {s:.2f}' for v,s in zip(d.mean(0),d.std(0,ddof=1))]]
                        for name,d in [('Combined + Peak',peak.mean(0)),('Presence',presence.mean(0))]])""")
md("""### Reading the apparent layer in smooth flow
The graph compares five-seed means and sample SD bands. The following numeric example describes seed 1009. P3 has a broad weak peak (0.67, width 0.793). Combined + Peak has a narrow peak (4.04, width 0.094), as does Presence (3.02, width 0.112). Neither peak reaches the height criterion of 10. A correct negative event label therefore permits a visible ripple; the hot gradient map also responds to expansion and wall shear.""")
code("""profile_plot(paired_data,True);plt.show()""")
md("""## Conclusions by measurement

**L² — bulk velocity.** Four-case means were 17.90% (Combined + Peak) and 17.55% (Presence). A conspicuous two-layer improvement for Combined + Peak in seed 1009 (15.03% versus 24.94%) shrinks to a case mean of 18.61% versus 18.49% over all five seeds.

**H¹ — velocity and gradients.** The means were 66.37% and 59.89%. The largest case-mean gain from Presence was in smooth flow, where the full error fell from 91.28% to 72.98%.

**H¹ seminorm — gradient fidelity.** The means were 70.75% and 63.50%. Presence gave lower four-case average gradient error for every seed. Small position or width errors can displace an entire compression peak even when both gradient maps show a front at similar coordinates.

**Sampled L∞ — worst-point velocity.** The means were 62.47% and 61.44%, with paired difference +1.03 ± 13.96 percentage points. Combined + Peak lowered the two-layer case mean from 94.86% to 87.27%, while Presence reduced the smooth-case mean from 42.38% to 32.66%. Spatial error panels use interior midpoints; reported maximum norms include boundary samples.

**First detection.** Presence matched 19 of 20 common-grid onsets and Combined + Peak matched 12. These event counts and the field-error rankings answer different questions. The experiment supports bulk-flow approximation and event screening for these four forces. Local slopes and worst-point velocities remain substantially less accurate. A proposed next test is to add off-centre velocity cuts at fixed budget and report paired changes on the same seeds, especially for the horizontal layer away from y = 0. This comparison has yet to be run.""")
doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
NotebookClient(doc,timeout=120,kernel_name='numerical-pde-ii',resources={'metadata':{'path':str(D)}}).execute()
assert all(c.execution_count is not None and all(o.output_type!='error' for o in c.outputs) for c in doc.cells if c.cell_type=='code')
nb.validate(doc)
nb.write(doc,D/'channel-viscous-layer-results.ipynb')

