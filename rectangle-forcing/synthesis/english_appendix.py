from english_report import *
add(r'\appendix')
from loss_listings import implementation
implementation(add,section,label)
section('Reference resolution');label('mesh')
add(r'The following appendices give the values underlying the figures. After the compact diagnostic tables, the field register gives each component and the vector at all twelve output times.')
rows=[]
for i,k,*v in csv.reader((D/'mesh.csv').open()):
    rows.append([cases[int(i)],k.replace('_480_uniform_y','/480 uniform').replace('_','/'),*[f'{float(x):.5f}' for x in v]])
tab(['Case','Grid/steps',*head],rows,r'Final vector differences (\%) relative to P3 on the $128\times64$, 960-step reference. Grid denotes the horizontal cell count; vertical count is half as large. Only the uniform rows use uniform vertical spacing. Changing 480 to 960 at fixed grid isolates temporal refinement, whereas the 96/480 comparison changes both space and time.',r'\footnotesize')
add(r'''\subsection*{Boundary traces and wall-slope accuracy}\label{wallcheck}
We checked the saved Combined plus Peak and Presence fields for four held-out forcings, five seeds and all twelve nonzero output times (480 fields). We sampled 192 horizontal midpoints per wall and 129 equally spaced points per inlet or outlet, including the corners. Across both models, the maximum absolute wall velocity and inlet $|v_x|$ were zero. The maximum inlet discrepancy in $u$ was $4.77\times10^{-8}$. At the outlet the maxima of $|u_x|$ and $|v_x|$ were $6.03\times10^{-7}$ and $7.12\times10^{-7}$, respectively, in single-precision evaluation.

For $e=U_\theta-U_{\rm P3}$ and the union $\Gamma_w$ of both horizontal walls, we computed two percentages per seed at $t=1.5$:
\[
 E_w=100\,\frac{\|\partial_y e_u\|_{L^2(\Gamma_w)}}{\|\partial_y u_{\rm P3}\|_{L^2(\Gamma_w)}},
 \qquad
 S_w=100\,\frac{\sum_{|y|\ge0.9}\|\nabla e\|_F^2}{\sum_{\Omega}\|\nabla e\|_F^2}.
\]
The wall norm uses the two sets of 192 midpoints and the element-interior P3 derivative at the wall. The area sums use the common $192\times96$ midpoint grid; the strips contain $10.42\%$ of its points.
\begin{center}\small
\begin{tabular}{@{}lrrrr@{}}\toprule
 & \multicolumn{2}{c}{Wall slope $E_w$ (\%)} & \multicolumn{2}{c}{Strip share $S_w$ (\%)}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Forcing & Combined + Peak & Presence & Combined + Peak & Presence\\\midrule
Smooth & $37.16\pm7.58$ & $36.32\pm6.23$ & $3.72\pm2.06$ & $8.32\pm5.93$\\
Horizontal layer & $24.79\pm7.17$ & $29.87\pm7.45$ & $1.07\pm0.35$ & $1.82\pm0.82$\\
Vertical layer & $56.03\pm20.35$ & $41.97\pm8.10$ & $0.69\pm0.31$ & $0.65\pm0.19$\\
Both layers & $31.47\pm2.20$ & $36.03\pm6.51$ & $0.55\pm0.26$ & $0.66\pm0.16$\\
\bottomrule\end{tabular}
\end{center}
Each entry is a five-seed mean $\pm$ sample SD. With both layers present, the wall-slope discrepancy exceeded $30\%$ for each model while the sampled wall strips accounted for less than $1\%$ of the total squared gradient discrepancy on average.''')
qsource=read(N/'questions_summary.csv')
def score(tag,metric,factor):
    r=next(r for r in qsource if r['tag']==tag and r['metric']==metric)
    return f"{factor*float(r['value_mean']):.2f}"+r'$\pm$'+f"{factor*float(r['value_sd']):.2f}"
from research_narrative import spec,short
for first,last,key in [(1,6,'qdata'),(7,12,'qend')]:
    section('Question diagnostics '+str(first)+'--'+str(last));label(key)
    rows=[]
    for j,desc,ts,metrics in spec:
        if first<=j<=last:
            for k,metric in enumerate(metrics):
                rows.append([str(j) if k==0 else '',desc if k==0 else '',short[metric],' / '.join(score(tag,metric,1000 if metric=='latency' else 1 if metric.endswith('seconds') else 100) for tag in ts)])
    tab(['Q','Settings in value order','Measure','Mean and SD'],rows,r'Five-seed diagnostic results. Slash-separated values follow the settings from left to right. Errors, KL shares and scatter are percentages; runtimes use the units shown. An auxiliary field uses its own forcing or model and has a different comparison population.',r'\scriptsize')
section('Optimization budgets and loss comparisons');label('budget')
rr=read(B/'four_case_mean.csv');rows=[]
for tag,name in [('all40','40 throughout'),('first400','400 first'),('all400','400 throughout'),('more_tests','More tests'),('more_quad','More quadrature')]:
    row=[name]
    for t in [.125,.5,1.,1.5]:
        r=next(r for r in rr if r['tag']==tag and float(r['t'])==t)
        row.append(f"{100*float(r['rel_L2_mean']):.2f}"+r'$\pm$'+f"{100*float(r['rel_L2_sd']):.2f}")
    rows.append(row)
tab(['Budget','$t=0.125$','0.5','1.0','1.5'],rows,r'Free-rollout relative velocity error (\%). Each seed contributes the mean over the four test forcings; the spread is across seeds. The first two 400-step-cap settings agree at the first step.')
rows=[]
for tag,name in methods.items():
    a=np.mean([vals(tag,i,1.5,'U')[:,0] for i in range(4)],axis=0)*100
    rows.append([name,*[pm(x,2) for x in a.T]])
tab(['Condition',*head],rows,r'Final vector relative errors (\%) under each training condition. Each column compares like norms. Combined denotes global and local CN residuals plus location supervision. All three shape variants build on Combined.',r'\footnotesize')
section('The five seeds in each case');label('seed')
events=read(C/'events.csv')
rows=[]
for i in range(4):
    v=100*vals('compression_all400',i,1.5,'U')[:,0]
    for j,s in enumerate(seeds):
        hits=[]
        for c in 'uv':
            x=float(next(r for r in events if r['method']=='compression' and int(r['case'])==i and int(r['seed'])==s and r['component']==c)['model_first'])
            hits.append(f'{x:.3f}' if np.isfinite(x) else '---')
        rows.append([cases[i] if j==0 else '',s,*[f'{a:.2f}' for a in v[j]],*hits])
tab(['Forcing','Seed',*head,'First $u$','First $v$'],rows,r'Peak-supervised model. Field columns are final relative vector errors (\%). The last two columns are first observed detection times through $t=1.5$; a dash means no detection. Reference onsets are absent for smooth flow, 0.9375 for horizontal-only, 0.75 for vertical-only, and 0.625/0.75 for the two-layer case.',r'\footnotesize')
section('Final layer profiles');label('shape')
refs=read(N/'p3_layers.csv');rows=[]
labs={'combined':'Combined','width':'Add width','compression':'Add peak','widthpeak':'Add both'}
for i,c in [(1,'u'),(2,'v'),(3,'u'),(3,'v')]:
    r=next(r for r in refs if int(r['case'])==i and r['component']==c and float(r['t'])==1.5)
    rows.append([cases[i],c,'P3',*[f"{float(r[k]):.4f}" for k in ['pos','width','peak']],'0'])
    for m,lab in labs.items():
        a=np.array([[float(t[k]) for k in ['position','width','compression']] for t in read(L/f'{m}_all400_case{i}_layers.csv') if t['component']==c and float(t['t'])==1.5])
        rows.append(['','',lab,*[pm(v,3) for v in a.T],pm(abs(a[:,0]-float(r['pos'])),4)])
tab(['Case','Comp.','Method','Position','FWHM','Peak','Location MAE'],rows,r'Final cut through each reference layer. The position is an $x$ coordinate for $u$ and a $y$ coordinate for $v$. The width and peak refer to the same connected profile. Summaries include the strongest peak even if it misses the detection threshold.',r'\scriptsize')
rows=[]
for i in [2,3]:
    for m,lab in labs.items():
        rr=[r for r in read(C/f'{m}_case{i}.csv') if float(r['t'])==1.5]
        rows.append([cases[i],lab,f"{float(rr[0]['p3_jump']):.4f}",pm([float(r['jump']) for r in rr],3)])
tab(['Case','Method','P3 jump','Model jump'],rows,r'Final fixed-interval velocity change across the vertical layer. This integral quantity was not directly supervised.',r'\footnotesize')
section('Layer-shape histories');label('shapehistory')
fig('../layer_loss_study/compression/time_curves.png',r'In rows 1--3 the left column is the vertical-only case and the right is the two-layer case. In row 4 the left column switches to horizontal-only. Dashed denotes P3 or zero location error. Grey is combined before shape correction, green adds width, orange adds peak, and purple adds both. Bands span one seed SD. Grey background ends at P3 detection. Read rows 1 and 2 together: the late baseline layer is too narrow and too high. Row 3 tracks velocity difference across a fixed interval. Row 4 shows unsigned horizontal-peak displacement.','0.81')
section('Post-formation accuracy and event counts');label('active')
rr=read(C/'paired_summary.csv');rows=[]
for i in [2,3]:
    for m,lab in labs.items():
        row=[cases[i],lab]
        for k in ['width','peak','jump']:
            a=next(r for r in rr if int(r['case'])==i and r['method']==m and r['period']=='active' and r['metric']==k)
            row.append(f"{float(a['mae_mean']):.4f}"+r'$\pm$'+f"{float(a['mae_sd']):.4f}")
        rows.append(row)
tab(['Case','Method','Width MAE','Peak MAE','Jump MAE'],rows,r'Within each seed we average absolute errors at the seven shared times when P3 detects a vertical layer. Entries summarize those five seed averages. This common selection avoids conditioning the score on a successful model detection.')
rows=[]
for m,lab in labs.items():
    a=[r for r in events if r['method']==m]
    rows.append([lab,*[str(sum(np.isfinite(float(r['model_first'])) for r in a if int(r['ref_ever'])==v))+'/20' for v in [1,0]]])
tab(['Method','True detections','False detections'],rows,r'Event counts through $t=1.5$. There are 20 component--seed instances with a P3 layer and 20 without. A detection at any saved time counts once. These counts do not test timing agreement.')
from layer_diagnostics import grid,rows as row_names,columns,study
section('Crossed losses and independent follow-up models');label('cross')
events=read(study/'detection_summary.csv')
events_by_tag={r['method']:r for r in events}
def aggregate_row(tag,name):
    r=events_by_tag[tag]
    a=100*np.mean([vals(tag,i,1.5,'U')[:,0] for i in range(4)],axis=0)
    return [name,*[pm(x,2) for x in a.T],*[r[k] for k in ['exact','early','late','FN','FP']]]
rows=[aggregate_row(tag,f'{row_names[i]} / {columns[j]}') for i,group in enumerate(grid) for j,tag in enumerate(group)]
rows.extend(aggregate_row(tag,name) for tag,name in [('profile_all400','Peak + profile'),('presence_all400','Presence')])
tab(['Training loss',*head,'Exact','Early','Late','Miss','False'],rows,r'Final vector relative errors (\%) and first-event outcomes. For error columns average the four cases within each seed, then report the five-seed mean and sample SD. Exact, early, late and missed sum to 20 P3-positive events. False counts first detections among 20 P3-negative instances. The last two conditions are separate from the sixteen-cell grid.',r'\setlength{\tabcolsep}{2.4pt}\scriptsize')
section('First presence-supervised detections');label('onsets')
events=[r for r in read(study/'first_events.csv') if r['method']=='presence_all400']
rows=[]
for i in range(4):
    for c in 'uv':
        a=sorted([r for r in events if r['case']==str(i) and r['component']==c],key=lambda r:int(r['seed']))
        rows.append([cases[i],c,a[0]['p3_fine'] or '---',a[0]['p3_common'] or '---',*[r['model_first'] or '---' for r in a]])
tab(['Forcing','Comp.','P3 fine','P3 common',*map(str,seeds)],rows,r'First sampled time satisfying both thresholds. P3 fine uses output spacing 0.0625. Exact timing in this report uses the common 0.125 spacing. A dash means the component never met the criterion through the last output.',r'\footnotesize')
section('Attribution of the terminal error');label('shares')
diag=read(study/'error_decomposition_time.csv')
individual=read(study/'error_decomposition_seeds.csv')
def pair(r,key,n):
    v=float(r[key+'_mean']);sd=float(r[key+'_sd'])
    if not np.isfinite(v):return '---'
    return f'{v:.{n}f}'+(r'$\pm$'+f'{sd:.{n}f}' if np.isfinite(sd) else '')
rows=[]
for i in range(4):
    r=next(r for r in diag if r['case']==str(i) and r['component']=='u' and r['t']=='1.5')
    rows.append([cases[i],*[pair(r,k,2) for k in ['vector_H1semi_rel_pct','vector_Linf_rel_pct','grad_share_pct','max_share_pct']]])
tab(['Case',r'Gradient (\%)',r'Maximum (\%)',r'$u$ gradient share (\%)',r'$u$ worst-point share (\%)'],rows,r'All entries summarize five seeds. Gradient and maximum columns give relative vector errors. The shares divide squared component error by squared vector error, integrated for the gradient or evaluated at the worst velocity point for the maximum.',r'\scriptsize')
rows=[]
for i in range(4):
    a=sorted([r for r in individual if r['case']==str(i) and r['component']=='u' and r['t']=='1.5'],key=lambda r:int(r['seed']))
    rows.append([cases[i],*[f"({float(r['max_x']):.2f}, {float(r['max_y']):.2f})" for r in a]])
tab(['Case',*map(str,seeds)],rows,r'Coordinates of the final sampled maximum vector velocity error for each seed. Coordinates are rounded after the maximizer is found.',r'\footnotesize')
for i in range(4):
    section('Transect measurements: '+cases[i]);label('profiles'+str(i))
    for c in 'uv':
        rows=[]
        for r in diag:
            if r['case']!=str(i) or r['component']!=c:continue
            row=[f"{float(r['t']):.3f}"]
            for k in ['position','width','compression','jump']:
                ref=float(r['p3_'+k])
                row.extend([f'{ref:.3f}' if np.isfinite(ref) else '---',pair(r,k,3)])
            rows.append(row)
        tab(['$t$','P3','Position','P3','Width','P3','Peak','P3','Drop'],rows,r'Component $'+c+r'$. Each P3 value precedes the corresponding presence-model mean and SD. Width uses finite half-height crossings only. A dash indicates an undefined measurement. Peaks below the detection threshold describe the smooth profile.',r'\setlength{\tabcolsep}{2.3pt}\scriptsize')
section('Field-error register');label('fieldindex')
alias={'all400':grid[0][0],'local_all400':grid[1][0],'position_all400':grid[2][0],'combined_all400':grid[3][0],'compression_all400':grid[3][1],'width_all400':grid[3][2],'widthpeak_all400':grid[3][3]}
for i,group in enumerate(grid):
    for j,tag in enumerate(group):
        if tag not in alias.values():methods[tag]=row_names[i]+' / '+columns[j]
methods.update(profile_all400='Combined plus peak and profile',presence_all400='Two-component presence')
add(r'''Each page corresponds to one method and one forcing. The left group reports relative errors in percent; the right group reports absolute errors. Entries give mean and sample SD over five seeds at each of the twelve nonzero output times, for both scalar components and the vector. For overlapping historic and crossed-loss conditions the entries use the fresh fit. Global / None is called 400 at every step. Local, Location and Combined without a shape modifier denote the None column. Each row of the index points to all four forcings.''')
tab(['Condition',*cases],[[name,*[r'\pageref{norm'+tag+str(i)+'}' for i in range(4)]] for tag,name in methods.items()],'Index to the detailed field errors. Read across a row to compare forcings under the same training method.',r'\footnotesize')
for tag,name in methods.items():
    for i in range(4):
        add(r'\clearpage\subsection{'+name+' / '+cases[i]+'}');label('norm'+tag+str(i))
        add(r'\refstepcounter{table}\noindent\textbf{Table \thetable.} '+name+', '+cases[i].lower()+r' forcing. Each cell is a five-seed mean $\pm$ SD. Relative errors divide by the matching P3 norm at the same time. The vector row combines both velocity components before taking the norm.')
        add(r'\begin{center}\setlength{\tabcolsep}{2.2pt}\fontsize{8}{12}\selectfont\begin{tabular}{@{}rlrrrrrrrr@{}}\toprule &&\multicolumn{4}{c}{Relative error (\%)}&\multicolumn{4}{c}{Absolute error}\\\cmidrule(lr){3-6}\cmidrule(lr){7-10}$t$ & Field & '+' & '.join(head+head)+r'\\\midrule')
        for j in range(1,13):
            for c in ['u','v','U']:
                a=vals(alias.get(tag,tag),i,j/8,c)
                add(' & '.join([f'{j/8:.3f}' if c=='u' else '','$'+c+'$',*[pm(v,1) for v in (a[:,0]*100).T],*[pm(v,3) for v in a[:,1].T]])+r'\\')
            if j<12:add(r'\addlinespace[3pt]')
        add(r'\bottomrule\end{tabular}\end{center}')
add(r'\end{document}')
(D/'channel-viscous-layer-report-en.tex').write_text('\n'.join(out),encoding='utf8')

