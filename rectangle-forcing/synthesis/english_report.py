from research_narrative import paper_stage, diagnostic_plot
from paper import D,N,B,C,L,read,vals,pm,head,np,csv
from english_figures import cases,seeds,make
make()
out=[];add=out.append
def section(t):add(r'\clearpage\section{'+t+'}')
def sub(t):add(r'\clearpage\subsection{'+t+'}')
def label(t):add(r'\label{'+t+'}')
def fig(file,caption,w='1'):
    add(r'\begin{center}\includegraphics[width='+w+r'\linewidth]{'+file+r'}\end{center}\refstepcounter{figure}\noindent{\small\textbf{Figure \thefigure.} '+caption+r'\par}')
def details(*keys):add(r'\par\smallskip\noindent\textit{Numerical detail:} '+', '.join(t+r' (p.~\pageref{'+k+'})' for k,t in keys)+'.')
def tab(h,rows,caption,size=r'\small'):
    add(r'\refstepcounter{table}\noindent\textbf{Table \thetable.} '+caption+r'\par\begin{center}{'+size+r'\begin{tabular}{@{}l'+'r'*(len(h)-1)+r'@{}}\toprule '+' & '.join(h)+r'\\\midrule')
    for r in rows:add(' & '.join(map(str,r))+r'\\')
    add(r'\bottomrule\end{tabular}}\end{center}')
methods=dict(zip(['base','refined','more_tests','more_quad','first400','all400','local_first400','position_first400','local_all400','position_all400','combined_all400','width_all400','compression_all400','widthpeak_all400'],['Initial model','Joint refinement','More test functions','More quadrature points','400 first, then 40','400 at every step','Local CN, 400 first','Location, 400 first','Local CN, all 400','Location, all 400','Combined','Combined plus width','Combined plus peak','Combined plus width and peak']))
add(r'''\documentclass[11pt,a4paper,oneside]{amsart}
\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,amssymb,graphicx,booktabs,geometry,xcolor,listings,hyperref}
\geometry{left=22mm,right=22mm,top=22mm,bottom=24mm}
\hypersetup{colorlinks=true,linkcolor=blue!45!black,pdftitle={Conditional prediction of forcing-induced viscous layers}}
\setlength{\parskip}{4pt}\raggedbottom
\title[Conditional prediction of viscous layers]{Can a conditional CN--VAE--VPINN predict\\ forcing-induced viscous layers?}
\date{December 7, 2026}
\begin{document}
\begin{abstract}
Four held-out forcings generate smooth flow or viscous compression in one or both velocity components of a two-dimensional Burgers channel. We compare free conditional rollouts against a cubic finite element reference. Across sixteen loss combinations freshly fitted at five seeds, local weak residuals, peak location, and vertical peak height together give the smallest four-case mean final errors in all four field norms. A separate model learns component-wise layer presence, with location and peak supervision on positive examples. It recovers 19 of 20 first detections on the common output grid, with one late detection and no spurious events. Final relative vector errors nevertheless reach 17.55\% in velocity, 63.50\% in the gradient seminorm and 61.44\% in the sampled maximum norm. Cross-sections and spatial error maps distinguish excessive steepening in smooth flow, off-centre velocity errors, and displacement of an accurately detected layer.
\end{abstract}\maketitle
\section{Introduction: what counts as predicting a viscous layer?}
A solver that responds to a new body force must recover both the bulk flow and the narrow transition through which velocity changes rapidly. These demands can disagree. A small front displacement changes the velocity substantially at a few locations, while the spatially integrated error can remain modest. We test three claims separately: prediction of the two-component velocity, first detection of compression on a specified cut, and recovery of the geometry of that compression.
\subsection{A channel with four held-out forcing regimes}
We solve the forced viscous vector Burgers system for horizontal and vertical velocities $U=(u,v)$:
\[
 U_t+(U\cdot\nabla)U-\nu\Delta U=F_{a,b},\quad
 \nu=0.035,\quad (x,y)\in[0,4]\times[-1,1],\quad 0\le t\le1.5.
\]
Initially $U=(0.6(1-y^2),0)$. Both components vanish on the horizontal walls. At the left inlet $u=0.6(1-y^2)$ and $\partial_xv=0$; at the open right outlet $\partial_xu=\partial_xv=0$. A shock here is a steep, continuous viscous compression layer. With $s=\pi x/4$, the forcing is
\begin{align*}
 F_u&=0.042+\chi(x)a(1-y^2)(\cos s-\cos 3s),\\
 F_v&=-\chi(x)b(0.75+0.25\sin^2s)\sin(\pi y).
\end{align*}
The taper $\chi=z^3(10-15z+6z^2)$ uses $z=\min(1,\max(0,(\min(x,4-x)-0.35)/0.55))$. The four held-out pairs $(a,b)$ are $(0.15,0.15)$ (smooth), $(1.25,0.15)$ ($u$ only), $(0.15,2.20)$ ($v$ only), and $(2.50,2.20)$ (both). Names identify the velocity component developing the layer. Both velocity components are predicted in every case.

We ask whether the solver predicts the correct component, the onset and shape of its layer, and the entire velocity field. All comparisons use seeds 1009, 1013, 1019, 1021 and 1031. Within each seed the same conditional model predicts all four forcings. Four-case results average cases within seed before reporting the mean and sample standard deviation (SD) across seeds.''')
add(r'\textit{Reading the experiment.} The training objective is developed on pp.~\pageref{trainstart}--\pageref{costpage}. The twelve controls and free-rollout budget test follow on pp.~\pageref{questionsbegin}--\pageref{budgettext}. Spatial losses begin on p.~\pageref{spacestart}, the event comparison on p.~\pageref{eventpage}, and the conclusions on p.~\pageref{verdict}.')
details(('seed','individual outcomes'),('mesh','reference resolution'))
section('Methods: reference solution, conditional training and evaluation')
add('The comparison requires a resolved reference, a precise definition of onset and a clear account of the information supplied during training. We specify the reference and scoring rules first, then trace a forcing from its sensors to the step objective in the implementation.')
add(r'''The P3 finite element method (FEM) uses piecewise cubic polynomials on triangles. Each cell of the $128\times64$ reference grid is divided into triangles. Spacing is concentrated near the channel centre in $x$ and near the walls and centre in $y$. Diffusion uses Crank--Nicolson (CN), advection uses two-step explicit extrapolation, and the reference uses 960 time steps. The $96\times48$, 480-step solution differed by at most $0.0027\%$ in final relative vector $L^2$ from the reference. For the vertical layer the gradient discrepancy on the $64\times32$ grid fell from $1.581\%$ to $0.274\%$ when only the vertical spacing was graded. Independent finite differences gave final field discrepancies of $0.0062$--$0.1412\%$. These are numerical agreement checks.

A variational autoencoder (VAE) learns two forcing coordinates from 130 sensor readings and 256 random forcings per seed. A variational physics-informed neural network (VPINN) uses the forcing code and spatial coordinates to predict velocity. Its three hidden layers of width 32 use the hyperbolic tangent. Velocity training uses nine pairs in $\{0.08,1.30,2.75\}\times\{0.08,1.15,2.45\}$. The four test pairs were excluded. Each free CN step starts from the previous prediction. P3 data for held-out forcings enter only at evaluation.

For test function $\phi$ let $A(U,\phi)=((U\cdot\nabla)U,\phi)+\nu(\nabla U,\nabla\phi)$ with spatial integral inner products. Training reduces the weak residual
\[
 ((U_n-U_{n-1})/\Delta t,\phi)+\tfrac12[A(U_n,\phi)+A(U_{n-1},\phi)]-(F,\phi).
\]
The initial model uses $14\times10$ tests per component, $30\times22$ Gauss quadrature points and 12 time steps. Adam (adaptive moment estimation) precedes L-BFGS (limited-memory Broyden--Fletcher--Goldfarb--Shanno optimization). Iteration counts 40 and 400 denote caps per step; early termination is possible.

For $e=U_{\rm pred}-U_{\rm P3}$, $L^2$ measures integrated velocity error, the $H^1$ seminorm is $\|\nabla e\|_2$, and the full $H^1$ norm is $(\|e\|_2^2+\|\nabla e\|_2^2)^{1/2}$. Sampled $L^\infty$ measures the largest pointwise Euclidean error. Relative errors divide by the corresponding P3 norm at the same time. Integrals use $192\times96$ midpoint samples; maxima also include boundary samples. Derivatives use automatic differentiation and element polynomials. The initial $v$ relative error is undefined because its reference norm is zero.

For $u$ we measure $-\partial_xu$ on $y=0$, $0.45\le x\le3.55$; for $v$ we measure $-\partial_yv$ on $x=2$, $|y|\le0.95$. Peak compression is the maximum of the corresponding profile, and its location is the maximizing coordinate. Full width at half maximum (FWHM) spans the connected peak at half height. A peak of at least 10 and width of at most 0.15 define detection. Mean absolute error (MAE) averages unsigned discrepancies. P3 and network output intervals are 0.0625 and 0.125, respectively.''')
details(('mesh','reference differences'),('normbase0','absolute and relative field errors begin'))
paper_stage('training',add)
label('trainstart')
add(r'''\par\textbf{Boundary conditions in the training loss.} The output formula enforces the prescribed velocity and derivative traces for every set of network weights. Consequently the VPINN objective has no separately weighted boundary penalty. On $y=\pm1$ the factor $1-y^2$ gives $u=v=0$. At $x=0$ the sine factor gives $u=0.6(1-y^2)$, and the derivative of the cosine input vanishes, giving $v_x=0$. At $x=4$ both the sine factor and cosine input have zero derivative, giving $u_x=v_x=0$. These constraints leave the wall-normal slope of the horizontal velocity free. For instance, if $N_u$ denotes the first raw network output, then
\[
 \partial_y u_\theta(x,1)=-2\big[0.6+\sin(\pi x/8)N_u(\cos(\pi x/4),1,z)\big].
\]
The checkpoint test on p.~\pageref{wallcheck} checks the prescribed traces and compares this learned slope with P3.''')
details(('implementation','training excerpts'),('qdata','encoder diagnostics'))
paper_stage('cost',add)
label('costpage')
details(('budget','optimization and error'),('implementation','weak residual terms'))
section('Twelve diagnostic experiments: which changes earned a follow-up?')
label('questionsbegin')
add('The original study tested the forcing representation, numerical solver, and information available to the predictor. Field error below is relative vector $L^2$. A percentage point (pp) is the difference between two percentages.')
from research_narrative import questions
def show_diagnostic(group,caption):
    from matplotlib import pyplot as plt
    chart=diagnostic_plot(read(N/'questions_summary.csv'),group)
    filename='en_diagnostic_'+group+'.pdf'
    chart.savefig(D/filename,bbox_inches='tight')
    plt.close(chart)
    add(r'\begin{center}\includegraphics[width=0.88\linewidth]{'+filename+r'}\end{center}\noindent{\small '+caption+r'\par}')

add(r'\subsection{Q1--Q6. Representation, numerical resolution and optimization}')
for j,(q,a) in enumerate(questions,1):
    if j==7:
        show_diagnostic('resources',r'\textbf{Q5. Numerical resources.} Dots show five-seed means and bars one sample SD. Read each row against the initial setting. Restricting the optimizer gives the largest error here. Changing the tests, quadrature and cap together gives the smallest; the joint row cannot identify their individual contributions.')
        add(r'Two coordinates matter because the force has two independently variable amplitudes. Recovering the second coordinate restores the baseline; it does not improve on it. The largest improvement over the two-coordinate baseline in this group came from the joint numerical refinement, 42.04 to 27.93\%. This bundled change leaves open which numerical resource to increase.')
        details(('qdata','five-seed controls for Q1--Q6'))
        sub('Q7--Q12. Generalization, history and the cost of prediction')
    add(r'\noindent\textbf{'+str(j)+'. '+q+'} '+a+r'\par')
show_diagnostic('auxiliary',r'\textbf{Q10 and Q11. Diagnostic controls.} Each panel compares two means on its own auxiliary forcing setup with one seed SD on either side. A P3 reset changes the history available at prediction time. Specialization changes the class of forcings served by one model. Only within-panel differences have the intended controlled interpretation.')
add(r'''The 16.89 pp improvement in Q10 is evidence that earlier state errors can propagate. It uses a reference reset on an auxiliary trajectory, so its magnitude cannot be transferred to the four free rollouts. Q11 likewise changes the deployment problem by specializing to one force. The original conditional solve took $11.80\pm0.95$ seconds on the recorded setup; forward evaluation was about 7 ms. Low latency did not yield a single run below the 10\% terminal error target. Q7 and Q12 offered little reason to change the forcing coordinates or time mixing first. We therefore fixed two latent coordinates and isolated the CN optimization budget.''')
details(('qdata','questions 1--6'),('qend','questions 7--12'))
section('First-step error and the free-rollout optimization budget')
label('budgettext')
add(r'The initial four-case terminal $L^2$ error was 42.04\%. To distinguish a poor single step from a held-out forcing penalty, compare training and test errors from the same known initial state. Then vary the L-BFGS cap and let the network carry its own history to the final output.')
fig('en_budget.pdf',r'Left: relative vector $L^2$ error, averaged across four forcings within seed. Shading spans one seed SD. Both 400-first curves start at the same error; the later gap isolates the gain from spending more iterations after the first step. Right: final vector errors in four norms at cap 400. Symbols are four-case means and bars span one sample SD across five matched seeds. Global, +Local, +Location and +Combined use zero, one or both additions to the global residual. Width, Peak and Both extend Combined. Presence is a separate model that supervises both components at every step for presence and only on P3-positive examples for location and height.')
add(r'''First-step field errors were $17.01\pm2.24\%$ on training forcings and $15.69\pm2.08\%$ on held-out forcings. The solve was already inaccurate before a long trajectory or a sharp layer developed. Increasing first-step optimization in the diagnostic reduced the means to $6.90\%$ and $6.54\%$. In free rollouts, raising only the first cap reduced final error from $42.04\%$ to $35.71\%$; cap 400 throughout reduced it to $25.08\%$.

Translating a P3 horizontal layer while preserving boundary values tested phase sensitivity. Training quadrature favoured a final displacement of $+0.035$; refined quadrature placed the minimum at the reference position. The measured network lag had the opposite sign. Quadrature bias alone could not explain it.

Increasing only the global test space gave $42.65\pm3.73\%$ final velocity error; increasing only quadrature gave $37.19\pm1.82\%$. The all-step optimization gain was larger, but its final gradient error was still $86.10\%$. Which parts of the field can retain a large error under these global tests?''')
details(('budget','free-rollout optimization controls and final norms'),('implementation','loss implementation'))
section('Targeted spatial losses and their consequences')
label('spacestart')
add('We now hold the all-step cap at 400 and change what training measures in space. First test phase, then the shape around the compression peak. The subsequent four-case comparison asks whether these local gains extend to the whole velocity field.')
# Start the first subsection on this section's opening page.
paper_stage('spatial',lambda line: add(line.removeprefix(r'\clearpage') if line.startswith(r'\clearpage\subsection') else line))
details(('budget','four norms'),('active','post-onset position errors'))
paper_stage('shape',add)
details(('shapehistory','shape through time'),('cross','crossed objectives'))
sub('Did Combined plus Peak predict each held-out case?')
fig('en_rollout.pdf',r'Each colour is one free rollout with peak supervision added to the combined loss. The dashed curve is the original model averaged over the same five seeds. All panels use identical axes. The improvement persists late in each case, but the smooth panel retains field error and the two-layer panel shows appreciable seed spread. The classifications below are scored independently of velocity error.')
add(r'''\textbf{Smooth.} None of the five seeds produced a spurious layer in either component. Final field error was $19.08\pm1.92\%$. Correct absence did not establish accurate smooth derivatives.

\textbf{Horizontal only.} All five detected $u$ alone. Mean final error was the smallest of the four cases, $14.54\pm2.80\%$. P3 first crossed the threshold at 0.9375 (1.0 on network output times); model detections ranged from 0.75 to 1.125.

\textbf{Vertical only.} All five detected $v$ alone at the P3 time 0.75. Final error was $19.36\pm1.69\%$. Peak compression remained too high: $45.86\pm2.31$ versus 36.88.

\textbf{Both layers.} All five detected both, with final error $18.61\pm5.22\%$. Every seed detected $v$ at 0.75 correctly, but every seed detected $u$ at 0.75 versus the P3 time 0.625. Correct presence hid a consistent one-step delay.''')
details(('seed','all 20 case--seed outcomes'),('normcompression_all4000','time-resolved component norms for the peak model begin'))
sub('What did the velocity score conceal?')
fig('en_seeds.pdf',r'Final relative errors for the peak-supervised model. Each dot is one seed; black horizontal ticks give the five-seed mean. Within each norm dots run left to right in seed order. An error of 100\% means the error norm equals the corresponding reference norm. Panels share a scale but percentages use case-specific denominators.')
add(r'''Mean smooth-case gradient error was $104.42\%$ even though all seeds correctly classified the flow. In the two-layer case, seed 1021 had $25.7\%$ field error and approximately $141\%$ maximum-norm error. A model can identify both layers yet retain a large local velocity error. The global norms alone cannot locate that error.

Across the four forcings, the original $L^2$, $H^1$, $H^1$ seminorm and $L^\infty$ errors were 42.04, 90.43, 95.51 and 94.38\%. Local CN, location and peak supervision reduced them to 17.90, 66.37, 70.75 and 62.47\%. Velocity error improved more in relative terms than gradient error. Differences between five-seed means are descriptive.''')
details(('seed','individual values'),('budget','four-norm means and SDs'))
sub('Layer shape, velocity jump, and phase')
fig('en_shape_field.pdf',r'Left: vertical-only peak compression through time for the four shape conditions on Combined. Shading spans one seed SD; the dashed curve is P3. Right: the eight losses in Section 4, evaluated at $t=1.5$ for each held-out forcing. Numbers are mean relative vector $L^2$ errors in percent over five seeds. Read down a column to compare losses on the same forcing. The final three rows add shape terms to Combined. Width, peak, velocity drop and location histories for both layer-forming directions appear on p.~\pageref{shapehistory}.')
add(r'''The jump $\Delta v=v(2,-0.15)-v(2,0.15)$ integrates $-\partial_yv$ over that interval. Peak height and half-height width leave the shoulders and tails free. In the vertical-only case the baseline jump was 3.141 (P3 3.142), even with peak compression 74.21 (P3 36.88). Supervising both width and peak brought compression to 43.46 but raised the jump to 3.506. In the two-layer case, post-formation peak MAE fell from 14.00 to 1.29 with joint correction.''')
details(('shape','final shape and position'),('active','post-formation errors and detection'))
from english_update import results_sections
results_sections(add, section, sub, fig, details)
