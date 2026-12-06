"""Shared channel diagram and observation protocol for the viscous-layer study."""
from pathlib import Path
import base64
import io
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).resolve().parent

def channel_figure():
    fig = plt.figure(figsize=(9, 2.85), layout="constrained")
    ax, key = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.45, 1]})
    x, y = np.meshgrid(np.linspace(.1, 3.9, 13), np.linspace(-.88, .88, 5))
    blue, rust, grey = "#106981", "#bd5719", "#65737d"
    ax.scatter(x, y, s=13, color="#aab6bb", zorder=2)
    ax.plot([.45, 3.55], [0, 0], color=blue, linewidth=2.8)
    ax.plot([2, 2], [-.95, .95], color=rust, linestyle="--", linewidth=2.5)
    for edge in (-1, 1):
        ax.plot([0, 4], [edge, edge], color="#273e4b", lw=2)
    for wall in (0, 4):
        ax.plot([wall, wall], [-1, 1], ":", color=grey)
    for h in (-.5, 0, .5):
        ax.annotate("", (.02, h), (-.37*(1-h*h), h),
                    arrowprops={"arrowstyle": "->", "color": blue, "lw": 1.4})
    ax.text(.02, 1.09, "Inlet", ha="left", fontsize=10)
    ax.text(2, 1.09, "No-slip wall", ha="center", fontsize=10)
    ax.text(3.99, 1.09, "Open outlet", ha="right", fontsize=10)
    ax.set(xlim=(-.4, 4.08), ylim=(-1.14, 1.37), xlabel="x", ylabel="y",
           xticks=[0, 1, 2, 3, 4], yticks=[-1, 0, 1], aspect="equal")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    key.set(xlim=(0,1), ylim=(0,1));key.axis("off")
    for yy, title, detail, color, style in [
        (.78,"Forcing sensors","65 sites, two force components",grey,"dots"),
        (.5,"Horizontal velocity cut",r"$g_u=-\partial_xu(x,0)$",blue,"-"),
        (.22,"Vertical velocity cut",r"$g_v=-\partial_yv(2,y)$",rust,"--")]:
        if style=="dots":
            key.scatter([.04,.08,.12],[yy]*3,color="#aab6bb",s=15)
        else:
            key.plot([.025,.14],[yy,yy],color=color,ls=style,lw=2.5)
        key.text(.19,yy,title,va="center",weight="bold",fontsize=11,color="#273e4b")
        key.text(.19,yy-.1,detail,va="center",fontsize=10)
    return fig

def render_diagram():
    fig=channel_figure()
    try:
        fig.savefig(D/"en_observation_channel.pdf",bbox_inches="tight",pad_inches=.025)
        stream=io.BytesIO()
        fig.savefig(stream,format="png",dpi=155,bbox_inches="tight",pad_inches=.025)
        return stream.getvalue()
    finally:
        plt.close(fig)

physical = r"""\textbf{Why this channel forms a useful test.}
At $a=b=0$, the initial profile is an exact steady solution: its advection vanishes and $-\nu\,\partial_{yy}u_0=0.042$ balances the constant force. The taper turns off the variable forcing near both ends. In the interior, $a$ drives opposing horizontal velocities near the centre and the $b$ term pushes fluid toward $y=0$ from either side. The common transport velocity $(u,v)$ couples the two Burgers equations. Varying the two amplitudes can change which component steepens. Positive viscosity smooths the transition; ``shock'' denotes a resolved viscous layer in this study. This model has no pressure equation or incompressibility constraint."""

diagram = r"""\begin{center}\includegraphics[width=.88\linewidth]{en_observation_channel.pdf}\end{center}
\noindent{\small\textbf{Observation geometry.} The grey sites sample the input force. The horizontal and vertical cuts pass through the forced interior and measure velocity convergence along each forcing direction. The smooth case tests false alarms, the two single-layer cases test component specificity, and the dual-layer case tests simultaneous recovery. Field errors also include points off both cuts.\par}"""

protocol = r"""\par\textbf{What would count as a successful prediction?}
At each of the twelve common output times, compare the network and held-out P3 fields under the same force. First identify the earliest output with two half-height crossings, $h\ge10$ and $w\le0.15$ on each component's cut. A missed or spurious event matters even if the bulk velocity error is small. Next compare the peak coordinate, connected width, maximum directional compression and velocity drop. For $u$, measure the drop from $c_*(t)-0.15$ to $c_*(t)+0.15$ on $y=0$, with $c_*$ the P3 peak coordinate; for $v$, compare $v(2,-0.15)-v(2,0.15)$. Common endpoints test how much velocity changes across the same segment. Finally compare the four relative norms for $u,v,U$ over the channel. A narrow displaced front can have the right jump and onset yet large gradient and pointwise errors. The study's $10\%$ terminal target applies to vector $L^2$. These cuts give an operational onset at the sampled times; a layer elsewhere in the channel can escape them."""

def notebook_intro(png):
    import nbformat as nb
    cell=nb.v4.new_markdown_cell(r"""## What system are we observing?

**Physical experiment.** A steady, spatially varying body force acts on a smooth flow in the rectangular channel $[0,4]\times[-1,1]$. We solve the two-dimensional viscous vector Burgers system $U_t+(U\cdot\nabla)U-\nu\Delta U=F_{a,b}$ with $\nu=0.035$. The initial field is $U_0=(0.6(1-y^2),0)$. Both walls are no-slip. The left boundary maintains the initial horizontal profile and $\partial_xv=0$; the open right boundary imposes $\partial_xu=\partial_xv=0$. With $a=b=0$ the constant horizontal force $0.042$ exactly balances viscous drag. Increasing $a$ drives horizontal convergence near the middle; $b$ drives vertical convergence toward $y=0$. The variable forcing tapers to zero near the ends. Both components share the transport velocity. There is no pressure or divergence constraint. Here a shock is a steep continuous viscous layer.

**What is given to the predictor?** At 65 sites we sample both components of the **force**, obtaining 130 inputs. A variational autoencoder trained on 256 random forces per seed provides two fixed latent coordinates. Nine training forces determine a sequence of twelve conditional VPINN fields by minimizing weak Crank–Nicolson residuals (plus the chosen auxiliary loss). For a new force, the frozen encoder and saved step networks return $u(x,y,t_n)$ and $v(x,y,t_n)$. The independently computed held-out P3 velocity enters only when scoring. The smooth case tests false alarms, the two single-layer cases test whether compression is assigned to the correct component, and the dual-layer case tests simultaneous recovery. We compare the same five seeds for four withheld $(a,b)$ pairs: smooth $(0.15,0.15)$, $u$ only $(1.25,0.15)$, $v$ only $(0.15,2.20)$ and both $(2.50,2.20)$.

![Channel, force sensors and two velocity diagnostic cuts](attachment:channel.png)

**How do we tell whether a shock-forming solution is accurate?**

| Measurement | Where and how | What it tests |
|---|---|---|
| Presence and first detection | On $y=0$, $0.45\le x\le3.55$ measure $-\partial_xu$; on $x=2$, $-0.95\le y\le0.95$ measure $-\partial_yv$. Require peak $h\ge10$, both half-height crossings and full width $w\le0.15$. Use the first qualifying output, spaced by $0.125$ until $t=1.5$. | Correct component and time, including false alarms in smooth flow. This is a cut-based, sampled event. |
| Layer geometry and strength | Compare peak coordinate, connected half-height width, peak compression and velocity drop at the same endpoints. For $u$ use $x=c_{\rm P3}(t)\pm0.15$ on $y=0$; for $v$ use $y=\pm0.15$ on $x=2$. | Detects a shifted, excessively narrow or overly steep layer even when onset agrees. |
| Full fields $u,v,U$ | At each time compare relative $L^2$, $H^1$, $H^1$ seminorm and sampled $L^\infty$ with P3. Each denominator is the matching P3 norm. The initial $v$ norm is zero, so we start relative scores at the first positive time. | Checks bulk velocity, velocity and gradients, gradients alone and the worst sampled velocity error, including off-cut discrepancies. The terminal 10% target concerns vector $L^2$. |
""",id="channel-observation-design")
    cell.attachments={"channel.png":{"image/png":base64.b64encode(png).decode()}}
    return cell
