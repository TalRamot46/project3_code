"""edits of the united paper, 24 Dec 2026 evening; applied to the .tex with an exact-match check"""
import json,re
P='/home/claude/w/new_u/approach_to_self_similarity.tex'; s=open('/home/claude/w/docs/pof_2026-12-23/united_paper/approach_to_self_similarity.tex',encoding='utf8').read(); D=json.load(open('/home/claude/w/cross/final.json'))
def R(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a[:90]); s=s.replace(a,b)
# abstract
R(r"In all other cases the two ratios drift toward the self-similar limit, and similarity solutions give the ablation pressure on the way. A thin plasma can draw from the source only half of the flux that diffusion requires, and its pressure is up to $22$--$31\%$ too low. The shock remembers this stage, because lost momentum is never returned, and its error decays only as $t^{-0.55}$ to $t^{-0.63}$. Without an adjustable parameter, the theory reduces the error of the shock mass at 0.5~ns in six benchmarks from $3$--$20\%$ to at most $1.7\%$, except for one with $6\%$.",
  r"In all other cases the two ratios drift toward the self-similar limit, and similarity solutions give the ablation pressure on the way. A thin plasma can draw from the source only half of the flux that diffusion requires, and its pressure is up to $22$--$31\%$ too low. It depends mainly on the time divided by the equilibration time. The shock remembers this stage, and one ordinary differential equation for the shock mass contains the memory and the finite ablated mass. Without an adjustable parameter, the error of the shock mass at 0.5~ns in six benchmarks falls from $3$--$20\%$ to at most $0.8\%$, except for one with $6\%$.")
R(r"They run through the transition from a supersonic heat front to ablation, and the shock separates where the front has slowed to twice the sound speed and the compression is 2.",r"They include the transition from a supersonic heat front to ablation, where the shock separates when the front has slowed to twice the sound speed.")
R(r"It agrees to about $1\%$ with shock velocities measured in aluminum at a known hohlraum temperature, for which the self-similar solution is $6$--$7\%$ too fast, and it reproduces the measured ablation rate of beryllium.",r"The theory agrees to about $1\%$ with shock velocities measured in aluminum, for which the self-similar solution is $6$--$7\%$ too fast, and with the measured ablation rate of beryllium.")
R(r" Simulations confirm these solutions. They include"," They include")
# introduction
R(r"The result contains no adjustable parameter. We test it",r"""The starting point of the third item is known. Reference~\onlinecite{ramot2026generalized} derived it for the benchmarks: the lag of the shock is missing impulse, a slowly decaying error of the pressure is followed, and an early one is remembered. The size of the pressure error was taken there from simulations. Here we calculate it, and we treat the two ratios together.

The result contains no adjustable parameter. We test it""")
# IV E
R(r"\section{A finite ablated mass\label{sec:mass}}",r"""\subsection{One parameter for the deficit\label{subsec:teq}}
Reference~\onlinecite{ramot2026generalized} measures the distance from equilibrium by $t/t_{\rm eq}$, the time of the flow divided by the time in which matter and radiation equilibrate. It is evaluated in the equilibrium solution at $m=0.05m_f$ and is proportional to $\T^2$. The ratio $t/(t_{\rm eq}\T^2)$ is $0.60$ in gold, $0.69$ in copper, $1.09$ in aluminum, $0.43$ in beryllium and $0.79$ in lead. As a function of this parameter, the deficits of the materials nearly coincide after the maximum [Fig.~\ref{fig:teq}(a)]. At $t/t_{\rm eq}=1$, $2.5$ and $7$ the deficit is $17$--$19\%$, $11$--$12\%$ and $5\%$ in gold, copper, aluminum and lead, and $13\%$, $7\%$ and $3\%$ in beryllium.

The same calculation with two-temperature diffusion in place of transport gives the part of the deficit that is due to the equilibration alone. It is $12$--$14\%$ at $t/t_{\rm eq}=1$, $7$--$7.5\%$ at $2.5$, about $2\%$ at $7$ and less than $0.5\%$ above $20$ in gold, copper and aluminum. In Ref.~\onlinecite{ramot2026generalized} this quantity was read from pairs of simulations of the benchmarks, with one and with two temperatures. The calculated deficit agrees with these runs to $0.8$ percentage points at all times [Fig.~\ref{fig:teq}(b)]. The lag of the shock that follows from it with Eq.~\eqref{eq:ode} agrees to $0.5$ points for $t/t_{\rm eq}\geq4$ and to $0.9$ points before. At late times it is $(0.20$--$0.25)(t/t_{\rm eq})^{-2/3}$ in the uniform benchmarks and $(0.25$--$0.33)(t/t_{\rm eq})^{-2/3}$ in dense walls. The rule of Ref.~\onlinecite{ramot2026generalized}, with the fitted coefficient $0.25$, is thus explained.

\begin{figure*}[t]
\includegraphics[width=\textwidth]{fig_teq}
\caption{The deficit of the ablation pressure as a function of the equilibration parameter $t/t_{\rm eq}$ of Ref.~\onlinecite{ramot2026generalized}. (a) With transport, in five materials: theory (lines) and simulations of dense walls (symbols). (b) With two-temperature diffusion: theory for gold, copper and aluminum (solid) and the benchmark simulations (open symbols), and the lag of the shock that this deficit causes, from Eq.~\eqref{eq:ode} (dashed) and from the simulations (filled symbols). No parameter was adjusted.}
\label{fig:teq}
\end{figure*}

\section{A finite ablated mass\label{sec:mass}}""")
# VI
a=s.index("The shocked slab moves with a nearly uniform velocity, and its momentum is the impulse that it received."); b=s.index("The derivation assumes a uniform velocity in the slab, but the rate")
s=s[:a]+r"""\subsection{Impulse\label{subsec:impulse}}
The shocked slab moves with a nearly uniform velocity, and its momentum is the impulse that it received. In Ref.~\onlinecite{ramot2026generalized} this gives the lag of the shock as a double time integral of the pressure error. A relative change $\delta(t)$ of the driving pressure, whatever its origin, changes the shock mass by
\begin{align}
\frac{m_s}{m_s\eq}&=\left[1+A(t)\right]^{(1-\omega)/(2-\omega)},\label{eq:memory}\\
A(t)&=(1+\cp)(2+\cp)\int_0^1(1-z)\,z^{\cp}\,\delta(zt)\,\dd z.\nonumber
\end{align}
For $\delta\propto t^{-q}$ it follows that $A=K(q)\,\delta(t)$, with
\begin{equation}
K(q)=\frac{(1+\cp)(2+\cp)}{(1+\cp-q)(2+\cp-q)}.\label{eq:K}
\end{equation}
A change with $q<1+\cp$ is followed by the shock with this fixed amplification. One that decays faster is remembered: it leaves a constant deficit of momentum, and the shock mass approaches its limit as $t^{-(1+\cp)}$ whatever the cause.

"""+s[b:]
R(r"At a constant drive temperature in a uniform wall, the three rates of the problem depend",r"""\subsection{Order of the two corrections\label{subsec:order}}
At a constant drive temperature in a uniform wall, the three rates of the problem depend""")
R("To first order the two corrections multiply,",r"""In beryllium the approach is the slowest, because the plasma stays thin. At $1~\mu$s the depth is $9$ and $t/t_{\rm eq}=35$. The theory gives a lag of $2.4\%$ from the finite depth alone, and the simulations give $2.3\%$. With the ablated mass, the shock is still $4.6\%$ behind the patched solution.

\subsection{One equation for both corrections\label{subsec:ode}}
To first order the two corrections multiply,""")
R("The first term is the momentum of the matter between the surface and the front, which the patched solution assigns to the slab.",r"""The first term is the momentum of the matter between the surface and the front, which the patched solution assigns to the slab.

The product leaves out terms of order $\epsilon\,\ell$, and they are not small in aluminum. We isolated them with simulations at the solid density and at 100 times this density (Fig.~\ref{fig:comb}). For $\T\geq2$ the deficit of the ablation pressure at a given depth is the same in both to $1.5$ percentage points, and in aluminum it is slightly larger at the solid density. The lag is nevertheless smaller at the solid density, by a nearly constant fraction of its value: $19$--$22\%$ in aluminum, $9$--$14\%$ in copper and $12$--$20\%$ in gold. The missing term is therefore not a change of the ablation pressure. It is again an impulse that belongs to the early stage.

It follows from the motion of the front. The slab has the mass $m_s-m_f$, and the matter that the front swallows leaves it with the velocity $u$. With $u=2\dot m_s/[(r+2)\rho_0(m_s)]$ behind a strong shock, where $\rho_0(m_s)\propto m_s^{-\nu}$ is the initial density at the shock and $\nu=\omega/(1-\omega)$, the balance of momentum is
\begin{equation}
(m_s-m_f)\left(\ddot m_s+\nu\,\frac{\dot m_s^2}{m_s}\right)+\dot m_s^2=\frac{r+2}{2}\,\rho_0(m_s)\,p_+(t).\label{eq:ode}
\end{equation}
Here $m_f(t)$ and $p_+(t)$ are those of Secs.~\ref{sec:thin} and~\ref{sec:mass}, with the finite optical depth in both. The equation also contains its own beginning. At $m_s=m_f$ it is singular unless $\dot m_s^2=\frac{r+2}{2}\rho_0p_+$. The shock therefore leaves the heat front at the moment when $\dot m_f$ has fallen to this value, that is, when the front has slowed to the speed of the shock that its own pressure can drive. This is the transition of Sec.~\ref{subsec:front} for a thin front. In the uniform benchmarks it occurs between $0.1$ and $0.4$~ps, and in Test~4 at $38$~ps. We integrate Eq.~\eqref{eq:ode} from this moment, for both corrections and for none ($m_f=0$, $p_+=p_f\eq$). The ratio of the two results multiplies the patched solution, which removes most of the error of the uniform velocity. The result is not sensitive to the start: if the shock leaves the front at a front speed that is $40\%$ higher or $30\%$ lower, the shock masses of Tests~1, 5 and~6 at 0.5~ns change by less than $0.4\%$.

In Fig.~\ref{fig:comb} the calculated lag at the solid density agrees with the simulations to $9\%$ of its value for $3\leq\T\leq10$. At $\T=1.5$ it is still $17$--$18\%$ too large in copper and aluminum, and $7\%$ too small in gold.

\begin{figure}[t]
\includegraphics[width=\columnwidth]{fig_comb}
\caption{The combined effect of a finite depth and a finite ablated mass: lag of the shock mass in transport relative to equilibrium diffusion at the same density. Simulations at the solid density (filled symbols) and at 100 times this density (open symbols), and Eq.~\eqref{eq:ode} (solid and dotted lines).}
\label{fig:comb}
\end{figure}""")
# VII
R(r"Figure~\ref{fig:six} and Table~\ref{tab:six} test Eq.~\eqref{eq:both} on the six benchmarks",r"Figure~\ref{fig:six} and Table~\ref{tab:six} test the theory on the six benchmarks")
a=s.index("The error of the patched solution at 0.5~ns ranges from"); b=s.index(r"\begin{figure*}[t]"+"\n"+r"\includegraphics[width=\textwidth]{fig_six}")
s=s[:a]+r"""The error of the patched solution at 0.5~ns ranges from $3\%$ to $20\%$. In five of the tests Eq.~\eqref{eq:ode} leaves at most $0.8\%$ at all times. The product of the two closed forms, Eq.~\eqref{eq:both}, leaves $1.7\%$ in aluminum and at most $0.7\%$ in the other four. Part of this agreement is a cancellation: with the full calculation of the lag in place of Eq.~\eqref{eq:phi}, the product leaves $2.6\%$ in aluminum and $1.6\%$ in copper at 0.5~ns, which is the combined term. The approximation of a uniform velocity also matters at this level. If the slab is treated with hydrodynamics instead of Eq.~\eqref{eq:ode}, with the same front and the same start, the errors at 0.5~ns are $+1.5\%$, $+0.1\%$, $-0.3\%$ and $-2.0\%$ in Tests~1, 2, 5 and~6. We take $1$--$2\%$ as the accuracy of the theory at this time.

The two corrections play different roles. In Test~3 the mass ratio is constant and only $0.005$. The whole error of the patched solution, which is still $0.6\%$ after 45~ns, is the memory of the thin stage. In copper and aluminum most of the error has the same origin. In Test~4, where the density increases with depth, most of it is due to the ablated mass. There $q_J=0.53$ is close to $1+\cp=0.55$, the mass ratio is of order one when the shock leaves the front, and the first-order pressure of Eq.~\eqref{eq:pplus} is not valid then. Equation~\eqref{eq:ode} fails and leaves $15\%$ at 0.5~ns. The product, in which the slab is treated with hydrodynamics, leaves $5.9\%$ at 0.5~ns and $1.8\%$ at 1.9~ns. The theory itself thus indicates where it is least accurate.

"""+s[b:]
R(r"(b) with the corrections for the ablated mass and the optical depth, Eq.~\eqref{eq:both}. The theory has no adjustable parameter.",r"(b) with the corrections for the ablated mass and the optical depth, from Eq.~\eqref{eq:ode} and, in Test~4 (open symbols, dashed), from Eq.~\eqref{eq:both}. The theory has no adjustable parameter.")
R(r"\caption{Shock mass of the theory divided by that of the $S_8$ simulation: patched solution, with the correction for the ablated mass, and with both corrections.}",r"\caption{Shock mass of the theory divided by that of the $S_8$ simulation: patched solution, with the correction for the ablated mass, with the product of both corrections, Eq.~\eqref{eq:both}, and with one equation for both, Eq.~\eqref{eq:ode}.}")
R(r"\begin{poftable}{lccccccc}"+"\n"+r"Test & $t$ [ns] & $\epsilon$ & $\T$ & patched & $+\delta_\epsilon$ & both\\",r"\setlength{\tabcolsep}{3pt}"+"\n"+r"\begin{poftable}{lccccccc}"+"\n"+r"Test & $t$ [ns] & $\epsilon$ & $\T$ & patched & $+\delta_\epsilon$ & Eq.~\eqref{eq:both} & Eq.~\eqref{eq:ode}\\")
a=s.index("1 & 0.5 & 0.101 & 6.6 & 1.065"); b=s.index(r"\end{poftable}",a); t=''
for i in range(1,7):
    v=D['six'][str(i)]; n=len(v['t']); pick=[0,n-1] if i in(1,2,4) else [0,2,n-1]
    for j,k in enumerate(pick): t+=(str(i) if j==0 else '')+f" & {v['t'][k]:g} & {v['eps'][k]:.3f} & {v['depth'][k]:.1f} & {v['patched'][k]:.3f} & {v['pluseps'][k]:.3f} & {v['closed'][k]:.3f} & {v['ode'][k]:.3f}\\\\\n"
old=s[a:b]; s=s[:a]+t+s[b:]
# limits
a=s.index(r"\emph{Order.}"); b=s.index(r"\emph{Drive.}")
s=s[:a]+r"""\emph{Order.} The correction of the pressure for the ablated mass, Eq.~\eqref{eq:pplus}, is of first order. When $q_J$ approaches $1+\cp$, as in Test~4, the start of the ablation matters, and there $\epsilon$ is of order one. A coupled solution of the two regions would be needed.

"""+s[b:]
# conclusion
R("The rate of the approach is set by the shock. It remembers every change of its drive that decays faster than $t^{-(1+\\cp)}$.",r"The rate of the approach is set by the shock, which remembers every change of its drive that decays faster than $t^{-(1+\cp)}$. One equation of motion for the shocked slab, with the front as its moving boundary, contains this memory, the ablated mass and the moment at which the shock leaves the front.")
R(r"The theory reproduces six benchmarks to $1.7\%$, except for one early stage.",r"The theory reproduces five of the six benchmarks to $1\%$, and leaves up to $6\%$ in the one where the ablated mass is not small. It also gives the deficit of the pressure as a function of $t/t_{\rm eq}$, which was measured in simulations before.")
s=s.replace('24 December 2026','24 December 2026 (evening)')
open(P,'w',encoding='utf8').write(s); print('old rows\n'+old+'\nnew rows\n'+t)
