"""25 Dec 2026: Sec. V shortened, derivations moved word for word to the new App. H, additions in purple.  Usage: edit_secV_short.py in.tex out.tex"""
import sys, re
s = open(sys.argv[1], encoding='utf-8', newline='').read(); assert '\r' not in s
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:90]); s = s.replace(a, b)
def cut(start, end, new, incl_end=True):
    """take the text from `start` to `end` out of the paper, put `new` in its place, and return it unchanged"""
    global s
    i = s.index(start); assert s.count(start) == 1, start[:60]
    j = s.index(end, i) + (len(end) if incl_end else 0); t = s[i:j]; s = s[:i] + new + s[j:]; moved.append(t); return t
moved = []

# ------------------------------------------------------------------ macros (purple)
rep("\\providecommand{\\tabularnewline}{\\\\}\n", r"""% The additions of 25 December 2026 (purple), made after the green text: \pnew{added}, \pdel{removed}, \prev{old}{new}, \ptag{H} and
% \moved{...}, a note in the working version that says where a paragraph went.  Moved paragraphs keep their words and their green color.
\definecolor{fixpurple}{RGB}{125,45,200}
\ifedits
  \newcommand{\pnew}[1]{{\color{fixpurple}{}#1}}
  \newcommand{\pdel}[1]{{\color{gray}{}\sout{#1}}}
  \newcommand{\prev}[2]{\pdel{#1} \pnew{#2}}
  \newcommand{\ptag}[1]{{\color{fixpurple}\,\textsuperscript{\sffamily\bfseries[#1]}}}
  \newcommand{\moved}[1]{{\color{fixpurple}\footnotesize\sffamily [#1]}}
  \newenvironment{purplepart}{\color{fixpurple}}{}
  \DeclareRobustCommand{\pcolor}{\color{fixpurple}}
\else
  \newcommand{\pnew}[1]{#1}
  \newcommand{\pdel}[1]{}
  \newcommand{\prev}[2]{#2}
  \newcommand{\ptag}[1]{}
  \newcommand{\moved}[1]{\ifhmode\unskip\fi}
  \newenvironment{purplepart}{}{}
  \DeclareRobustCommand{\pcolor}{}
\fi
\providecommand{\tabularnewline}{\\}
""")
AH = r"Appendix~\ref{sec:response_derivation}"

# ------------------------------------------------------------------ Sec. V, opening
rep("We then derive how such an error changes the position of the shock and the density of the shocked matter (Sec.~\\ref{subsec:response}), and apply the result to the six tests",
    "We then \\prev{derive}{show} how such an error changes the position of the shock and the density of the shocked matter (Sec.~\\ref{subsec:response}), and apply the result to the six tests")
rep("of the flow to the equilibration time of the matter and the radiation has to be large.\n\\end{greenpart}",
    "of the flow to the equilibration time of the matter and the radiation has to be large. \\pnew{The derivations are given in " + AH + ".}\\ptag{25 Dec: shorter}\n\\end{greenpart}")

# ------------------------------------------------------------------ V A
A_mass = cut("The mass ratio is large when the shock sweeps little mass.", "the patching becomes more accurate with time, but slowly.",
 r"\pnew{The mass ratio is small where the shock sweeps much mass. At $2$\,ns it is $0.005$ in Test~3, where the shock runs into dense matter, and $0.28$ in Test~4, where it runs into dilute matter, so that $|\Pi-1|$ is below $10^{-3}$ and $0.20$, respectively. In Test~2 the shocked pressure is nearly uniform, and $\Pi-1$ is only $0.006$, although $\hat y=0.08$. Since $\hat y\propto t^{-\zeta}$ with $\zeta>0$ [Eq.~\eqref{eq:zeta}], the patching becomes more accurate with time, but slowly.} \moved{One paragraph and Eq.~\eqref{eq:mass_rate} moved to App.~\ref{sec:response_derivation}}")

# ------------------------------------------------------------------ V B
B_depth = cut("This relation follows from the energy balance of the ablated region.", "It equilibrates as it becomes more opaque.",
 r"\pnew{The matter equilibrates by local absorption, whereas its heat has to diffuse through $\mathcal T$ mean free paths, which takes about $\mathcal T^2$ times longer (" + AH + r").} \moved{Derivation moved to App.~\ref{sec:response_derivation}}")
B_gap = cut("The diffusion simulations agree with this difference to $3\\%$", "and $7\\%$ in Test~6.",
 r"\pnew{The function $G(y)$ follows from the solution [Eq.~\eqref{eq:G}], and increases inward. Since $E_r=aT_r^4$, where $T_r$ is the temperature of the radiation, the matter is colder than the radiation by the fraction $1-[1+G\,t_{\mathrm{eq}}/t]^{-1/4}\approx(G/4)\,t_{\mathrm{eq}}/t$.} \moved{Two sentences of comparison moved to App.~\ref{sec:response_derivation}}")
B_def = cut("As long as the matter is too cold, the ablation pressure is too low.", "They agree with the runs of Tests~1, 3, 5 and~6 to $0.8$ percentage points.\\gtag{new}",
 r"\pnew{As long as the matter is too cold, the ablated plasma expands too slowly, and the ablation pressure, which is its recoil, is too low. Section~\ref{subsec:response} gives the size of this deficit.} \moved{Paragraph on the size of the deficit moved to App.~\ref{sec:response_derivation}}")

# ------------------------------------------------------------------ V C
C_tr = cut("In additional transport runs of Tests~1, 5 and~6 (Appendix~\\ref{sec:sim_details}), the factor removes", "and the factor $1.066$ removes $53$--$63\\%$ of it.\\gtag{new}",
 r"\pnew{In additional runs the factor removes $55$--$70\%$ of the difference between the shocks of transport and diffusion. We attribute the rest to the finite optical depth of the ablated region (" + AH + r").} \moved{Details moved to App.~\ref{sec:response_derivation}}")

# ------------------------------------------------------------------ V D
D_pos = cut("\\textit{Position of the shock.} The matter ahead of the shock is at rest", "Its prefactor is within $5\\%$ of the exact one in all six tests.\n\n",
 r"""\end{greenpart}
\begin{purplepart}
\textit{One quantity.} The two parameters therefore act through a single function of time. This is $\phi(t)$, the fraction by which the pressure at the heat front of a simulation is lower than the pressure that drives the shock of the solution. The two causes add,
\begin{equation}
  \phi(t)\approx0.6\,(\Pi-1)+F\!\left(\frac{t}{t_{\mathrm{eq}}}\right),\qquad F(x)=\frac{0.23}{(1+x/3.2)^2}. \label{eq:phi_total}
\end{equation}
The first term is the patching. The solution drives its shock with $\Pi p_f$ instead of $p_f$, and $0.6$ instead of $1$ appears because the front pressure of the one-temperature runs of Tests~1, 5 and~6 is above $p_f$ by $0.3$--$0.4\,(\Pi-1)$. The second term is the equilibration. When $m_f\ll m_s$ and the energy of the radiation is negligible, the deficit can depend only on $t/t_{\mathrm{eq}}$, because this is the only dimensionless parameter of an ablated region with two temperatures. The form of $F$ is fitted to the deficits that are calculated in Ref.\cite{ramot2026approach} for gold, copper and aluminum, and not to our simulations. The two causes are independent. The initial density changes $\Pi-1$ but not $t/t_{\mathrm{eq}}$ (Tests~1, 3 and~4), and the strength of the matter--radiation coupling changes $t/t_{\mathrm{eq}}$ but not $\Pi-1$ (Sec.~\ref{subsec:validity_comparison}).
\end{purplepart}
\moved{Derivation of Eq.~\eqref{eq:ms_impulse} moved to App.~\ref{sec:response_derivation}}
\begin{greenpart}

\pnew{\textit{Position of the shock.} Let $J(t)=\int_0^tp\,dt'$ be the impulse of the front pressure, which is the momentum of the shocked region.} """)
D_slow = cut("How the lag changes with time depends on how fast the pressure error decreases.", "that is, as $t^{-0.8}$ to $t^{-1}$.\n\n",
 r"""\end{greenpart}
\begin{purplepart}
For $p\propto t^{\tau_s}$, the missing fractions of $J$ and of $\int_0^tJ\,dt'$ are the averages
\begin{equation}
\begin{split}
  \bar\phi_1(t)&=(1+\tau_s)\int_0^1\phi(zt)\,z^{\tau_s}\,dz,\\
  \bar\phi_2(t)&=(1+\tau_s)(2+\tau_s)\int_0^1\phi(zt)\,z^{\tau_s}(1-z)\,dz,
\end{split} \label{eq:phi_means}
\end{equation}
and the lag is
\begin{equation}
  \ell_s(t)=\frac{1-\omega}{2-\omega}\;\bar\phi_2(t). \label{eq:lag_phi}
\end{equation}
The lag thus depends on the whole history of $\phi$. If $\phi$ decreases more slowly than $t^{-(1+\tau_s)}$, the lag follows its present value. This is the case of the patching. If it decreases faster, the lost impulse is never recovered, but it becomes a smaller part of the total, and the lag decreases as $t^{-(1+\tau_s)}$. This is the case of the equilibration [Eqs.~\eqref{eq:lag_slow} and~\eqref{eq:lag_memory}].

\textit{Density of the shocked matter.} The shock gives each element an entropy that depends on the front pressure up to the time $t_s=t\,(m/m_s)^{1/a_s}$ at which it is shocked, where $a_s=(2+\tau_s)(1-\omega)/(2-\omega)$. No radiation enters the shocked region, so that the element keeps this entropy, while its pressure recovers. It therefore remains too dense by
\begin{equation}
  \frac{\rho^{\mathrm{sim}}}{\rho}-1=\frac{2}{\gamma}\left[\bar\phi_1-\frac{1+\tau_s}{2+\tau_s}\,\bar\phi_2\right]_{t=t_s}. \label{eq:density_phi}
\end{equation}
For a constant $\phi$ this is $2\phi/[\gamma(2+\tau_s)]\approx\phi$. The lag remembers the impulse, and the density remembers the entropy.
\end{purplepart}
\moved{Eqs.~\eqref{eq:lag_slow} and~\eqref{eq:lag_memory}, and three paragraphs on the density with Eqs.~\eqref{eq:entropy_lag} and~\eqref{eq:density_error}, moved to App.~\ref{sec:response_derivation}}
\begin{greenpart}

""")
D_dens = cut("\\textit{Density of the shocked matter.} Behind a strong shock the density is", "and its density error is $2\\phi/[\\gamma(2+\\tau_s)]\\approx\\phi$.\n\n", "")
D_check = cut("\\textit{Check.} Figure~\\ref{fig:response} compares these relations with the simulations.", "and the result is up to $30\\%$ too low.\n\n",
 r"""\pnew{\textit{Check.} Figure~\ref{fig:response} tests how the shocked region responds to a given front pressure. The whole chain, from $t/t_{\mathrm{eq}}$ to the lag and the density error, is tested in Fig.~\ref{fig:response_theory} of """ + AH + r""". With Eqs.~\eqref{eq:phi_total}--\eqref{eq:density_phi}, which use no simulation for the equilibration, its part of the lag at $2$\,ns is $1.6$, $0.9$, $1.0$, $4.7$ and $5.8\%$ in Tests~1, 2, 3, 5 and~6, compared with $1.4$, $1.0$, $1.0$, $4.5$ and $6.0\%$ in the runs.} \moved{Two paragraphs of checks moved to App.~\ref{sec:response_derivation}}
""")
D_ind = cut("The two consequences are independent. In simulations of the hydrodynamics alone,", "The lag thus remembers the impulse, and the density remembers the entropy.\n", "")

# captions of the two figures: a purple sentence in front, nothing removed
rep("  \\caption{\\gcolor The response of the shocked region to an error of the front pressure. Open symbols",
    "  \\caption{\\gcolor \\pnew{Does the front pressure alone explain the errors of the shocked region? In (a), a symbol on the diagonal means that the lag calculated from the front pressure is that of the run. In (b), the shock is at the right end, and the matter that was shocked first is on the left.} The response of the shocked region to an error of the front pressure. Open symbols")
rep("  \\caption{\\gcolor The two parameters that decide how well the solution agrees with a simulation. Open symbols:",
    "  \\caption{\\gcolor \\pnew{When can the solution be trusted? Panels (a) and (b) show the lag from each cause alone, (c) shows which cause dominates in Tests~1, 3 and~4, and (d) is the map of the six tests, in which the solution is accurate toward the upper left corner.} The two parameters that decide how well the solution agrees with a simulation. Open symbols:")

# ------------------------------------------------------------------ V E
E_patch = cut("In Tests~1, 2, 5 and~6 the patching follows the present value of $\\Pi-1$.", "and slower by $0.8$--$1.1\\,(\\Pi-1)$.\n\n", "")
E_not = cut("\\textit{What does not cause the differences.} The solution assumes that no radiation passes the heat front.", "and the shocked matter is $6\\%$ less dense than in the solution.\n",
 r"""\pnew{Other possible causes, such as radiation that passes the heat front, heating behind the shock, Monte Carlo noise and the mesh, are excluded in """ + AH + r""".} \moved{Two paragraphs moved to App.~\ref{sec:response_derivation}}
""")

E_t4 = cut("The lag is the balance of two effects. If the piston follows the heat front", "and the patched solution does not exist at early times.",
 r"\pnew{The pressure at the front of the simulation is $1.13\,p_f$, between $p_f$ and $\Pi p_f$.} \moved{Five sentences moved to App.~\ref{sec:response_derivation}}")
E_t3 = cut("In the solution, the part of the shocked mass that was shocked before the time $t_*$ is", "is $21\\%$ at $2$\\,ns and $4\\%$ at $50$\\,ns.",
 r"\pnew{The matter that was shocked before $0.1$\,ns is $21\%$ of the shocked mass at $2$\,ns and $4\%$ at $50$\,ns.} \moved{Formula moved to App.~\ref{sec:response_derivation}}")

# ------------------------------------------------------------------ V F
F_form = cut("Its form follows from Sec.~\\ref{subsec:response}. The first term is the patching error,", "and $0.17$ in Test~3.\\gtag{new}",
 r"\pnew{The first term is the lag of the patching. The second is an approximation of Eq.~\eqref{eq:lag_phi} for $t/t_{\mathrm{eq}}\gtrsim20$. At earlier times it is too large, and Eq.~\eqref{eq:lag_phi} has to be used. The powers follow from the theory, and the two coefficients, which are fitted to the runs, agree with it (" + AH + r").} \moved{Paragraph on the form of the rule moved to App.~\ref{sec:response_derivation}}")

F_num = cut("For the problem as posed, with the physical coupling and a cold start, the shock of Test~2 lags by", "and the shocked pressures of these tests are accurate to $3\\%$.",
 r"\pnew{Table~\ref{tab:patch_error} lists the lags of all the runs.} \moved{Three sentences moved to App.~\ref{sec:response_derivation}}")

rep("give the deficit at a given $t/t_{\\mathrm{eq}}$ (Sec.~\\ref{subsec:equilibrium}).", "give the deficit at a given $t/t_{\\mathrm{eq}}$ (\\prev{Sec.~\\ref{subsec:equilibrium}}{" + AH + "}).")

# ------------------------------------------------------------------ App. H
D_dens2 = D_dens.replace("Its pressure is not kept. Sound crosses the shocked region in $0.3$--$0.6\\,t$, and the pressure follows the present pressure of the front.",
  "Its pressure is not kept. \\prev{Sound crosses the shocked region in $0.3$--$0.6\\,t$, and the pressure follows the present pressure of the front.}{A sound wave from the heat front crosses the shocked region in $0.3$--$0.7$ of the time $t$ that has passed since the start, so that the pressure is set by the recent pressure of the front, and not by that of the early stage.}"); assert D_dens2 != D_dens
i = D_dens2.index("The entropy follows from the lag."); dens_a, rest = D_dens2[:i], D_dens2[i:]
k = rest.index("where $t_s$ is the time at which the element was shocked. For the memory of an early error,"); ent, mem = rest[:k], rest[k:]
mem1, mem2 = mem.split("where $t_s$ is the time at which the element was shocked. ", 1)[0], mem.split("where $t_s$ is the time at which the element was shocked. ", 1)[1]
D_slow = D_slow.replace("decreases roughly as $(t/t_{\\mathrm{eq}})^{-1}$, that is, as $t^{-0.8}$ to $t^{-1}$.", "decreases roughly as $(t/t_{\\mathrm{eq}})^{-1}$, that is, as $t^{-0.8}$ to $t^{-1}$\\pnew{, between $t/t_{\\mathrm{eq}}=2.5$ and $7$, and faster afterwards [Eq.~\\eqref{eq:phi_total}]}."); assert "faster afterwards" in D_slow
j = D_slow.index("If the error decreases faster than $t^{-(1+\\tau_s)}$"); slow_a, slow_b = D_slow[:j], D_slow[j:]
G = lambda t: "\\begin{greenpart}\n" + t.strip("\n") + "\n\\end{greenpart}\n"
P = lambda t: "\\begin{purplepart}\n" + t.strip("\n") + "\n\\end{purplepart}\n"
H = "\\section{\\pcolor Derivation of the lag of the shock and of the density error\\label{sec:response_derivation}}\n"
H += P(r"""This appendix derives the relations of Sec.~\ref{sec:validity}, in the order in which they are used there.""") + r"""\moved{Green paragraphs: moved from Sec.~\ref{sec:validity} word for word. Purple: new}
"""
H += "\\subsection*{\\pcolor The mass ratio}\n" + G(A_mass)
H += "\\subsection*{\\pcolor The difference between the two temperatures}\n"
H += P(r"\textit{Optical depth.} We first derive $t/t_{\mathrm{eq}}=K\,\mathcal T^2$ [Eq.~\eqref{eq:teq_depth}].") + G(B_depth)
H += "\n" + P(r"""
\textit{The function $G$.} By Eq.~\eqref{eq:energy_lagrange_heat}, $-\partial s/\partial m=\partial e/\partial t+p\,\partial v/\partial t$, and by Eq.~\eqref{eq:teq}, $c\,\kappa_RaT^4=\beta e/(4t_{\mathrm{eq}})$. With $e=fT^\beta v^\mu$ and $p=(\gamma-1)e/v$, Eq.~\eqref{eq:gap} gives
\begin{equation}
  G(y)=4\left(\frac{\partial\ln T}{\partial\ln t}\right)_{\!m}+\frac{4(\mu+\gamma-1)}{\beta}\left(\frac{\partial\ln v}{\partial\ln t}\right)_{\!m}. \label{eq:G}
\end{equation}
Both derivatives depend only on $y$ in a self-similar flow. Near the surface $T\propto t^\tau$ and $v$ grows approximately as $t$, so that $G\approx4\tau+4(\mu+\gamma-1)/\beta$. At a constant surface temperature this is $0.98$ in gold, $1.6$ in copper and $1.0$ in aluminum. At $y=0.5$, $G$ is $1.7$ in Tests~1, 3 and~4, $2.7$ in Test~2, $2.4$ in Test~5 and $1.4$ in Test~6.
""") + "\n" + G(B_gap)
H += "\n" + P(r"""
\textit{How the difference decreases.} If the density and the temperature of the radiation were constant, a small difference $\Delta T$ would decay as $e^{-t/t_{\mathrm{eq}}}$, and not in a finite time, because the absorbed power and the missing energy are both proportional to $\Delta T$. In the flow, however, the matter expands and has to absorb heat all the time, and this heating opens the difference again,
\begin{equation}
  \frac{d\,\Delta T}{dt}=-\frac{\Delta T}{t_{\mathrm{eq}}}-\left(\frac{\partial e}{\partial T}\right)_{\!\rho}^{-1}\frac{\partial s}{\partial m}, \label{eq:gap_rate}
\end{equation}
where $s$ is the flux of the solution. The initial difference is forgotten exponentially. What remains is the balance of the two terms, which is Eq.~\eqref{eq:gap}, and it decreases only as a power of time.
""")
H += "\\subsection*{\\pcolor The lag of the shock}\n" + G(D_pos)
H += "\n" + P(r"""
\textit{Steps.} Let $n=\omega/(1-\omega)$, so that $\rho_0=Bm^{-n}$ with a constant $B$. The balance of momentum is then $m_s^{1+n}\dot m_s=\frac12(\gamma+1)BJ$, and its integral is $m_s^{2+n}/(2+n)=\frac12(\gamma+1)B\,I$ with $I(t)=\int_0^tJ\,dt'$ and $1/(2+n)=(1-\omega)/(2-\omega)$. The constants cancel in the ratio of a simulation to the solution, $m_s^{\mathrm{sim}}/m_s=(1-\Delta I/I)^{1/(2+n)}$, which to first order is Eq.~\eqref{eq:lag_impulse}. A pressure that is too low by $p\,\phi$ gives $\Delta J=\int_0^tp\,\phi\,dt'$ and $\Delta I=\int_0^t(t-t')\,p\,\phi\,dt'$. For $p\propto t^{\tau_s}$, $J=pt/(1+\tau_s)$ and $I=pt^2/[(1+\tau_s)(2+\tau_s)]$, so that $\Delta J/J=\bar\phi_1$ and $\Delta I/I=\bar\phi_2$ [Eq.~\eqref{eq:phi_means}]. We now evaluate these averages for a power law.
""") + G(slow_a) + P(r"For this $\phi$ the averages are $\bar\phi_1=\phi\,(1+\tau_s)/(1+\tau_s-q)$ and $\bar\phi_2=\bar\phi_1\,(2+\tau_s)/(2+\tau_s-q)$. The integrals converge at $t=0$ only if $q<1+\tau_s$.") + G(slow_b)
H = H.replace("\\begin{greenpart}\nIf the error decreases faster", "\\begin{greenpart}\nIf the error decreases faster")
H += P(r"In this case $\Delta I\approx\Delta J\,t$, and $I=J\,t/(2+\tau_s)$.")
H += "\\subsection*{\\pcolor The density of the shocked matter}\n" + G(dens_a) + "\n" + G(ent) 
H += P(r"""
where $t_s$ is the time at which the element was shocked.

\textit{Steps.} Since $D=\dot m_s/\rho_0$, the mass rates have to be compared at the same mass. The simulated shock reaches the element at $t_s+\delta$, where $(1+\delta/t_s)^{a_s}(1-\ell_s)=1$, that is, $\delta/t_s=\ell_s/a_s$. At equal times, the derivative of $m_s^{\mathrm{sim}}=m_s(1-\ell_s)$ is $\dot m_s\,[1-\ell_s-a_s^{-1}\,d\ell_s/d\ln t]$. During the delay $\dot m_s\propto t^{a_s-1}$ changes by the factor $1+(a_s-1)\ell_s/a_s$. The product of the two factors is $1-a_s^{-1}(\ell_s+d\ell_s/d\ln t)$, and its square is Eq.~\eqref{eq:entropy_lag}.

\textit{Any history of the pressure.} By Eq.~\eqref{eq:phi_means}, $d\bar\phi_2/d\ln t=(2+\tau_s)(\bar\phi_1-\bar\phi_2)$. With Eq.~\eqref{eq:lag_phi} and $\rho^{\mathrm{sim}}/\rho=(\Sigma^{\mathrm{sim}}/\Sigma)^{-1/\gamma}$, Eq.~\eqref{eq:entropy_lag} becomes Eq.~\eqref{eq:density_phi}. The two limits are as follows.
""") + G(mem2) + "\n" + G(D_ind)
H += "\\subsection*{\\pcolor The deficit of the front pressure caused by the equilibration}\n"
H += P(r"""
\textit{A function of $t/t_{\mathrm{eq}}$ alone.} When $m_f\ll m_s$, the heat wave moves into matter that is dense and nearly at rest, and the initial density drops out of the problem. We also neglect the energy of the radiation, as in the solution. The constants $f$, $\kappa_0$, $ac$ and $T_0$, and the time, then form only one dimensionless group in addition to $y$. For a given material we can take it to be $t/t_{\mathrm{eq}}$. The excess of the bath temperature is not another group, because it is set by the optical depth [Eq.~\eqref{eq:bath_excess_tau}], and therefore by $t/t_{\mathrm{eq}}$ [Eq.~\eqref{eq:teq_depth}]. The deficit is thus a function $F(t/t_{\mathrm{eq}})$, which can depend only on the exponents of the material and on $\tau$.
""") + "\n" + G(B_def)
H += P(r"""
The function $F$ of Eq.~\eqref{eq:phi_total} describes these calculated deficits to $1$ percentage point for $t/t_{\mathrm{eq}}>1$ and to about $3$ points for $0.3<t/t_{\mathrm{eq}}<1$, in the three metals.

\textit{Why a colder plasma pushes less.} The deficit is not a local effect of the lower temperature. At $t/t_{\mathrm{eq}}=7$ the matter at $y=0.05$ is colder by $3$--$5\%$ in the diffusion runs of Tests~1, 5 and~6 than in the one-temperature runs. It is, however, also denser by $10$--$14\%$, and its pressure is higher by $4$--$6\%$. The front pressure is lower because it is the recoil of the ablated matter. By conservation of momentum, $J$ is also the momentum of this matter, $J\sim m_fc_T$, where $c_T\propto e^{1/2}$ is its sound speed. A colder plasma expands more slowly and carries less momentum.

\textit{One-zone model.} This argument gives an estimate of $F$ without a two-temperature solution. We treat the ablated region as uniform, and denote by a hat the ratio of a quantity to its value in the one-temperature solution at the same time. Let $\theta$ and $\theta_r$ be these ratios for the temperatures of the matter and of the radiation, $\hat X=\hat m_f\hat v$ that of the thickness, and $\hat e=\theta^\beta\hat v^\mu$ that of the specific energy. The thickness grows at the sound speed, and the energy at the rate $s$ of the flux,
\begin{equation}
\begin{split}
  \frac{d\ln\hat X}{d\ln t}&=n_X\!\left(\frac{\hat e^{1/2}}{\hat X}-1\right),\quad
  \frac{d\ln(\hat m_f\hat e)}{d\ln t}=n_E\!\left(\frac{\hat s}{\hat m_f\hat e}-1\right),\\
  \hat s&=\frac{\theta_r^4\,\theta^\alpha\,\hat v^\lambda}{\hat m_f},\qquad
  \theta_r^4+\mathcal B\,\hat s=1+\mathcal B,\\
  \theta_r^4-\theta^4&=\frac{t_{\mathrm{eq}}}{t}\,\hat e\,\theta^\alpha\hat v^\lambda\Big[G+4\frac{d\ln\theta}{d\ln t}\\
  &\qquad\qquad+\frac{4(\mu+\gamma-1)}{\beta}\frac{d\ln\hat v}{d\ln t}\Big],
\end{split} \label{eq:one_zone}
\end{equation}
where $n_X$ and $n_E$ are the powers of time of the thickness and of the energy in the solution, $\mathcal B=\mathcal B_{\mathrm{bath}}t^{\eta_{\mathrm{bath}}}$, and $G=G(0.05)$. The last two equations are the Marshak condition and Eq.~\eqref{eq:gap}. The momentum is $\hat J=\hat m_f\hat e^{1/2}$, and its rate gives the front pressure,
\begin{equation}
  1-F=\hat J\left[1+\frac{1}{1+\tau_s}\frac{d\ln\hat J}{d\ln t}\right]. \label{eq:one_zone_p}
\end{equation}
If the ratios are constant in time, Eqs.~\eqref{eq:one_zone} reproduce the exact scaling of the solution with $f$ and $\kappa_0$. They contain no fitted number. The deficits agree with those of the runs to about $2$ percentage points for $t/t_{\mathrm{eq}}\geq4$. Before, they are too large, by up to $10$ points in copper [Fig.~\ref{fig:response_theory}(a)]. With this $F$, Eq.~\eqref{eq:lag_phi} gives lags of $1.1$, $0.9$, $0.7$, $5.9$ and $6.5\%$ at $2$\,ns in Tests~1, 2, 3, 5 and~6, compared with $1.4$, $1.0$, $1.0$, $4.5$ and $6.0\%$ in the runs.
""")
H += r"""
\begin{figure*}[tp]
  \centering
  \includegraphics[width=0.98\textwidth]{figs/response_theory.pdf}
  \caption{\pcolor From $t/t_{\mathrm{eq}}$ to the errors of the shocked region. Symbols, and solid lines in (c): diffusion runs relative to the one-temperature runs. (a) Deficit of the front pressure. Black line: $F$ [Eq.~\eqref{eq:phi_total}]. Gray band: the calculated deficits of the three metals\cite{ramot2026approach}, to which $F$ is fitted. Dashed lines: the one-zone model for Tests~1, 5 and~6 [Eq.~\eqref{eq:one_zone_p}]. The deficit of Test~1 is not shown for $t/t_{\mathrm{eq}}<0.9$, where its mesh does not resolve the surface. (b) Lag of the shock caused by the equilibration. Lines: Eq.~\eqref{eq:lag_phi} with $F$. (c) Density error of the shocked matter at $2$\,ns. Dotted lines: Eq.~\eqref{eq:density_phi} with $F$. The matter at $m/m_s<0.05$ in Test~3 was shocked in the first $6$\,ps, when $F$ is larger than the deficit of the run. Test~4 is not shown, because its patched solution does not exist at early times.}
  \label{fig:response_theory}
\end{figure*}
"""
H += "\\subsection*{\\pcolor Comparison with the simulations}\n"
H += P(r"""
\textit{The whole chain.} Figure~\ref{fig:response_theory} compares Eqs.~\eqref{eq:phi_total}--\eqref{eq:density_phi} with the runs. The part of the lag that is caused by the equilibration agrees to $0.25$ percentage points at $2$\,ns and later. The density error at $2$\,ns agrees to $20\%$ in Tests~1, 5 and~6, and in Test~3 for $m/m_s>0.05$. With both terms of Eq.~\eqref{eq:phi_total}, the lag of the diffusion runs in Tests~1--3, 5 and~6 is reproduced to $0.7$ points at the times of Table~\ref{tab:patch_error}.

\textit{The response alone.}
""") + G(D_check) + "\n" + G(E_patch)
H += "\n" + P(r"\textit{Test~4.}") + G(E_t4) + "\n" + P(r"\textit{Test~3.}") + G(E_t3) + "\n" + P(r"\textit{The lags of the problem as posed.}") + G(F_num)
H += "\n" + P(r"\textit{The rule of Eq.~\eqref{eq:lag_rule}.}") + G(F_form)
H += "\n" + P(r"\textit{Transport.}") + G(C_tr) + "\n" + G(E_not)
rep("\n\n\\makeatletter\\@namedef{b@aip42Control}{}", "\n\n" + H + "\n\\makeatletter\\@namedef{b@aip42Control}{}")
open(sys.argv[2], 'w', encoding='utf-8', newline='').write(s)
import json; json.dump(moved, open('/home/claude/w/moved.json', 'w'))
print('moved', len(moved), 'pieces,', sum(len(m.split()) for m in moved), 'words')
