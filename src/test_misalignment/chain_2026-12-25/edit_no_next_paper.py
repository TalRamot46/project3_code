"""25 Dec 2026, 02:30: every reference to the next paper is taken out (Tal's instruction). Usage: in.tex out.tex"""
import sys
s = open(sys.argv[1], encoding='utf-8', newline='').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:100]); s = s.replace(a, b)
C = r"\cite{ramot2026approach}"
# V D: the two terms of phi
rep(r"F(x)=\frac{0.23}{(1+x/3.2)^2}. \label{eq:phi_total}", r"F(x)=\frac{0.2}{(1+x/4)^2}. \label{eq:phi_total}")
rep(r"The form of $F$ is fitted to the deficits that are calculated in Ref." + C + r" for gold, copper and aluminum, and not to our simulations.",
    r"We read $F$ from the front pressures of the diffusion runs, relative to those of the one-temperature runs. One curve describes gold, copper and aluminum (Appendix~\ref{sec:response_derivation}). The lag and the density error follow from it without any further fit.")
rep(r"With Eqs.~\eqref{eq:phi_total}--\eqref{eq:density_phi}, which use no simulation for the equilibration, its part of the lag at $2$\,ns is $1.6$, $0.9$, $1.0$, $4.7$ and $5.8\%$",
    r"With Eqs.~\eqref{eq:phi_total}--\eqref{eq:density_phi}, the part of the lag that is caused by the equilibration at $2$\,ns is $1.6$, $0.9$, $1.0$, $4.6$ and $5.5\%$")
# V F
rep(r"The powers follow from the theory, and the two coefficients, which are fitted to the runs, agree with it (Appendix~\ref{sec:response_derivation}).",
    r"The powers follow from the derivation, and the two coefficients are fitted to the runs (Appendix~\ref{sec:response_derivation}).")
# V G
rep(r" The size of both pressure errors is calculated in Ref." + C + r". Similarity solutions with two temperatures give the deficit at a given $t/t_{\mathrm{eq}}$ (\prev{Sec.~\ref{subsec:equilibrium}}{Appendix~\ref{sec:response_derivation}}). A correction of first order in $\hat y$ gives the excess of the front pressure over $p_f$. At $2$\,ns it is $1.1$--$1.5\%$ in Tests~1, 5 and~6, compared with $1$--$2\%$ in the one-temperature runs. In Test~4, where $\hat y$ is not small, it is $8\%$ instead of $13\%$.} \grev{It is}{A solution that treats the two regions together for profiles like that of Test~4 is}\gtag{new} left for future work.",
    r"} \moved{Four sentences on a later paper removed} \gdel{It is} \pnew{Both are} left for future work.")
# App. H: size of the deficit
rep(r"These values are read from the simulations, but they can also be calculated. In a separate work" + C + r", similarity solutions with two temperatures at a finite optical depth give deficits of $7.1$--$7.5\%$, $2.1$--$2.5\%$ and less than $0.5\%$ at the same three values of $t/t_{\mathrm{eq}}$ in the three metals, and $17\%$ in gold at $0.4$. They agree with the runs of Tests~1, 3, 5 and~6 to $0.8$ percentage points.\gtag{new}",
    r"These values are read from the simulations. \moved{Two sentences on a later paper removed}")
rep(r"The function $F$ of Eq.~\eqref{eq:phi_total} describes these calculated deficits to $1$ percentage point for $t/t_{\mathrm{eq}}>1$ and to about $3$ points for $0.3<t/t_{\mathrm{eq}}<1$, in the three metals.",
    r"The function $F$ of Eq.~\eqref{eq:phi_total} is fitted to the front pressures of Tests~1--3, 5 and~6. It describes them to about $1$ percentage point for $t/t_{\mathrm{eq}}>5$. Before, the runs scatter around it by up to $5$ points, mostly in Tests~1 and~2, where the front pressure is noisy.")
rep(r"The deficit is thus a function $F(t/t_{\mathrm{eq}})$, which can depend only on the exponents of the material and on $\tau$.",
    r"The deficit is thus a function $F(t/t_{\mathrm{eq}})$, which can depend only on the exponents of the material and on $\tau$. In the runs this dependence is weak.")
# App. H: figure
rep(r"(a) Deficit of the front pressure. Black line: $F$ [Eq.~\eqref{eq:phi_total}]. Gray band: the calculated deficits of the three metals" + C + r", to which $F$ is fitted. Dashed lines:",
    r"(a) Deficit of the front pressure. Black line: $F$ [Eq.~\eqref{eq:phi_total}], fitted to the symbols. Dashed lines:")
rep(r"The part of the lag that is caused by the equilibration agrees to $0.25$ percentage points at $2$\,ns and later. The density error at $2$\,ns agrees to $20\%$ in Tests~1, 5 and~6, and in Test~3 for $m/m_s>0.05$. With both terms of Eq.~\eqref{eq:phi_total}, the lag of the diffusion runs in Tests~1--3, 5 and~6 is reproduced to $0.7$ points at the times of Table~\ref{tab:patch_error}.",
    r"Only $F$ is taken from the runs. The part of the lag that is caused by the equilibration agrees to $0.5$ percentage points at $2$\,ns and later. The density error at $2$\,ns agrees to $25\%$ in Tests~1, 5 and~6, and to $10\%$ in Test~3 for $m/m_s>0.05$. With both terms of Eq.~\eqref{eq:phi_total}, the lag of the diffusion runs in Tests~1--3, 5 and~6 is reproduced to $0.6$ points at the times of Table~\ref{tab:patch_error}.")
# App. H: rule and transport
rep(r" The theory of Ref." + C + r", which has no fitted parameter, gives $0.6$--$0.7$ for the first coefficient in Tests~1, 5 and~6 at $2$\,ns. For the second it gives $0.20$--$0.25$ in the uniform media in the same range of $t/t_{\mathrm{eq}}$, and $0.17$ in Test~3.\gtag{new}",
    r" \moved{Two sentences on a later paper removed}")
rep(r" The similarity solutions of Ref." + C + r" with angular transport at a finite optical depth support this. At $2$\,ns they give a transport contribution to the shock lag of $0.8$, $1.8$ and $2.2$ percentage points in Tests~1, 5 and~6, compared with $0.8$, $1.9$ and $2.4$ in the simulations (Table~\ref{tab:lag_budget}), and the factor $1.066$ removes $53$--$63\%$ of it.\gtag{new}",
    r" \moved{Two sentences on a later paper removed}")
assert "ramot2026" not in s
open(sys.argv[2], 'w', encoding='utf-8', newline='').write(s)
