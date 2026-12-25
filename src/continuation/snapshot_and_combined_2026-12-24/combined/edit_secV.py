"""24 Dec 2026, 19:45: Sec. V says what the follow-up now calculates (green).  usage: python3 edit_secV.py <folder of manuscript.tex>"""
import sys,os,hashlib
d=sys.argv[1]; P=os.path.join(d,'manuscript.tex'); raw=open(P,'rb').read(); assert hashlib.md5(raw).hexdigest()=='aedf9853a0ffebf15553bf57d8b1e26b','manuscript.tex has changed: compare before writing'
nl='\r\n' if b'\r\n' in raw else '\n'; s=raw.decode('utf8').replace('\r\n','\n')
def R(a,b):
    global s; assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
# V B
R(r"In gold the deficit reaches $16\%$ at $3$\,ps, when $t/t_{\mathrm{eq}}=0.4$. We take this deficit from the simulations.",
  r"In gold the deficit reaches $16\%$ at $3$\,ps, when $t/t_{\mathrm{eq}}=0.4$. These values are read from the simulations, but they can also be calculated. In a separate work\cite{ramot2026approach}, similarity solutions with two temperatures at a finite optical depth give deficits of $7.1$--$7.5\%$, $2.1$--$2.5\%$ and less than $0.5\%$ at the same three values of $t/t_{\mathrm{eq}}$ in the three metals, and $17\%$ in gold at $0.4$. They agree with the runs of Tests~1, 3, 5 and~6 to $0.8$ percentage points.\gtag{new}")
# V C
R(r"We attribute the rest to the finite optical depth of the ablated region, in which the diffusion approximation itself is not exact.",
  r"We attribute the rest to the finite optical depth of the ablated region, in which the diffusion approximation itself is not exact. The similarity solutions of Ref.\cite{ramot2026approach} with angular transport at a finite optical depth support this. At $2$\,ns they give a transport contribution to the shock lag of $0.8$, $1.8$ and $2.2$ percentage points in Tests~1, 5 and~6, compared with $0.8$, $1.9$ and $2.4$ in the simulations (Table~\ref{tab:lag_budget}), and the factor $1.066$ removes $53$--$63\%$ of it.\gtag{new}")
# V F
R(r"In Test~3 its coefficient is $0.18$, which is smaller than $0.25$ by about the ratio of $1/3$ to $1/2$ in Eq.~\eqref{eq:lag_impulse}.",
  r"In Test~3 its coefficient is $0.18$, which is smaller than $0.25$ by about the ratio of $1/3$ to $1/2$ in Eq.~\eqref{eq:lag_impulse}. The theory of Ref.\cite{ramot2026approach}, which has no fitted parameter, gives $0.6$--$0.7$ for the first coefficient in Tests~1, 5 and~6 at $2$\,ns. For the second it gives $0.20$--$0.25$ in the uniform media in the same range of $t/t_{\mathrm{eq}}$, and $0.17$ in Test~3.\gtag{new}")
# V G
R(r"\gnew{The equilibration error, in turn, can be removed only by a solution with two temperatures. Such solutions would also give the size of the two pressure errors, that is, the excess of the front pressure over $p_f$ and the deficit at a given $t/t_{\mathrm{eq}}$, which we have taken from the simulations.} \grev{It is}{Both are}\gtag{new} left for future work.",
  r"\gnew{The equilibration error, in turn, can be removed only by a solution with two temperatures. The size of both pressure errors is calculated in Ref.\cite{ramot2026approach}. Similarity solutions with two temperatures give the deficit at a given $t/t_{\mathrm{eq}}$ (Sec.~\ref{subsec:equilibrium}). A correction of first order in $\hat y$ gives the excess of the front pressure over $p_f$. At $2$\,ns it is $1.1$--$1.5\%$ in Tests~1, 5 and~6, compared with $1$--$2\%$ in the one-temperature runs. In Test~4, where $\hat y$ is not small, it is $8\%$ instead of $13\%$.} \grev{It is}{A solution that treats the two regions together for profiles like that of Test~4 is}\gtag{new} left for future work.")
open(P,'wb').write(s.replace('\n',nl).encode('utf8'))
B=os.path.join(d,'datab.bib'); b=open(B,'rb').read(); nb=b'\r\n' if b'\r\n' in b else b'\n'
if b'ramot2026approach' not in b:
    e="""
@misc{ramot2026approach,
  title={How a radiation-driven shock approaches self-similarity},
  author={Ramot, Tal and Heizler, Shay I. and Krief, Menahem},
  note={in preparation},
  year={2026}
}
"""
    open(B,'ab').write((b'' if b.endswith(b'\n') else nb)+e.encode().replace(b'\n',nb))
print('ok',hashlib.md5(open(P,'rb').read()).hexdigest(),hashlib.md5(open(B,'rb').read()).hexdigest())
