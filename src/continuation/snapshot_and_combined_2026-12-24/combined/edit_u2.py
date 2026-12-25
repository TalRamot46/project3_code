P='/home/claude/w/new_u/approach_to_self_similarity.tex'; s=open(P,encoding='utf8').read()
def R(a,b):
    global s; assert s.count(a)==1,(s.count(a),a[:80]); s=s.replace(a,b)
R(r"The rule of Ref.~\onlinecite{ramot2026generalized}, with the fitted coefficient $0.25$, is thus explained.",
  r"The rule of Ref.~\onlinecite{ramot2026generalized}, with the fitted coefficient $0.25$, is thus explained. In Test~3 the calculated coefficient is $0.17$, and the fit gives $0.18$. Transport adds to this lag. At 2~ns the calculation gives $0.8$, $1.8$ and $2.2$ further percentage points in Tests~1, 5 and~6, and the simulations give $0.8$, $1.9$ and $2.4$. If the bath of Eq.~\eqref{eq:bath} is corrected to the solution of the Milne problem, $b=1.066$, this part is reduced by $53$--$63\%$. The rest is due to the finite depth.")
R(r"The enthalpy returns between a fifth (Test~4) and all (Tests~2 and~6) of the momentum jump.",
  r"The enthalpy returns between a fifth (Test~4) and all (Tests~2 and~6) of the momentum jump. At 2~ns the pressure $p_+$ exceeds $p_f$ by $1.1$--$1.5\%$ in Tests~1, 5 and~6, compared with $1$--$2\%$ in the one-temperature simulations of Ref.~\onlinecite{ramot2026generalized}. In Test~4 the excess is $8\%$ instead of $13\%$. The shock mass is reduced by $0.6$--$0.7$ times the patching parameter of Ref.~\onlinecite{ramot2026generalized} in Tests~1, 5 and~6.")
open(P,'w',encoding='utf8').write(s)
