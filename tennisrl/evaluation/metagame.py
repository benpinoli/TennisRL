"""Finite policy-population zero-sum meta-game solver (restricted PSRO step)."""
import numpy as np


def solve_zero_sum(payoff):
    """Solve row maximin and column minimax on a complete finite payoff matrix.

    Payoffs are expected zero-sum utility, e.g. 2*P(win)-1 among decided
    points if unresolved rates are negligible. For empirical games,
    uncertainty and unresolved rates must be reported separately.
    """
    from scipy.optimize import linprog
    a=np.asarray(payoff,float)
    if a.ndim!=2 or min(a.shape)<1 or not np.all(np.isfinite(a)):
        raise ValueError("complete finite payoff matrix required")
    n,m=a.shape
    # Maximize guaranteed value v subject to A^T p >= v and sum(p)=1.
    row=linprog(np.r_[np.zeros(n),-1.],A_ub=np.column_stack((-a.T,np.ones(m))),b_ub=np.zeros(m),
                A_eq=np.array([np.r_[np.ones(n),0.]]),b_eq=np.array([1.]),
                bounds=[(0,None)]*n+[(None,None)],method="highs")
    # Column player minimizes value u subject to A q <= u.
    col=linprog(np.r_[np.zeros(m),1.],A_ub=np.column_stack((a,-np.ones(n))),b_ub=np.zeros(n),
                A_eq=np.array([np.r_[np.ones(m),0.]]),b_eq=np.array([1.]),
                bounds=[(0,None)]*m+[(None,None)],method="highs")
    if not row.success or not col.success:
        raise RuntimeError(f"metagame solve failed: {row.message}; {col.message}")
    p=np.maximum(0.,row.x[:-1]);p/=p.sum()
    q=np.maximum(0.,col.x[:-1]);q/=q.sum()
    lower=float((p@a).min());upper=float((a@q).max())
    return dict(row_mixture=p.tolist(),column_mixture=q.tolist(),value=float(p@a@q),
                guaranteed_value=lower,opponent_best_response_upper=upper,
                restricted_nash_gap=max(0.,upper-lower),
                row_payoff_vs_column_mixture=(a@q).tolist(),
                row_pure_worst_case=a.min(axis=1).tolist())


def solve_tournament(report,max_unresolved=.05):
    """Use an antisymmetric role-balanced tournament; reject incomplete data."""
    labels=report["policies"]
    matrix=np.asarray(report["win_rate_matrix"],float)
    if matrix.shape!=(len(labels),len(labels)):
        raise ValueError("invalid win-rate matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("complete tournament required; don't skip pairings")
    if not np.allclose(matrix+matrix.T,1.,atol=1e-7):
        raise ValueError("matrix must be complementary zero-sum scores")
    unresolved={name:row["unresolved"]/row["total"] for name,row in report.get("details",{}).items()}
    if any(v>max_unresolved for v in unresolved.values()):
        raise ValueError("unresolved fraction exceeds threshold; resolve before meta-game fit")
    result=solve_zero_sum(2*matrix-1)
    result.update(policies=labels,unresolved_fractions=unresolved,
                  row_distribution=dict(zip(labels,result["row_mixture"])),
                  column_distribution=dict(zip(labels,result["column_mixture"])),
                  warning="Restricted equilibrium over tested policies only, not true-game exploitability or a proof of Nash equilibrium in tennis.")
    return result
