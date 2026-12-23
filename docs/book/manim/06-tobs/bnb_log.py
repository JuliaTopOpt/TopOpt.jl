"""Run the TOBS binary subproblem of iteration 30 (see figures._knapsack_data)
with HiGHS's log switched on, to record the branch-and-bound progress
(incumbent, best bound, gap versus time). Prints the raw HiGHS log."""
import sys
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from tobs_data import Cantilever, target, run

TL = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
m, h = run(maxiter=31)
x = h["x"][30]
c, dc, vol, dv, rho = m.analyze(x)
dg = target(vol, 0.5, 0.01, 0.01)
n, beta = x.size, 0.1
solid = x > 0.5
A = np.array([dv, (~solid).astype(float), solid.astype(float)])
lb = [-np.inf, -np.inf, solid.sum() - beta * n]
ub = [dg + dv @ x, beta * n, np.inf]
print("LPVALUE", flush=True)
res = milp(c=dc, constraints=LinearConstraint(A, lb, ub), integrality=np.ones(n), bounds=Bounds(0, 1),
           options={"time_limit": TL, "disp": True})
print("RESULT", res.status, res.message, res.fun, getattr(res, "mip_gap", None), getattr(res, "mip_dual_bound", None), flush=True)
