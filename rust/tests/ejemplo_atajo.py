import sys, itertools; sys.path.insert(0, "../../src"); sys.path.insert(0, "/tmp/pmule_rs_wheel")
from pmule import ProjectGraph
import pmule_rs
nombres = "ABCDEF"
best = None
for n in range(3, 7):
    nm = nombres[:n]
    pares = [(i, j) for j in range(n) for i in range(j)]
    for mask in range(1 << len(pares)):
        tabla = {a: set() for a in nm}
        for k, (i, j) in enumerate(pares):
            if mask >> k & 1: tabla[nm[j]].add(nm[i])
        P = pmule_rs.Project(tabla)
        if len(P.immediate()) != n: continue
        pg = ProjectGraph.from_dict_of_sets(tabla, simplify=True)
        R = pg.path_matrix(dummies=False)
        filas = {frozenset(c for c in R.columns if R.loc[r, c]) for r in R.index}
        ip, ind = P.routes(); mias = {frozenset(P.names()[i] for i in ind[ip[k]:ip[k+1]]) for k in range(len(ip)-1)}
        if filas != mias:
            print("n=", n, "tabla:", {k: sorted(v) for k, v in tabla.items() if v}); print(" inmediatas:", {k: v for k, v in P.immediate().items() if v})
            print(" rutas DAG :", sorted(sorted(s) for s in mias)); print(" filas de R:", sorted(sorted(s) for s in filas))
            print(" ficticias:", pg.dummies, "| arcos:", [(u, v, d["activity"]) for u, v, d in pg.pert_graph.edges(data=True)])
            sys.exit()
print("ninguno hasta n=6")
