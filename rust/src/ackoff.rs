//! Procedimiento de Ackoff: en cada paso se recorta una unidad en un conjunto de actividades que
//! corta todas las rutas críticas, el de menor coste. Réplica exacta de `ProjectGraph.ackoff`:
//! entre varios cortes del mismo coste gana el primero del producto cartesiano
//! `product(*filas)` (filas en el orden de la matriz de rutas, columnas por orden de actividad).
//! La búsqueda es ramificada con cota (el coste parcial no decrece), sin enumerar el producto.

/// Resultado: un conjunto de actividades por paso, duraciones y periodos disponibles finales.
pub struct AckoffRes {
    pub best: Vec<Vec<u32>>,
    pub dur: Vec<i64>,
    pub avail: Vec<i64>,
}

struct Busca<'a> {
    rows: &'a [Vec<u32>],
    cost: &'a [f64],
    chosen: Vec<bool>,
    stack: Vec<u32>,
    best_cost: f64,
    best: Vec<u32>,
    found: bool,
}

impl<'a> Busca<'a> {
    fn dfs(&mut self, depth: usize, partial: f64) {
        if self.found && partial >= self.best_cost {
            return;
        }
        if depth == self.rows.len() {
            self.found = true;
            self.best_cost = partial;
            self.best = self.stack.clone();
            return;
        }
        let rows = self.rows;
        for &a in &rows[depth] {
            let ai = a as usize;
            if self.chosen[ai] {
                // ya elegida: no añade coste
                self.dfs(depth + 1, partial);
            } else {
                self.chosen[ai] = true;
                self.stack.push(a);
                self.dfs(depth + 1, partial + self.cost[ai]);
                self.stack.pop();
                self.chosen[ai] = false;
            }
        }
    }
}

/// `routes`: actividades (índices crecientes) de cada ruta, en el orden de la matriz de rutas.
/// Duraciones, mínimas implícitas en `avail` (= d - dmin) y costes: enteros exactos (costes ≥ 0, `inf` permitido).
pub fn ackoff(
    routes: &[Vec<u32>],
    dur0: &[i64],
    avail0: &[i64],
    cost: &[f64],
    reduction: usize,
) -> AckoffRes {
    let mut dur = dur0.to_vec();
    let mut avail = avail0.to_vec();
    let mut best_all: Vec<Vec<u32>> = Vec::new();
    let n = dur.len();
    if routes.is_empty() {
        return AckoffRes { best: best_all, dur, avail };
    }
    let lens = |dur: &[i64]| -> Vec<i64> {
        routes.iter().map(|r| r.iter().map(|&a| dur[a as usize]).sum()).collect()
    };
    for _step in 0..reduction {
        if avail.iter().all(|&p| p == 0) {
            break;
        }
        let l = lens(&dur);
        let tau = *l.iter().max().unwrap();
        let mut rows: Vec<Vec<u32>> = Vec::new();
        let mut vacia = false;
        for (r, &len) in routes.iter().zip(l.iter()) {
            if len != tau {
                continue;
            }
            let f: Vec<u32> = r.iter().copied().filter(|&a| avail[a as usize] != 0).collect();
            if f.is_empty() {
                vacia = true;
                break;
            }
            rows.push(f);
        }
        if vacia {
            break;
        }
        let mut b = Busca {
            rows: &rows,
            cost,
            chosen: vec![false; n],
            stack: Vec::new(),
            best_cost: f64::INFINITY,
            best: Vec::new(),
            found: false,
        };
        b.dfs(0, 0.0);
        let mut sel = b.best;
        sel.sort_unstable();
        sel.dedup();
        for &a in &sel {
            avail[a as usize] -= 1;
            dur[a as usize] -= 1;
        }
        best_all.push(sel);
    }
    AckoffRes { best: best_all, dur, avail }
}
