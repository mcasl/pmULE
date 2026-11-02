//! DAG de actividades (AoN) con indices u32 en orden topologico y CSR de predecesoras y sucesoras.
use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub struct Dag {
    pub n: usize,
    pub pptr: Vec<usize>,
    pub pidx: Vec<u32>,
    pub sptr: Vec<usize>,
    pub sidx: Vec<u32>,
    /// indice topologico -> indice original (orden alfabetico de nombres en `Project`)
    pub orig: Vec<u32>,
}

impl Dag {
    /// `preds[i]` en indices topologicos: toda predecesora de i debe ser < i.
    pub fn new(preds: &[Vec<u32>], orig: Vec<u32>) -> Result<Dag, String> {
        let n = preds.len();
        let mut pptr = vec![0usize; n + 1];
        let mut pidx = Vec::new();
        let mut outdeg = vec![0usize; n];
        for (i, ps) in preds.iter().enumerate() {
            for &p in ps {
                if p as usize >= i {
                    return Err("las predecesoras deben tener indice menor (orden topologico)".into());
                }
                outdeg[p as usize] += 1;
                pidx.push(p);
            }
            pptr[i + 1] = pidx.len();
        }
        let mut sptr = vec![0usize; n + 1];
        for i in 0..n {
            sptr[i + 1] = sptr[i] + outdeg[i];
        }
        let mut fill = sptr.clone();
        let mut sidx = vec![0u32; pidx.len()];
        for i in 0..n {
            for &p in &pidx[pptr[i]..pptr[i + 1]] {
                sidx[fill[p as usize]] = i as u32;
                fill[p as usize] += 1;
            }
        }
        Ok(Dag { n, pptr, pidx, sptr, sidx, orig })
    }
    #[inline]
    pub fn preds(&self, i: usize) -> &[u32] {
        &self.pidx[self.pptr[i]..self.pptr[i + 1]]
    }
    #[inline]
    pub fn succs(&self, i: usize) -> &[u32] {
        &self.sidx[self.sptr[i]..self.sptr[i + 1]]
    }
    pub fn n_edges(&self) -> usize {
        self.pidx.len()
    }
    pub fn sinks(&self) -> Vec<usize> {
        (0..self.n).filter(|&i| self.sptr[i] == self.sptr[i + 1]).collect()
    }
    pub fn sources(&self) -> Vec<usize> {
        (0..self.n).filter(|&i| self.pptr[i] == self.pptr[i + 1]).collect()
    }
}

/// Orden topologico determinista: entre las disponibles se elige el de menor indice original.
/// Devuelve `Err(ciclo)` (indices originales) si hay ciclos.
pub fn topo_order(preds: &[Vec<u32>]) -> Result<Vec<u32>, Vec<u32>> {
    let n = preds.len();
    let mut indeg: Vec<usize> = preds.iter().map(|p| p.len()).collect();
    let mut succ: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (i, ps) in preds.iter().enumerate() {
        for &p in ps {
            succ[p as usize].push(i as u32);
        }
    }
    let mut heap: BinaryHeap<Reverse<u32>> = (0..n).filter(|&i| indeg[i] == 0).map(|i| Reverse(i as u32)).collect();
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(u)) = heap.pop() {
        order.push(u);
        for &v in &succ[u as usize] {
            indeg[v as usize] -= 1;
            if indeg[v as usize] == 0 {
                heap.push(Reverse(v));
            }
        }
    }
    if order.len() == n {
        return Ok(order);
    }
    // ciclo: desde un nodo restante, seguir predecesoras restantes hasta repetir
    let resto: Vec<bool> = indeg.iter().map(|&d| d > 0).collect();
    let start = (0..n).find(|&i| resto[i]).unwrap();
    let mut seen = vec![usize::MAX; n];
    let mut camino = Vec::new();
    let mut u = start;
    loop {
        if seen[u] != usize::MAX {
            let mut ciclo: Vec<u32> = camino[seen[u]..].iter().map(|&x| x as u32).collect();
            ciclo.reverse(); // seguimos predecesoras: invertir para ir en sentido de las flechas
            return Err(ciclo);
        }
        seen[u] = camino.len();
        camino.push(u);
        u = preds[u].iter().map(|&p| p as usize).find(|&p| resto[p]).unwrap();
    }
}
