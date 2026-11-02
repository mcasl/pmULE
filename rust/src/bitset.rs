//! Matriz de bits n x n (filas = actividades) para clausuras transitivas.
use crate::graph::Dag;

pub struct BitMat {
    pub n: usize,
    pub w: usize,
    pub d: Vec<u64>,
}

impl BitMat {
    pub fn new(n: usize) -> BitMat {
        let w = (n + 63) / 64;
        BitMat { n, w, d: vec![0u64; n * w] }
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[u64] {
        &self.d[i * self.w..(i + 1) * self.w]
    }
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> bool {
        (self.d[i * self.w + j / 64] >> (j % 64)) & 1 == 1
    }
    pub fn count_row(&self, i: usize) -> usize {
        self.row(i).iter().map(|x| x.count_ones() as usize).sum()
    }
    pub fn bytes(n: usize) -> usize {
        n * ((n + 63) / 64) * 8
    }
    /// indices de los bits activos de una fila, de menor a mayor
    pub fn ones(row: &[u64]) -> Vec<u32> {
        let mut v = Vec::new();
        for (k, &word) in row.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let b = x.trailing_zeros();
                v.push((k * 64) as u32 + b);
                x &= x - 1;
            }
        }
        v
    }
}

/// Ancestros de cada nodo: fila i = OR sobre predecesoras p de (fila p | bit p). Un OR por arista.
pub fn closure(g: &Dag) -> BitMat {
    let mut m = BitMat::new(g.n);
    let w = m.w;
    for i in 0..g.n {
        let (before, rest) = m.d.split_at_mut(i * w);
        let cur = &mut rest[..w];
        for &p in g.preds(i) {
            let p = p as usize;
            let src = &before[p * w..p * w + w];
            for k in 0..w {
                cur[k] |= src[k];
            }
            cur[p / 64] |= 1u64 << (p % 64);
        }
    }
    m
}

/// Reduccion transitiva: predecesoras inmediatas = predecesoras directas que no son ancestros de otra predecesora.
pub fn reduce(g: &Dag, clo: &BitMat) -> Vec<Vec<u32>> {
    let w = clo.w;
    let mut out = Vec::with_capacity(g.n);
    let mut cover = vec![0u64; w];
    for i in 0..g.n {
        cover.iter_mut().for_each(|x| *x = 0);
        for &p in g.preds(i) {
            let r = clo.row(p as usize);
            for k in 0..w {
                cover[k] |= r[k];
            }
        }
        let mut keep: Vec<u32> = g.preds(i).iter().copied().filter(|&p| (cover[p as usize / 64] >> (p % 64)) & 1 == 0).collect();
        keep.sort_unstable();
        keep.dedup();
        out.push(keep);
    }
    out
}
