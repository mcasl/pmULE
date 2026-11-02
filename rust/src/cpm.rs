//! CPM: una instancia (generico f64 / i64) y lotes de replicas por bloques de columnas (rayon).
//! Convenciones: T es (n x m) C-contiguo con filas en indices ORIGINALES; los kernels leen la fila `g.orig[i]`.
use crate::graph::Dag;
use rayon::prelude::*;
use std::ops::{Add, Sub};

#[derive(Clone, Copy)]
pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

pub trait Num: Copy + PartialOrd + Add<Output = Self> + Sub<Output = Self> + Send + Sync {
    fn zero() -> Self;
    /// holgura "nula": exacta para enteros, tolerancia relativa 1e-9 para f64
    fn is_zero_slack(slack: Self, scale: Self) -> bool;
}
impl Num for f64 {
    fn zero() -> f64 { 0.0 }
    fn is_zero_slack(s: f64, scale: f64) -> bool { s < 1e-9 * if scale > 1.0 { scale } else { 1.0 } }
}
impl Num for i64 {
    fn zero() -> i64 { 0 }
    fn is_zero_slack(s: i64, _scale: i64) -> bool { s == 0 }
}

pub struct Cpm<T> {
    pub es: Vec<T>, pub ef: Vec<T>, pub ls: Vec<T>, pub lf: Vec<T>, pub tf: Vec<T>, pub ff: Vec<T>,
    pub tau: T,
}

/// CPM de una instancia. `t` en indices TOPOLOGICOS. Resultado en indices topologicos.
pub fn cpm<T: Num>(g: &Dag, t: &[T]) -> Cpm<T> {
    let n = g.n;
    let mut es = vec![T::zero(); n];
    let mut ef = vec![T::zero(); n];
    for i in 0..n {
        let mut m = T::zero();
        for &p in g.preds(i) { if ef[p as usize] > m { m = ef[p as usize]; } }
        es[i] = m;
        ef[i] = m + t[i];
    }
    let mut tau = T::zero();
    for i in 0..n { if g.succs(i).is_empty() && ef[i] > tau { tau = ef[i]; } }
    let mut lf = vec![tau; n];
    let mut ff = vec![T::zero(); n];
    for i in (0..n).rev() {
        let ss = g.succs(i);
        if ss.is_empty() { lf[i] = tau; ff[i] = tau - ef[i]; continue; }
        let mut m = lf[ss[0] as usize] - t[ss[0] as usize];
        let mut e = es[ss[0] as usize];
        for &s in &ss[1..] {
            let v = lf[s as usize] - t[s as usize];
            if v < m { m = v; }
            if es[s as usize] < e { e = es[s as usize]; }
        }
        lf[i] = m;
        ff[i] = e - ef[i];
    }
    let ls: Vec<T> = (0..n).map(|i| lf[i] - t[i]).collect();
    let tf: Vec<T> = (0..n).map(|i| ls[i] - es[i]).collect();
    Cpm { es, ef, ls, lf, tf, ff, tau }
}

// ------------------------------------------------------------------ bloques de columnas
fn forward_block(g: &Dag, t: &[f64], m: usize, a: usize, w: usize, ef: &mut [f64]) {
    for i in 0..g.n {
        let r = g.orig[i] as usize * m + a;
        let ti = &t[r..r + w];
        let (before, rest) = ef.split_at_mut(i * w);
        let cur = &mut rest[..w];
        let ps = g.preds(i);
        if ps.is_empty() { cur.copy_from_slice(ti); continue; }
        let p0 = ps[0] as usize;
        cur.copy_from_slice(&before[p0 * w..p0 * w + w]);
        for &q in &ps[1..] {
            let q = q as usize;
            let src = &before[q * w..q * w + w];
            for j in 0..w { cur[j] = if src[j] > cur[j] { src[j] } else { cur[j] }; }
        }
        for j in 0..w { cur[j] += ti[j]; }
    }
}

fn tau_block(g: &Dag, ef: &[f64], w: usize, tb: &mut [f64]) {
    tb.iter_mut().for_each(|x| *x = f64::NEG_INFINITY);
    for s in g.sinks() {
        let row = &ef[s * w..s * w + w];
        for j in 0..w { if row[j] > tb[j] { tb[j] = row[j]; } }
    }
}

fn backward_block(g: &Dag, t: &[f64], m: usize, a: usize, w: usize, tb: &[f64], ls: &mut [f64]) {
    for i in (0..g.n).rev() {
        let r = g.orig[i] as usize * m + a;
        let ti = &t[r..r + w];
        let (head, tail) = ls.split_at_mut((i + 1) * w);
        let cur = &mut head[i * w..];
        let ss = g.succs(i);
        if ss.is_empty() { for j in 0..w { cur[j] = tb[j] - ti[j]; } continue; }
        let s0 = ss[0] as usize - i - 1;
        cur.copy_from_slice(&tail[s0 * w..s0 * w + w]);
        for &s in &ss[1..] {
            let o = (s as usize - i - 1) * w;
            let src = &tail[o..o + w];
            for j in 0..w { cur[j] = if src[j] < cur[j] { src[j] } else { cur[j] }; }
        }
        for j in 0..w { cur[j] -= ti[j]; }
    }
}

#[inline]
fn tol_of(x: f64) -> f64 { 1e-9 * if x > 1.0 { x } else { 1.0 } }

/// tau de cada replica (solo pasada hacia delante).
pub fn batch_tau(g: &Dag, t: &[f64], m: usize, block: usize) -> Vec<f64> {
    let mut tau = vec![0f64; m];
    let tp = SendPtr(tau.as_mut_ptr());
    let nb = (m + block - 1) / block;
    (0..nb).into_par_iter().for_each_init(Vec::<f64>::new, |ef, bi| {
        let tp = tp;
        let a = bi * block; let w = (a + block).min(m) - a;
        ef.resize(g.n * w, 0.0);
        forward_block(g, t, m, a, w, ef);
        let mut tb = vec![0f64; w];
        tau_block(g, ef, w, &mut tb);
        for j in 0..w { unsafe { *tp.0.add(a + j) = tb[j]; } }
    });
    tau
}

/// Mascara de actividades criticas (n x m, filas en indices originales) y tau.
pub fn batch_critical_mask(g: &Dag, t: &[f64], m: usize, block: usize) -> (Vec<bool>, Vec<f64>) {
    let n = g.n;
    let mut mask = vec![false; n * m];
    let mut tau = vec![0f64; m];
    let (mp, tp) = (SendPtr(mask.as_mut_ptr()), SendPtr(tau.as_mut_ptr()));
    let nb = (m + block - 1) / block;
    (0..nb).into_par_iter().for_each_init(|| (Vec::<f64>::new(), Vec::<f64>::new()), |(ef, ls), bi| {
        let (mp, tp) = (mp, tp);
        let a = bi * block; let w = (a + block).min(m) - a;
        ef.resize(n * w, 0.0); ls.resize(n * w, 0.0);
        forward_block(g, t, m, a, w, ef);
        let mut tb = vec![0f64; w];
        tau_block(g, ef, w, &mut tb);
        backward_block(g, t, m, a, w, &tb, ls);
        let tol: Vec<f64> = tb.iter().map(|&x| tol_of(x)).collect();
        for i in 0..n {
            let o = g.orig[i] as usize;
            let ti = &t[o * m + a..o * m + a + w];
            for j in 0..w {
                let slack = (ls[i * w + j] + ti[j]) - ef[i * w + j];
                unsafe { *mp.0.add(o * m + a + j) = slack < tol[j]; }
            }
        }
        for j in 0..w { unsafe { *tp.0.add(a + j) = tb[j]; } }
    });
    (mask, tau)
}

pub struct Sens { pub tau: Vec<f64>, pub sens_sum: Vec<f64>, pub crit_sum: Vec<f64> }

/// tau y, por actividad (indices originales), la SUMA sobre replicas de
///  - la sensibilidad d tau / d t_i = fraccion de rutas criticas que pasan por i (sin enumerar rutas), y
///  - el indicador de criticidad (holgura nula).
pub fn batch_sensitivity(g: &Dag, t: &[f64], m: usize, block: usize) -> Sens {
    let n = g.n;
    let mut tau = vec![0f64; m];
    let tp = SendPtr(tau.as_mut_ptr());
    let nb = (m + block - 1) / block;
    let (sens_sum, crit_sum) = (0..nb).into_par_iter().map(|bi| {
        let tp = tp;
        let a = bi * block; let w = (a + block).min(m) - a;
        let mut ef = vec![0f64; n * w]; let mut ls = vec![0f64; n * w];
        forward_block(g, t, m, a, w, &mut ef);
        let mut tb = vec![0f64; w];
        tau_block(g, &ef, w, &mut tb);
        backward_block(g, t, m, a, w, &tb, &mut ls);
        let tol: Vec<f64> = tb.iter().map(|&x| tol_of(x)).collect();
        let mut crit = vec![false; n * w];
        for i in 0..n {
            let o = g.orig[i] as usize;
            for j in 0..w { crit[i * w + j] = ((ls[i * w + j] + t[o * m + a + j]) - ef[i * w + j]) < tol[j]; }
        }
        // ca[i]: rutas criticas desde una fuente hasta i (arcos "ajustados": EF[p] = ES[i])
        let mut ca = vec![0f64; n * w];
        for i in 0..n {
            let o = g.orig[i] as usize;
            let ps = g.preds(i);
            let (before, rest) = ca.split_at_mut(i * w);
            let cur = &mut rest[..w];
            if ps.is_empty() { for j in 0..w { if crit[i * w + j] { cur[j] = 1.0; } } continue; }
            for &p in ps {
                let p = p as usize;
                for j in 0..w {
                    if crit[i * w + j] {
                        let es_i = ef[i * w + j] - t[o * m + a + j];
                        if ef[p * w + j] + tol[j] >= es_i { cur[j] += before[p * w + j]; }
                    }
                }
            }
        }
        // cb[i]: rutas criticas desde i hasta un sumidero
        let mut cb = vec![0f64; n * w];
        for i in (0..n).rev() {
            let ss = g.succs(i);
            let (head, tail) = cb.split_at_mut((i + 1) * w);
            let cur = &mut head[i * w..];
            if ss.is_empty() { for j in 0..w { if crit[i * w + j] { cur[j] = 1.0; } } continue; }
            for &s in ss {
                let s = s as usize;
                let os = g.orig[s] as usize;
                let sr = &tail[(s - i - 1) * w..(s - i - 1) * w + w];
                for j in 0..w {
                    if crit[i * w + j] {
                        let es_s = ef[s * w + j] - t[os * m + a + j];
                        if ef[i * w + j] + tol[j] >= es_s { cur[j] += sr[j]; }
                    }
                }
            }
        }
        let mut nc = vec![0f64; w];
        for s in g.sinks() { for j in 0..w { nc[j] += ca[s * w + j]; } }
        let mut sens = vec![0f64; n]; let mut cs = vec![0f64; n];
        for i in 0..n {
            let o = g.orig[i] as usize;
            for j in 0..w {
                if crit[i * w + j] { cs[o] += 1.0; }
                if nc[j] > 0.0 { sens[o] += ca[i * w + j] * cb[i * w + j] / nc[j]; }
            }
        }
        for j in 0..w { unsafe { *tp.0.add(a + j) = tb[j]; } }
        (sens, cs)
    }).reduce(|| (vec![0f64; n], vec![0f64; n]), |(mut s1, mut c1), (s2, c2)| {
        for i in 0..n { s1[i] += s2[i]; c1[i] += c2[i]; }
        (s1, c1)
    });
    Sens { tau, sens_sum, crit_sum }
}

#[inline]
fn lse_inplace(vals: &mut [f64]) -> f64 {
    let mx = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if mx == f64::NEG_INFINITY { return mx; }
    mx + vals.iter().map(|v| (v - mx).exp()).sum::<f64>().ln()
}

/// Criticidad blanda (softmax sobre rutas) para un vector t (indices ORIGINALES) y varios beta (columnas).
/// Devuelve (crit n x m con filas en indices originales, tau_beta m). Replica RoyDAG.soft_criticality.
pub fn soft_criticality(g: &Dag, t: &[f64], betas: &[f64], block: usize) -> (Vec<f64>, Vec<f64>) {
    let n = g.n; let m = betas.len();
    let mut crit = vec![0f64; n * m]; let mut tau = vec![0f64; m];
    let (cp, tp) = (SendPtr(crit.as_mut_ptr()), SendPtr(tau.as_mut_ptr()));
    let nb = (m + block - 1) / block;
    (0..nb).into_par_iter().for_each(|bi| {
        let (cp, tp) = (cp, tp);
        let a = bi * block; let w = (a + block).min(m) - a;
        let mut la = vec![0f64; n * w]; let mut lb = vec![0f64; n * w];
        let mut buf: Vec<f64> = Vec::new();
        for i in 0..n {
            let ti = t[g.orig[i] as usize];
            let ps = g.preds(i);
            for j in 0..w {
                let wi = ti * betas[a + j];
                la[i * w + j] = if ps.is_empty() { wi } else {
                    buf.clear(); for &p in ps { buf.push(la[p as usize * w + j]); }
                    wi + lse_inplace(&mut buf)
                };
            }
        }
        for i in (0..n).rev() {
            let ss = g.succs(i);
            for j in 0..w {
                lb[i * w + j] = if ss.is_empty() { 0.0 } else {
                    buf.clear();
                    for &s in ss { let s = s as usize; buf.push(t[g.orig[s] as usize] * betas[a + j] + lb[s * w + j]); }
                    lse_inplace(&mut buf)
                };
            }
        }
        let sinks = g.sinks();
        for j in 0..w {
            buf.clear(); for &s in &sinks { buf.push(la[s * w + j]); }
            let logz = lse_inplace(&mut buf);
            let beta = betas[a + j];
            unsafe { *tp.0.add(a + j) = if beta > 0.0 { logz / beta } else { f64::NAN }; }
            for i in 0..n {
                let v = (la[i * w + j] + lb[i * w + j] - logz).exp();
                let v = if v < 0.0 { 0.0 } else if v > 1.0 { 1.0 } else { v };
                unsafe { *cp.0.add(g.orig[i] as usize * m + a + j) = v; }
            }
        }
    });
    (crit, tau)
}

// ------------------------------------------------------------------ rutas
/// (a, b, n_rutas): rutas fuente->i, i->sumidero (f64) y total.
pub fn route_counts(g: &Dag) -> (Vec<f64>, Vec<f64>, f64) {
    let n = g.n;
    let mut a = vec![0f64; n]; let mut b = vec![0f64; n];
    for i in 0..n { a[i] = if g.preds(i).is_empty() { 1.0 } else { g.preds(i).iter().map(|&p| a[p as usize]).sum() }; }
    for i in (0..n).rev() { b[i] = if g.succs(i).is_empty() { 1.0 } else { g.succs(i).iter().map(|&s| b[s as usize]).sum() }; }
    let total = g.sinks().iter().map(|&s| a[s]).sum();
    (a, b, total)
}

/// Enumera rutas fuente->sumidero (CSR en indices originales) visitando sucesoras por `rank` (orden alfabetico):
/// la salida queda ordenada lexicograficamente por nombres. `ok_node(i)` / `ok_edge(i, s)` restringen el subgrafo.
/// Error si hay mas de `limit` rutas.
pub fn enumerate_routes(g: &Dag, rank: &[u32], limit: usize, ok_node: &dyn Fn(usize) -> bool, ok_edge: &dyn Fn(usize, usize) -> bool)
    -> Result<(Vec<u64>, Vec<u32>), String> {
    let n = g.n;
    let mut succ_sorted: Vec<Vec<u32>> = (0..n).map(|i| g.succs(i).to_vec()).collect();
    for s in succ_sorted.iter_mut() { s.sort_by_key(|&x| rank[x as usize]); }
    let mut srcs = g.sources(); srcs.sort_by_key(|&x| rank[x]);
    let mut indptr = vec![0u64]; let mut indices: Vec<u32> = Vec::new();
    let mut path: Vec<usize> = Vec::new();
    let mut cursor: Vec<usize> = Vec::new();
    let mut count = 0usize;
    for &s0 in &srcs {
        if !ok_node(s0) { continue; }
        path.clear(); cursor.clear(); path.push(s0); cursor.push(0);
        while let Some(&u) = path.last() {
            let ss = &succ_sorted[u];
            let c = *cursor.last().unwrap();
            if ss.is_empty() {
                count += 1;
                if count > limit { return Err(format!("hay mas de {} rutas", limit)); }
                for &x in &path { indices.push(g.orig[x]); }
                indptr.push(indices.len() as u64);
                path.pop(); cursor.pop();
                continue;
            }
            let mut advanced = false;
            let mut c = c;
            while c < ss.len() {
                let v = ss[c] as usize; c += 1;
                if ok_node(v) && ok_edge(u, v) {
                    *cursor.last_mut().unwrap() = c;
                    path.push(v); cursor.push(0);
                    advanced = true;
                    break;
                }
            }
            if !advanced { path.pop(); cursor.pop(); }
        }
    }
    Ok((indptr, indices))
}
