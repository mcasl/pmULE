//! CPM con desfases (lags) sobre el DAG de Roy con nodos explicitos `start` y `finish`.
//! Arcos: start->i (disponibilidad `avail[i]`), j->finish (plazo de entrega `deliver[j]`, solo sumideros) y las
//! precedencias i->j con desfase `arc[k]` (k = posicion del arco en el CSR de predecesoras, ver `Project.arcs()`).
//! tau = ||R'·t + R_prec·l||_inf = longitud del camino mas largo start -> finish; sensibilidad = fraccion de rutas criticas
//! que pasan por el nudo/arco (conteo A·B sin enumerar rutas), igual que en `cpm.rs` sin desfases.
use crate::graph::Dag;

pub struct LagRes {
    pub es: Vec<f64>,
    pub ef: Vec<f64>,
    pub tau: f64,
    pub node_sens: Vec<f64>,
    pub arc_sens: Vec<f64>,
    pub avail_sens: Vec<f64>,
    pub deliver_sens: Vec<f64>,
    pub n_routes: f64,
}

fn tol(x: f64) -> f64 { 1e-9 * if x.abs() > 1.0 { x.abs() } else { 1.0 } }

/// Todos los vectores en indices TOPOLOGICOS (`arc` en orden del CSR de predecesoras).
pub fn cpm_lags(g: &Dag, t: &[f64], avail: &[f64], deliver: &[f64], arc: &[f64]) -> LagRes {
    let n = g.n;
    let mut es = vec![0.0; n];
    let mut ef = vec![0.0; n];
    for i in 0..n {
        let mut m = avail[i];
        for (k, &p) in g.preds(i).iter().enumerate() {
            let v = ef[p as usize] + arc[g.pptr[i] + k];
            if v > m { m = v; }
        }
        es[i] = m;
        ef[i] = m + t[i];
    }
    let mut tau = f64::NEG_INFINITY;
    for j in 0..n { if g.succs(j).is_empty() { let v = ef[j] + deliver[j]; if v > tau { tau = v; } } }
    if n == 0 { tau = 0.0; }
    // h[i]: camino mas largo desde EF[i] hasta finish
    let mut h = vec![0.0; n];
    for i in (0..n).rev() {
        if g.succs(i).is_empty() { h[i] = deliver[i]; continue; }
        let mut m = f64::NEG_INFINITY;
        for &s in g.succs(i) {
            let s = s as usize;
            let k = g.preds(s).iter().position(|&p| p as usize == i).unwrap();
            let v = arc[g.pptr[s] + k] + t[s] + h[s];
            if v > m { m = v; }
        }
        h[i] = m;
    }
    let tl = tol(tau);
    // A[i]: nº de caminos tensos start -> i ; B[i]: nº de caminos tensos i -> finish
    let mut a = vec![0.0f64; n];
    for i in 0..n {
        let mut c = if (avail[i] - es[i]).abs() <= tl { 1.0 } else { 0.0 };
        for (k, &p) in g.preds(i).iter().enumerate() {
            if (ef[p as usize] + arc[g.pptr[i] + k] - es[i]).abs() <= tl { c += a[p as usize]; }
        }
        a[i] = c;
    }
    let mut b = vec![0.0f64; n];
    for i in (0..n).rev() {
        if g.succs(i).is_empty() { b[i] = 1.0; continue; }
        let mut c = 0.0;
        for &s in g.succs(i) {
            let s = s as usize;
            let k = g.preds(s).iter().position(|&p| p as usize == i).unwrap();
            if (arc[g.pptr[s] + k] + t[s] + h[s] - h[i]).abs() <= tl { c += b[s]; }
        }
        b[i] = c;
    }
    let crit = |i: usize| (ef[i] + h[i] - tau).abs() <= tl;
    let mut total = 0.0;
    for j in 0..n { if g.succs(j).is_empty() && (ef[j] + deliver[j] - tau).abs() <= tl { total += a[j]; } }
    let mut node_sens = vec![0.0; n];
    let mut avail_sens = vec![0.0; n];
    let mut deliver_sens = vec![0.0; n];
    let mut arc_sens = vec![0.0; g.n_edges()];
    if total > 0.0 {
        for i in 0..n {
            if !crit(i) { continue; }
            node_sens[i] = a[i] * b[i] / total;
            if (avail[i] - es[i]).abs() <= tl { avail_sens[i] = b[i] / total; }
            if g.succs(i).is_empty() && (ef[i] + deliver[i] - tau).abs() <= tl { deliver_sens[i] = a[i] / total; }
            for (k, &p) in g.preds(i).iter().enumerate() {
                if (ef[p as usize] + arc[g.pptr[i] + k] - es[i]).abs() <= tl { arc_sens[g.pptr[i] + k] = a[p as usize] * b[i] / total; }
            }
        }
    }
    LagRes { es, ef, tau, node_sens, arc_sens, avail_sens, deliver_sens, n_routes: total }
}
