//! Planificador en paralelo (sin interrupciones) con varios recursos: replica exacta de pmule._planificar_paralelo.
//! Prioridad: menor LS (CPM sin recursos), menor duracion, nombre. Todo en indices TOPOLOGICOS.
use crate::cpm::{cpm, SendPtr};
use crate::graph::Dag;
use rayon::prelude::*;

pub struct Sgs {
    pub start: Vec<i64>,
    pub fin: Vec<i64>,
    /// (periodo 1-based, actividad, empieza?, mascara de recursos que bloquean)
    pub trace: Vec<(i64, u32, bool, u64)>,
    /// carga acumulada por recurso y periodo (K x width)
    pub carga: Vec<f64>,
    /// actividades en el orden en que se planifican (como el orden de insercion de los diccionarios de Python)
    pub order: Vec<u32>,
}

/// `dem`: n x K (fila = actividad); `limit`: K x width (width >= horizonte + max duracion + 1).
pub fn sgs_parallel(g: &Dag, dur: &[i64], dem: &[f64], k: usize, limit: &[f64], width: usize, horizon: i64,
                    rank: &[u32], ls: Option<&[i64]>, want_trace: bool) -> Result<Sgs, String> {
    let n = g.n;
    let ls_own;
    let ls = match ls { Some(l) => l, None => { ls_own = cpm::<i64>(g, dur).ls; &ls_own } };
    let mut prior: Vec<u32> = (0..n as u32).collect();
    prior.sort_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        (ls[a], dur[a], rank[a]).cmp(&(ls[b], dur[b], rank[b]))
    });
    let mut carga = vec![0f64; k * width];
    let mut start = vec![0i64; n]; let mut fin = vec![i64::MAX; n];
    let mut cnt: Vec<usize> = (0..n).map(|i| g.preds(i).len()).collect();
    let mut ready = vec![0i64; n];
    let mut pending = prior;
    let mut done = vec![false; n];
    let mut trace = Vec::new();
    let mut order: Vec<u32> = Vec::with_capacity(n);
    let mut t: i64 = 0;
    while !pending.is_empty() {
        if t > horizon { return Err("Error: el proyecto no es factible con los límites de recursos indicados".into()); }
        let elig: Vec<u32> = pending.iter().copied().filter(|&a| cnt[a as usize] == 0 && ready[a as usize] <= t).collect();
        for a in elig {
            let au = a as usize; let d = dur[au];
            let (s, e) = (t as usize, ((t + d) as usize).min(width));
            let mut sched = false;
            if d == 0 { start[au] = t; fin[au] = t; sched = true; }
            else {
                let mut mask = 0u64;
                for r in 0..k {
                    let dm = dem[au * k + r];
                    let row = &limit[r * width..(r + 1) * width]; let cr = &carga[r * width..(r + 1) * width];
                    if (s..e).any(|c| cr[c] + dm > row[c] + 1e-9) { mask |= 1u64 << r; }
                }
                if mask == 0 {
                    for r in 0..k { let dm = dem[au * k + r]; for c in s..e { carga[r * width + c] += dm; } }
                    start[au] = t; fin[au] = t + d; sched = true;
                    if want_trace { trace.push((t + 1, a, true, 0)); }
                } else if want_trace { trace.push((t + 1, a, false, mask)); }
            }
            if sched {
                done[au] = true; order.push(a);
                for &sc in g.succs(au) {
                    let sc = sc as usize; cnt[sc] -= 1;
                    if fin[au] > ready[sc] { ready[sc] = fin[au]; }
                }
            }
        }
        pending.retain(|&a| !done[a as usize]);
        t += 1;
    }
    Ok(Sgs { start, fin, trace, carga, order })
}

/// Lote de replicas (D: n x m i64 con filas en indices ORIGINALES). Devuelve (duracion con recursos por replica,
/// inicios n x m en indices originales). Error si alguna replica es infactible.
pub fn sgs_batch(g: &Dag, d: &[i64], m: usize, dem: &[f64], k: usize, limit: &[f64], width: usize, horizon: i64,
                 rank: &[u32]) -> Result<(Vec<i64>, Vec<i64>), String> {
    let n = g.n;
    let mut tmk = vec![0i64; m]; let mut starts = vec![0i64; n * m];
    let (tp, sp) = (SendPtr(tmk.as_mut_ptr()), SendPtr(starts.as_mut_ptr()));
    let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    (0..m).into_par_iter().for_each(|r| {
        let (tp, sp) = (tp, sp);
        let dur: Vec<i64> = (0..n).map(|i| d[g.orig[i] as usize * m + r]).collect();
        match sgs_parallel(g, &dur, dem, k, limit, width, horizon, rank, None, false) {
            Ok(s) => {
                let mx = s.fin.iter().copied().max().unwrap_or(0);
                unsafe { *tp.0.add(r) = mx; for i in 0..n { *sp.0.add(g.orig[i] as usize * m + r) = s.start[i]; } }
            }
            Err(e) => { *err.lock().unwrap() = Some(e); }
        }
    });
    if let Some(e) = err.into_inner().unwrap() { return Err(e); }
    Ok((tmk, starts))
}

/// Candidatos de un paso de `crashing_recursos`: `red` (c x n, indices ORIGINALES) son las reducciones acumuladas de cada
/// candidato; duracion = dur0 - red y demanda = base + extra * red (n x k, originales). Un candidato es infactible si alguna
/// demanda supera `tope` (k) o el planificador no cabe en el horizonte. Devuelve (duracion con recursos, factible) por
/// candidato, calculados en paralelo con la misma rutina que `sgs_parallel` (prioridad por LS del CPM sin recursos).
pub fn sgs_candidates(g: &Dag, dur0: &[i64], c: usize, red: &[i64], base: &[f64], extra: &[f64], k: usize, tope: &[f64],
                      limit: &[f64], width: usize, horizon: i64, rank: &[u32]) -> (Vec<i64>, Vec<bool>) {
    let n = g.n;
    let res: Vec<(i64, bool)> = (0..c).into_par_iter().map(|r| {
        let mut dur = vec![0i64; n]; let mut dem = vec![0f64; n * k];
        for i in 0..n {
            let o = g.orig[i] as usize; let rd = red[r * n + o];
            dur[i] = dur0[o] - rd;
            let rf = rd as f64;
            for j in 0..k { dem[i * k + j] = base[o * k + j] + extra[o * k + j] * rf; }
        }
        if (0..n * k).any(|x| dem[x] > tope[x % k]) { return (0, false); }
        match sgs_parallel(g, &dur, &dem, k, limit, width, horizon, rank, None, false) {
            Ok(s) => (s.fin.iter().copied().max().unwrap_or(0), true),
            Err(_) => (0, false),
        }
    }).collect();
    (res.iter().map(|x| x.0).collect(), res.iter().map(|x| x.1).collect())
}
