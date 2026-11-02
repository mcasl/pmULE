//! Prototipo: `critical_mask` de RoyDAG (EF, LS y mascara de actividades criticas por bloques de replicas).
//! Mismas operaciones en coma flotante y en el mismo orden que pmule.RoyDAG.critical_mask -> resultado identico bit a bit.
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

fn core(n: usize, m: usize, indptr: &[i64], indices: &[i64], t: &[f64], block: usize) -> (Vec<bool>, Vec<f64>) {
    // sucesoras en CSR
    let mut outdeg = vec![0usize; n];
    for &p in indices { outdeg[p as usize] += 1; }
    let mut sptr = vec![0usize; n + 1];
    for i in 0..n { sptr[i + 1] = sptr[i] + outdeg[i]; }
    let mut fill = sptr.clone();
    let mut sidx = vec![0usize; indices.len()];
    for i in 0..n {
        for k in indptr[i] as usize..indptr[i + 1] as usize {
            let p = indices[k] as usize;
            sidx[fill[p]] = i;
            fill[p] += 1;
        }
    }
    let sinks: Vec<usize> = (0..n).filter(|&i| outdeg[i] == 0).collect();

    let mut mask = vec![false; n * m];
    let mut tau = vec![0f64; m];
    let mp = SendPtr(mask.as_mut_ptr());
    let tp = SendPtr(tau.as_mut_ptr());
    let nblocks = (m + block - 1) / block;

    (0..nblocks).into_par_iter().for_each_init(
        || (Vec::<f64>::new(), Vec::<f64>::new()),
        |(ef, ls), bi| {
            let (mp, tp) = (mp, tp);
            let a = bi * block;
            let b = (a + block).min(m);
            let w = b - a;
            ef.resize(n * w, 0.0);
            ls.resize(n * w, 0.0);
            // hacia delante: EF[i] = max_pred EF[p] + T[i]
            for i in 0..n {
                let ti = &t[i * m + a..i * m + b];
                let (before, rest) = ef.split_at_mut(i * w);
                let cur = &mut rest[..w];
                let ps = &indices[indptr[i] as usize..indptr[i + 1] as usize];
                if ps.is_empty() {
                    cur.copy_from_slice(ti);
                } else {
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
            let mut tb = vec![f64::NEG_INFINITY; w];
            for &s in &sinks {
                let row = &ef[s * w..s * w + w];
                for j in 0..w { if row[j] > tb[j] { tb[j] = row[j]; } }
            }
            // hacia atras: LS[i] = min_succ LS[s] - T[i] (sumideros: tau - T[i])
            for i in (0..n).rev() {
                let ti = &t[i * m + a..i * m + b];
                let (head, tail) = ls.split_at_mut((i + 1) * w);
                let cur = &mut head[i * w..];
                let ss = &sidx[sptr[i]..sptr[i + 1]];
                if ss.is_empty() {
                    for j in 0..w { cur[j] = tb[j] - ti[j]; }
                } else {
                    let s0 = ss[0] - i - 1;
                    cur.copy_from_slice(&tail[s0 * w..s0 * w + w]);
                    for &s in &ss[1..] {
                        let o = (s - i - 1) * w;
                        let src = &tail[o..o + w];
                        for j in 0..w { cur[j] = if src[j] < cur[j] { src[j] } else { cur[j] }; }
                    }
                    for j in 0..w { cur[j] -= ti[j]; }
                }
            }
            // holgura = (LS + T) - EF ~ 0
            let tol: Vec<f64> = tb.iter().map(|&x| 1e-9 * if x > 1.0 { x } else { 1.0 }).collect();
            for i in 0..n {
                let ti = &t[i * m + a..i * m + b];
                let l = &ls[i * w..i * w + w];
                let e = &ef[i * w..i * w + w];
                for j in 0..w {
                    let slack = (l[j] + ti[j]) - e[j];
                    unsafe { *mp.0.add(i * m + a + j) = slack < tol[j]; }
                }
            }
            for j in 0..w { unsafe { *tp.0.add(a + j) = tb[j]; } }
        },
    );
    (mask, tau)
}

/// critical_mask(pred_indptr, pred_indices, T, block=64) -> (mask (n, m) bool, tau (m,))
/// pred_* : CSR de predecesoras en orden topologico (cada predecesora de i tiene indice < i). T (n, m) float64 C-contiguo.
#[pyfunction]
#[pyo3(signature = (pred_indptr, pred_indices, t, block=64))]
fn critical_mask<'py>(
    py: Python<'py>,
    pred_indptr: PyReadonlyArray1<'py, i64>,
    pred_indices: PyReadonlyArray1<'py, i64>,
    t: PyReadonlyArray2<'py, f64>,
    block: usize,
) -> PyResult<(Bound<'py, PyArray2<bool>>, Bound<'py, PyArray1<f64>>)> {
    let shape = t.shape();
    let (n, m) = (shape[0], shape[1]);
    let ip = pred_indptr.as_slice()?;
    let ix = pred_indices.as_slice()?;
    let ts = t.as_slice()?;
    if ip.len() != n + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err("pred_indptr debe tener n+1 elementos"));
    }
    let block = block.max(1);
    let (mask, tau) = py.detach(|| core(n, m, ip, ix, ts, block));
    let mask = PyArray1::from_vec(py, mask).reshape([n, m])?;
    Ok((mask, PyArray1::from_vec(py, tau)))
}

#[pymodule]
fn pmule_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(critical_mask, m)?)?;
    Ok(())
}
