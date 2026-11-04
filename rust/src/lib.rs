//! pmule_rs: nucleo numerico de pmULE en Rust. Ver DISENO.md.
//! Convencion: los arrays que entran y salen estan en el orden ALFABETICO de nombres (`Project.names()`);
//! internamente todo va en indices topologicos y se permuta en la frontera.
mod ackoff;
mod bitset;
mod cpm;
mod fondahl_rs;
mod graph;
mod lags;
mod sgs;
mod simplify;

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;

use bitset::BitMat;
use cpm::Num;
use graph::Dag;

fn verr<T: std::fmt::Display>(e: T) -> PyErr { PyValueError::new_err(e.to_string()) }

#[pyclass]
struct Project {
    names: Vec<String>,
    ix: HashMap<String, u32>,
    dag: Dag,
    pos: Vec<u32>,
    clo: Option<BitMat>,
}

impl Project {
    fn to_topo<T: Copy>(&self, v: &[T]) -> Vec<T> { (0..self.dag.n).map(|i| v[self.dag.orig[i] as usize]).collect() }
    fn from_topo<T: Copy + Default>(&self, v: &[T]) -> Vec<T> {
        let mut out = vec![T::default(); self.dag.n];
        for i in 0..self.dag.n { out[self.dag.orig[i] as usize] = v[i]; }
        out
    }
    fn check_len(&self, len: usize, what: &str) -> PyResult<()> {
        if len != self.dag.n { return Err(verr(format!("{} debe tener {} elementos (uno por actividad), tiene {}", what, self.dag.n, len))); }
        Ok(())
    }
    fn check_sf(&self, start: &str, finish: &str) -> PyResult<()> {
        if start == finish { return Err(verr("start y finish deben ser distintos")); }
        if self.ix.contains_key(start) || self.ix.contains_key(finish) { return Err(verr("start/finish coincide con el nombre de una actividad: elige otros")); }
        Ok(())
    }
    fn names_of(&self, ids: &[u32]) -> Vec<String> { ids.iter().map(|&i| self.names[i as usize].clone()).collect() }
    fn cpm_dict<'py, T: Num + numpy::Element + Default + IntoPyObject<'py>>(&self, py: Python<'py>, t: &[T]) -> PyResult<Bound<'py, PyDict>> {
        self.check_len(t.len(), "t")?;
        let r = cpm::cpm::<T>(&self.dag, &self.to_topo(t));
        let d = PyDict::new(py);
        for (k, v) in [("es", &r.es), ("ef", &r.ef), ("ls", &r.ls), ("lf", &r.lf), ("total_float", &r.tf), ("free_float", &r.ff)] {
            d.set_item(k, PyArray1::from_vec(py, self.from_topo(v)))?;
        }
        d.set_item("tau", r.tau)?;
        Ok(d)
    }
    fn critical_routes_generic<T: Num + Default>(&self, t: &[T], limit: usize) -> PyResult<(Vec<u64>, Vec<u32>)> {
        self.check_len(t.len(), "t")?;
        let tt = self.to_topo(t);
        let r = cpm::cpm::<T>(&self.dag, &tt);
        let crit: Vec<bool> = (0..self.dag.n).map(|i| T::is_zero_slack(r.tf[i], r.tau)).collect();
        let g = &self.dag;
        cpm::enumerate_routes(g, &g.orig, limit, &|i| crit[i], &|u, v| T::is_zero_slack(r.es[v] - r.ef[u], r.tau)).map_err(verr)
    }
}

#[pymethods]
impl Project {
    /// Project(tabla, reducir=True): tabla {actividad: iterable de predecesoras}. Las predecesoras que no son claves se
    /// anaden como actividades sin predecesoras. `reducir` calcula la reduccion transitiva (predecesoras inmediatas).
    #[new]
    #[pyo3(signature = (table, reducir=true))]
    fn new(table: &Bound<'_, PyDict>, reducir: bool) -> PyResult<Self> {
        let mut raw: Vec<(String, Vec<String>)> = Vec::new();
        for (k, v) in table.iter() {
            let key: String = k.extract()?;
            let mut ps = Vec::new();
            for x in v.try_iter()? { ps.push(x?.extract::<String>()?); }
            raw.push((key, ps));
        }
        let mut names: Vec<String> = raw.iter().flat_map(|(k, ps)| std::iter::once(k.clone()).chain(ps.iter().cloned())).collect();
        names.sort(); names.dedup();
        let ix: HashMap<String, u32> = names.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        let n = names.len();
        let mut preds: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (k, ps) in &raw {
            let i = ix[k] as usize;
            for p in ps { preds[i].push(ix[p]); }
        }
        for p in preds.iter_mut() { p.sort_unstable(); p.dedup(); }
        for (i, p) in preds.iter().enumerate() {
            if p.contains(&(i as u32)) { return Err(verr(format!("La tabla de precedencias contiene un ciclo: {} → {}. Revisa las prelaciones: ninguna actividad puede preceder(se) a sí misma.", names[i], names[i]))); }
        }
        let order = graph::topo_order(&preds).map_err(|c| {
            let mut s: Vec<String> = c.iter().map(|&i| names[i as usize].clone()).collect();
            s.push(s[0].clone());
            verr(format!("La tabla de precedencias contiene un ciclo: {}. Revisa las prelaciones: ninguna actividad puede preceder(se) a sí misma.", s.join(" → ")))
        })?;
        let mut pos = vec![0u32; n];
        for (t, &o) in order.iter().enumerate() { pos[o as usize] = t as u32; }
        let mut ptopo: Vec<Vec<u32>> = order.iter().map(|&o| { let mut v: Vec<u32> = preds[o as usize].iter().map(|&p| pos[p as usize]).collect(); v.sort_unstable(); v }).collect();
        let mut dag = Dag::new(&ptopo, order.clone()).map_err(verr)?;
        let mut clo = None;
        if reducir {
            if BitMat::bytes(n) > 8usize << 30 { return Err(verr("n demasiado grande para la clausura transitiva en memoria (usa reducir=False)")); }
            let c = bitset::closure(&dag);
            ptopo = bitset::reduce(&dag, &c);
            dag = Dag::new(&ptopo, order).map_err(verr)?;
            clo = Some(c);
        }
        Ok(Project { names, ix, dag, pos, clo })
    }

    #[getter] fn n(&self) -> usize { self.dag.n }
    #[getter] fn n_edges(&self) -> usize { self.dag.n_edges() }
    fn names(&self) -> Vec<String> { self.names.clone() }
    fn index(&self, name: &str) -> PyResult<u32> { self.ix.get(name).copied().ok_or_else(|| verr(format!("actividad desconocida: {}", name))) }

    /// Predecesoras inmediatas (reduccion transitiva): {actividad: [predecesoras ordenadas]}.
    fn immediate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for o in 0..self.dag.n {
            let i = self.pos[o] as usize;
            let mut v: Vec<u32> = self.dag.preds(i).iter().map(|&p| self.dag.orig[p as usize]).collect();
            v.sort_unstable();
            d.set_item(&self.names[o], self.names_of(&v))?;
        }
        Ok(d)
    }
    /// Predecesoras distantes (todos los ancestros) de una actividad, ordenadas por nombre.
    fn distant(&self, name: &str) -> PyResult<Vec<String>> {
        let c = self.clo.as_ref().ok_or_else(|| verr("construido con reducir=False: no hay clausura"))?;
        let i = self.pos[self.index(name)? as usize] as usize;
        let mut v: Vec<u32> = BitMat::ones(c.row(i)).iter().map(|&p| self.dag.orig[p as usize]).collect();
        v.sort_unstable();
        Ok(self.names_of(&v))
    }
    /// Matriz booleana (n x n) en orden alfabetico: [i, j] = la actividad j es predecesora (distante) de i.
    fn distant_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let c = self.clo.as_ref().ok_or_else(|| verr("construido con reducir=False: no hay clausura"))?;
        let n = self.dag.n; let mut out = vec![false; n * n];
        for i in 0..n { let o = self.dag.orig[i] as usize; for p in BitMat::ones(c.row(i)) { out[o * n + self.dag.orig[p as usize] as usize] = true; } }
        PyArray1::from_vec(py, out).reshape([n, n])
    }
    /// Numero de predecesoras distantes de cada actividad.
    fn n_ancestors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let c = self.clo.as_ref().ok_or_else(|| verr("construido con reducir=False: no hay clausura"))?;
        let v: Vec<u64> = (0..self.dag.n).map(|i| c.count_row(i) as u64).collect();
        Ok(PyArray1::from_vec(py, self.from_topo(&v)))
    }

    // ------------------------------------------------------------------ nodos start/finish explicitos y desfases
    /// Actividades sin predecesoras (las que cuelgan de `start`), en orden alfabetico.
    fn sources(&self) -> Vec<String> {
        let mut v: Vec<u32> = self.dag.sources().iter().map(|&i| self.dag.orig[i]).collect(); v.sort_unstable(); self.names_of(&v)
    }
    /// Actividades sin sucesoras (las que llegan a `finish`), en orden alfabetico.
    fn sinks(&self) -> Vec<String> {
        let mut v: Vec<u32> = self.dag.sinks().iter().map(|&i| self.dag.orig[i]).collect(); v.sort_unstable(); self.names_of(&v)
    }
    /// Nudos del grafo de Roy con inicio y fin explicitos: [start, actividades (alfabetico)..., finish].
    #[pyo3(signature = (start="start", finish="finish"))]
    fn nodes(&self, start: &str, finish: &str) -> PyResult<Vec<String>> {
        self.check_sf(start, finish)?;
        let mut v = vec![start.to_string()]; v.extend(self.names.iter().cloned()); v.push(finish.to_string()); Ok(v)
    }
    /// Precedencias del Roy reducido (sin start/finish) en el orden de los desfases `arc` de `cpm_lags`.
    fn arcs(&self) -> Vec<(String, String)> {
        let g = &self.dag; let mut v = Vec::with_capacity(g.n_edges());
        for i in 0..g.n { for &p in g.preds(i) { v.push((self.names[g.orig[p as usize] as usize].clone(), self.names[g.orig[i] as usize].clone())); } }
        v
    }
    /// Arcos del Roy con nodos explicitos: (start, fuente)..., precedencias (orden de `arcs`)..., (sumidero, finish)...
    #[pyo3(signature = (start="start", finish="finish"))]
    fn edges(&self, start: &str, finish: &str) -> PyResult<Vec<(String, String)>> {
        self.check_sf(start, finish)?;
        let mut v: Vec<(String, String)> = self.sources().into_iter().map(|a| (start.to_string(), a)).collect();
        v.extend(self.arcs());
        v.extend(self.sinks().into_iter().map(|a| (a, finish.to_string())));
        Ok(v)
    }
    /// CPM con desfases. `avail[i]`: desfase del arco start->i (solo fuentes); `deliver[j]`: arco j->finish (solo sumideros);
    /// `arc[k]`: desfase de la k-esima precedencia de `arcs()`. Todo opcional (ceros). tau = longitud del camino mas largo
    /// start->finish = ||R'·t + R_prec·l||_inf; sensibilidades = fraccion de rutas criticas por nudo/arco (sin enumerar rutas).
    #[pyo3(signature = (t, avail=None, deliver=None, arc=None))]
    fn cpm_lags<'py>(&self, py: Python<'py>, t: PyReadonlyArray1<'py, f64>, avail: Option<PyReadonlyArray1<'py, f64>>,
                     deliver: Option<PyReadonlyArray1<'py, f64>>, arc: Option<PyReadonlyArray1<'py, f64>>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.dag.n;
        let ts = t.as_slice()?; self.check_len(ts.len(), "t")?;
        let get = |x: &Option<PyReadonlyArray1<'py, f64>>, len: usize, what: &str| -> PyResult<Vec<f64>> {
            match x { None => Ok(vec![0.0; len]), Some(a) => { let s = a.as_slice()?; if s.len() != len { return Err(verr(format!("{what}: longitud {} en vez de {len}", s.len()))); } Ok(s.to_vec()) } }
        };
        let av = self.to_topo(&get(&avail, n, "avail")?);
        let de = self.to_topo(&get(&deliver, n, "deliver")?);
        let ar = get(&arc, self.dag.n_edges(), "arc")?;
        for i in 0..n {
            if av[i] != 0.0 && !self.dag.preds(i).is_empty() { return Err(verr(format!("avail de '{}': solo las actividades sin predecesoras cuelgan de start", self.names[self.dag.orig[i] as usize]))); }
            if de[i] != 0.0 && !self.dag.succs(i).is_empty() { return Err(verr(format!("deliver de '{}': solo las actividades sin sucesoras llegan a finish", self.names[self.dag.orig[i] as usize]))); }
        }
        let tt = self.to_topo(ts);
        let r = py.detach(|| lags::cpm_lags(&self.dag, &tt, &av, &de, &ar));
        let d = PyDict::new(py);
        d.set_item("tau", r.tau)?;
        d.set_item("n_routes", r.n_routes)?;
        d.set_item("es", PyArray1::from_vec(py, self.from_topo(&r.es)))?;
        d.set_item("ef", PyArray1::from_vec(py, self.from_topo(&r.ef)))?;
        d.set_item("node_sensitivity", PyArray1::from_vec(py, self.from_topo(&r.node_sens)))?;
        d.set_item("avail_sensitivity", PyArray1::from_vec(py, self.from_topo(&r.avail_sens)))?;
        d.set_item("deliver_sensitivity", PyArray1::from_vec(py, self.from_topo(&r.deliver_sens)))?;
        d.set_item("arc_sensitivity", PyArray1::from_vec(py, r.arc_sens))?;
        Ok(d)
    }

    /// CPM de una instancia con duraciones reales: es, ef, ls, lf, total_float, free_float (arrays) y tau.
    fn cpm<'py>(&self, py: Python<'py>, t: PyReadonlyArray1<'py, f64>) -> PyResult<Bound<'py, PyDict>> { self.cpm_dict::<f64>(py, t.as_slice()?) }
    /// Igual con duraciones enteras (exacto).
    fn cpm_int<'py>(&self, py: Python<'py>, t: PyReadonlyArray1<'py, i64>) -> PyResult<Bound<'py, PyDict>> { self.cpm_dict::<i64>(py, t.as_slice()?) }

    /// Sensibilidad d tau / d t_i de una instancia (fraccion de rutas criticas por actividad) y tau, sin enumerar rutas.
    fn sensitivity<'py>(&self, py: Python<'py>, t: PyReadonlyArray1<'py, f64>) -> PyResult<(Bound<'py, PyArray1<f64>>, f64)> {
        let ts = t.as_slice()?; self.check_len(ts.len(), "t")?;
        let s = cpm::batch_sensitivity(&self.dag, ts, 1, 1);
        Ok((PyArray1::from_vec(py, s.sens_sum), s.tau[0]))
    }

    /// tau de cada columna de T (n x m, C-contiguo, filas en orden alfabetico).
    #[pyo3(signature = (t, block=64))]
    fn batch_tau<'py>(&self, py: Python<'py>, t: PyReadonlyArray2<'py, f64>, block: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let m = t.shape()[1]; self.check_len(t.shape()[0], "T (filas)")?; let ts = t.as_slice()?;
        let tau = py.detach(|| cpm::batch_tau(&self.dag, ts, m, block.max(1)));
        Ok(PyArray1::from_vec(py, tau))
    }
    /// (mascara de criticidad n x m, tau m) para cada columna de T.
    #[pyo3(signature = (t, block=64))]
    fn batch_critical_mask<'py>(&self, py: Python<'py>, t: PyReadonlyArray2<'py, f64>, block: usize)
        -> PyResult<(Bound<'py, PyArray2<bool>>, Bound<'py, PyArray1<f64>>)> {
        let (n, m) = (t.shape()[0], t.shape()[1]); self.check_len(n, "T (filas)")?; let ts = t.as_slice()?;
        let (mask, tau) = py.detach(|| cpm::batch_critical_mask(&self.dag, ts, m, block.max(1)));
        Ok((PyArray1::from_vec(py, mask).reshape([n, m])?, PyArray1::from_vec(py, tau)))
    }
    /// Monte Carlo sin rutas: dict(tau (m,), sensibilidad_media (n,), indice_de_criticidad (n,)) para las columnas de T.
    #[pyo3(signature = (t, block=64))]
    fn batch_sensitivity<'py>(&self, py: Python<'py>, t: PyReadonlyArray2<'py, f64>, block: usize) -> PyResult<Bound<'py, PyDict>> {
        let (n, m) = (t.shape()[0], t.shape()[1]); self.check_len(n, "T (filas)")?; let ts = t.as_slice()?;
        let s = py.detach(|| cpm::batch_sensitivity(&self.dag, ts, m, block.max(1)));
        let d = PyDict::new(py);
        let mf = m.max(1) as f64;
        d.set_item("tau", PyArray1::from_vec(py, s.tau))?;
        d.set_item("sensitivity_mean", PyArray1::from_vec(py, s.sens_sum.iter().map(|x| x / mf).collect()))?;
        d.set_item("criticality_index", PyArray1::from_vec(py, s.crit_sum.iter().map(|x| x / mf).collect()))?;
        Ok(d)
    }
    /// Criticidad blanda para un vector t y varios beta: (crit n x m, tau_beta m).
    #[pyo3(signature = (t, betas, block=16))]
    fn soft_criticality<'py>(&self, py: Python<'py>, t: PyReadonlyArray1<'py, f64>, betas: PyReadonlyArray1<'py, f64>, block: usize)
        -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
        let ts = t.as_slice()?; self.check_len(ts.len(), "t")?; let bs = betas.as_slice()?;
        if bs.iter().any(|&b| b < 0.0) { return Err(verr("beta debe ser >= 0")); }
        let m = bs.len();
        let (c, tau) = py.detach(|| cpm::soft_criticality(&self.dag, ts, bs, block.max(1)));
        Ok((PyArray1::from_vec(py, c).reshape([self.dag.n, m])?, PyArray1::from_vec(py, tau)))
    }

    /// (rutas desde el origen a cada actividad, rutas de cada actividad al final, numero total de rutas).
    fn route_counts<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, f64) {
        let (a, b, t) = cpm::route_counts(&self.dag);
        (PyArray1::from_vec(py, self.from_topo(&a)), PyArray1::from_vec(py, self.from_topo(&b)), t)
    }
    /// Todas las rutas origen->final en CSR (indptr, indices en orden alfabetico), ordenadas lexicograficamente por nombres.
    #[pyo3(signature = (limit=5_000_000))]
    fn routes<'py>(&self, py: Python<'py>, limit: usize) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<u32>>)> {
        let g = &self.dag;
        let (p, i) = py.detach(|| cpm::enumerate_routes(g, &g.orig, limit, &|_| true, &|_, _| true)).map_err(verr)?;
        Ok((PyArray1::from_vec(py, p), PyArray1::from_vec(py, i)))
    }
    /// Rutas criticas (CSR como `routes`), con duraciones reales / enteras.
    #[pyo3(signature = (t, limit=5_000_000))]
    fn critical_routes<'py>(&self, py: Python<'py>, t: PyReadonlyArray1<'py, f64>, limit: usize) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<u32>>)> {
        let (p, i) = self.critical_routes_generic::<f64>(t.as_slice()?, limit)?;
        Ok((PyArray1::from_vec(py, p), PyArray1::from_vec(py, i)))
    }
    #[pyo3(signature = (t, limit=5_000_000))]
    fn critical_routes_int<'py>(&self, py: Python<'py>, t: PyReadonlyArray1<'py, i64>, limit: usize) -> PyResult<(Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<u32>>)> {
        let (p, i) = self.critical_routes_generic::<i64>(t.as_slice()?, limit)?;
        Ok((PyArray1::from_vec(py, p), PyArray1::from_vec(py, i)))
    }

    /// Planificacion en paralelo con recursos (como pmule._planificar_paralelo).
    /// dur (n,) int64; demand (n, K) f64; limit (K, W) f64; horizon. Devuelve dict(start, fin, trace) con
    /// trace = [(periodo, indice_actividad, empieza, mascara_de_recursos_que_bloquean)].
    #[pyo3(signature = (dur, demand, limit, horizon, trace=false, ls=None))]
    fn sgs_parallel<'py>(&self, py: Python<'py>, dur: PyReadonlyArray1<'py, i64>, demand: PyReadonlyArray2<'py, f64>, limit: PyReadonlyArray2<'py, f64>,
                         horizon: i64, trace: bool, ls: Option<PyReadonlyArray1<'py, i64>>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.dag.n; let ds = dur.as_slice()?; self.check_len(ds.len(), "dur")?;
        let k = demand.shape()[1]; if demand.shape()[0] != n || limit.shape()[0] != k { return Err(verr("demand debe ser (n, K) y limit (K, W)")); }
        if k > 64 { return Err(verr("maximo 64 recursos")); }
        let w = limit.shape()[1];
        let dem_topo: Vec<f64> = { let dm = demand.as_slice()?; (0..n).flat_map(|i| { let o = self.dag.orig[i] as usize; dm[o * k..o * k + k].to_vec() }).collect() };
        let (dt, ls, ls_in) = (self.to_topo(ds), limit.as_slice()?, ls);
        let ls_topo: Option<Vec<i64>> = match &ls_in { Some(a) => { let v = a.as_slice()?; self.check_len(v.len(), "ls")?; Some(self.to_topo(v)) } None => None };
        let r = py.detach(|| sgs::sgs_parallel(&self.dag, &dt, &dem_topo, k, ls, w, horizon, &self.dag.orig, ls_topo.as_deref(), trace)).map_err(verr)?;
        let d = PyDict::new(py);
        d.set_item("start", PyArray1::from_vec(py, self.from_topo(&r.start)))?;
        d.set_item("fin", PyArray1::from_vec(py, self.from_topo(&r.fin)))?;
        let tr: Vec<(i64, u32, bool, u64)> = r.trace.iter().map(|&(p, a, e, m)| (p, self.dag.orig[a as usize], e, m)).collect();
        d.set_item("trace", tr)?;
        d.set_item("carga", PyArray1::from_vec(py, r.carga).reshape([k, w])?)?;
        d.set_item("order", r.order.iter().map(|&a| self.dag.orig[a as usize]).collect::<Vec<u32>>())?;
        Ok(d)
    }
    /// Lote de replicas con recursos: D (n, m) int64 -> (duracion con recursos (m,), inicios (n, m)).
    fn sgs_batch<'py>(&self, py: Python<'py>, d: PyReadonlyArray2<'py, i64>, demand: PyReadonlyArray2<'py, f64>, limit: PyReadonlyArray2<'py, f64>, horizon: i64)
        -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray2<i64>>)> {
        let n = self.dag.n; let m = d.shape()[1]; self.check_len(d.shape()[0], "D (filas)")?;
        let k = demand.shape()[1]; if demand.shape()[0] != n || limit.shape()[0] != k { return Err(verr("demand debe ser (n, K) y limit (K, W)")); }
        if k > 64 { return Err(verr("maximo 64 recursos")); }
        let w = limit.shape()[1];
        let dem_topo: Vec<f64> = { let dm = demand.as_slice()?; (0..n).flat_map(|i| { let o = self.dag.orig[i] as usize; dm[o * k..o * k + k].to_vec() }).collect() };
        let (ds, ls) = (d.as_slice()?, limit.as_slice()?);
        let (t, s) = py.detach(|| sgs::sgs_batch(&self.dag, ds, m, &dem_topo, k, ls, w, horizon, &self.dag.orig)).map_err(verr)?;
        Ok((PyArray1::from_vec(py, t), PyArray1::from_vec(py, s).reshape([n, m])?))
    }
    /// Candidatos de un paso de crashing con recursos: dur0 (n,) int64; red (C, n) int64 (reducciones acumuladas);
    /// base y extra (n, K) f64; tope (K,); limit (K, W); horizon. Devuelve (duracion con recursos (C,), factible (C,)).
    fn sgs_candidates<'py>(&self, py: Python<'py>, dur0: PyReadonlyArray1<'py, i64>, red: PyReadonlyArray2<'py, i64>, base: PyReadonlyArray2<'py, f64>,
                           extra: PyReadonlyArray2<'py, f64>, tope: PyReadonlyArray1<'py, f64>, limit: PyReadonlyArray2<'py, f64>, horizon: i64)
        -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<bool>>)> {
        let n = self.dag.n; self.check_len(dur0.shape()[0], "dur0")?;
        let c = red.shape()[0]; if red.shape()[1] != n { return Err(verr("red debe ser (C, n)")); }
        let k = base.shape()[1];
        if base.shape()[0] != n || extra.shape() != base.shape() || limit.shape()[0] != k || tope.shape()[0] != k { return Err(verr("base y extra deben ser (n, K), tope (K,) y limit (K, W)")); }
        if k > 64 { return Err(verr("maximo 64 recursos")); }
        let w = limit.shape()[1];
        let (d0, rd, bs, ex, tp, lm) = (dur0.as_slice()?, red.as_slice()?, base.as_slice()?, extra.as_slice()?, tope.as_slice()?, limit.as_slice()?);
        let (t, ok) = py.detach(|| sgs::sgs_candidates(&self.dag, d0, c, rd, bs, ex, k, tp, lm, w, horizon, &self.dag.orig));
        Ok((PyArray1::from_vec(py, t), PyArray1::from_vec(py, ok)))
    }
}

/// Operaciones aceptadas por `_simplify_local`: [(0 contraer | 1 eliminar, u, v)] con nudos 0..nn.
/// `sin_atajos` (opcional, por defecto falso): no admite operaciones que creen caminos que saltan una actividad.
#[pyfunction]
#[pyo3(signature = (nn, edges, sin_atajos=false))]
fn simplify_ops(py: Python<'_>, nn: usize, edges: Vec<(u32, u32, String)>, sin_atajos: bool) -> PyResult<Vec<(u8, u32, u32)>> {
    py.detach(|| simplify::simplify_ops(nn, &edges, sin_atajos)).map_err(verr)
}

/// Fondahl/Elmaghraby: [(cola, cabeza, actividad)], [(cola, cabeza)] (ficticias) a partir de las predecesoras inmediatas.
#[pyfunction]
fn fondahl(py: Python<'_>, preds: Vec<Vec<u32>>) -> PyResult<(Vec<(u32, u32, u32)>, Vec<(u32, u32)>)> {
    py.detach(|| fondahl_rs::fondahl(&preds)).map_err(verr)
}

/// Procedimiento de Ackoff completo (ver `ackoff.rs`). Devuelve (cortes por paso, duraciones, periodos disponibles).
#[pyfunction]
#[pyo3(name = "ackoff")]
fn ackoff_py(
    py: Python<'_>,
    routes: Vec<Vec<u32>>,
    dur: Vec<i64>,
    avail: Vec<i64>,
    cost: Vec<f64>,
    reduction: usize,
) -> PyResult<(Vec<Vec<u32>>, Vec<i64>, Vec<i64>)> {
    if dur.len() != avail.len() || dur.len() != cost.len() {
        return Err(PyValueError::new_err("dur, avail y cost deben tener la misma longitud"));
    }
    if routes.iter().any(|r| r.iter().any(|&a| a as usize >= dur.len())) {
        return Err(PyValueError::new_err("índice de actividad fuera de rango"));
    }
    if cost.iter().any(|c| c.is_nan() || *c < 0.0) {
        return Err(PyValueError::new_err("los costes deben ser >= 0 (inf permitido)"));
    }
    let r = py.detach(|| ackoff::ackoff(&routes, &dur, &avail, &cost, reduction));
    Ok((r.best, r.dur, r.avail))
}

/// Igual que `ackoff`, pero con las rutas en CSR (`indptr` de longitud R+1 e `indices` con las actividades de cada
/// ruta, en el orden en que deben considerarse). Evita construir en Python la lista de listas.
#[pyfunction]
#[pyo3(name = "ackoff_csr")]
fn ackoff_csr_py<'py>(
    py: Python<'py>,
    indptr: PyReadonlyArray1<'py, i64>,
    indices: PyReadonlyArray1<'py, i64>,
    dur: Vec<i64>,
    avail: Vec<i64>,
    cost: Vec<f64>,
    reduction: usize,
) -> PyResult<(Vec<Vec<u32>>, Vec<i64>, Vec<i64>)> {
    if dur.len() != avail.len() || dur.len() != cost.len() {
        return Err(PyValueError::new_err("dur, avail y cost deben tener la misma longitud"));
    }
    let ptr = indptr.as_slice()?;
    let idx = indices.as_slice()?;
    if ptr.is_empty() || ptr[0] != 0 || ptr.windows(2).any(|w| w[1] < w[0]) || ptr[ptr.len() - 1] as usize != idx.len() {
        return Err(PyValueError::new_err("indptr no es un CSR válido"));
    }
    if idx.iter().any(|&a| a < 0 || a as usize >= dur.len()) {
        return Err(PyValueError::new_err("índice de actividad fuera de rango"));
    }
    if cost.iter().any(|c| c.is_nan() || *c < 0.0) {
        return Err(PyValueError::new_err("los costes deben ser >= 0 (inf permitido)"));
    }
    let routes: Vec<Vec<u32>> = ptr.windows(2).map(|w| idx[w[0] as usize..w[1] as usize].iter().map(|&a| a as u32).collect()).collect();
    let r = py.detach(|| ackoff::ackoff(&routes, &dur, &avail, &cost, reduction));
    Ok((r.best, r.dur, r.avail))
}

#[pymodule]
fn pmule_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Project>()?;
    m.add_function(wrap_pyfunction!(simplify_ops, m)?)?;
    m.add_function(wrap_pyfunction!(ackoff_py, m)?)?;
    m.add_function(wrap_pyfunction!(ackoff_csr_py, m)?)?;
    m.add_function(wrap_pyfunction!(fondahl, m)?)?;
    Ok(())
}
