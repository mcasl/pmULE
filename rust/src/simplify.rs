//! Simplificacion de ficticias del grafo de flechas: motor de decisiones de `pmule._simplify_local`.
//! Devuelve la LISTA DE OPERACIONES aceptadas (contraer u en v / eliminar el arco u->v), en el mismo orden que
//! Python; Python las reproduce con las mismas llamadas de networkx, de modo que el grafo final (orden de nodos y
//! arcos incluido) es identico. Ver el docstring de `_simplify_local` para la idea (conjuntos A(n) como bitsets).
//! Con `sin_atajos` el conjunto de cada nudo es D(n) (ultima actividad real de algun camino): un arco real aporta
//! solo su propio bit, no el conjunto de su cola; el resto del algoritmo es el mismo (ver `or_edge`).
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

struct Edge { t: u32, h: u32, real: bool, bit: u32, alive: bool }

struct S {
    w: usize,
    e: Vec<Edge>,
    name: Vec<String>,
    map: HashMap<(u32, u32), u32>,
    out: Vec<Vec<u32>>,
    inn: Vec<Vec<u32>>,
    real_out: Vec<u32>,
    alive_n: Vec<bool>,
    pos: Vec<u32>,
    a: Vec<Vec<u64>>,
    /// modo `sin_atajos`: D(n) en lugar de A(n)
    d: bool,
}

/// Aporte del arco `e` a su cabeza, dado el conjunto `src` de su cola. En modo A, `src` mas la actividad si es real;
/// en modo D (`d`), un arco real aporta solo su actividad y una ficticia, `src`.
fn or_edge(acc: &mut [u64], src: &[u64], e: &Edge, d: bool) {
    if !(d && e.real) { for (x, y) in acc.iter_mut().zip(src) { *x |= *y; } }
    if e.real { acc[(e.bit >> 6) as usize] |= 1u64 << (e.bit & 63); }
}

impl S {
    fn eid(&self, t: u32, h: u32) -> u32 { self.map[&(t, h)] }

    fn detach(&mut self, id: u32) {
        let (t, h) = (self.e[id as usize].t, self.e[id as usize].h);
        self.out[t as usize].retain(|&x| x != id);
        self.inn[h as usize].retain(|&x| x != id);
        if self.map.get(&(t, h)) == Some(&id) { self.map.remove(&(t, h)); }
    }
    fn attach(&mut self, id: u32) {
        let (t, h) = (self.e[id as usize].t, self.e[id as usize].h);
        self.out[t as usize].push(id);
        self.inn[h as usize].push(id);
        self.map.insert((t, h), id);
    }

    fn recompute_pos(&mut self) -> Result<(), String> {
        let nn = self.alive_n.len();
        let mut indeg: Vec<usize> = (0..nn).map(|n| if self.alive_n[n] { self.inn[n].len() } else { 0 }).collect();
        let mut cola: Vec<u32> = (0..nn as u32).filter(|&n| self.alive_n[n as usize] && indeg[n as usize] == 0).collect();
        let mut k = 0u32;
        let total = self.alive_n.iter().filter(|&&x| x).count();
        while let Some(n) = cola.pop() {
            self.pos[n as usize] = k; k += 1;
            for &id in &self.out[n as usize] {
                let h = self.e[id as usize].h as usize;
                indeg[h] -= 1;
                if indeg[h] == 0 { cola.push(h as u32); }
            }
        }
        if (k as usize) != total { return Err("el grafo de flechas tiene un ciclo".into()); }
        Ok(())
    }

    fn propagate_growth(&self, seeds: HashMap<u32, Vec<u64>>) -> Option<HashMap<u32, Vec<u64>>> {
        let mut new: HashMap<u32, Vec<u64>> = HashMap::new();
        let mut heap = BinaryHeap::new();
        for (n, val) in seeds {
            if val != self.a[n as usize] { heap.push(Reverse((self.pos[n as usize], n))); new.insert(n, val); }
        }
        while let Some(Reverse((_, n))) = heap.pop() {
            if self.real_out[n as usize] > 0 { return None; }
            let vn = new[&n].clone();
            for &id in &self.out[n as usize] {
                let ed = &self.e[id as usize];
                let s = ed.h;
                let mut val = match new.get(&s) { Some(x) => x.clone(), None => self.a[s as usize].clone() };
                let antes_ptr = val.clone();
                or_edge(&mut val, &vn, ed, self.d);
                if val != antes_ptr {
                    if !new.contains_key(&s) { heap.push(Reverse((self.pos[s as usize], s))); }
                    new.insert(s, val);
                }
            }
        }
        Some(new)
    }

    fn fit_merged(&mut self, u: u32, v: u32) -> Result<(), String> {
        let pos_u = self.pos[u as usize];
        for x in [self.pos[v as usize], pos_u] {
            let ok_p = self.inn[v as usize].iter().all(|&id| self.pos[self.e[id as usize].t as usize] < x);
            let ok_s = ok_p && self.out[v as usize].iter().all(|&id| x < self.pos[self.e[id as usize].h as usize]);
            if ok_s { self.pos[v as usize] = x; return Ok(()); }
        }
        self.recompute_pos()
    }

    fn try_contract(&mut self, u: u32, v: u32) -> Result<bool, String> {
        let (uu, vv) = (u as usize, v as usize);
        // (a) ningun arco real de u puede chocar con uno existente de v
        for &id in &self.inn[uu] {
            let p = self.e[id as usize].t;
            if self.map.contains_key(&(p, v)) && self.e[id as usize].real { return Ok(false); }
        }
        for &id in &self.out[uu] {
            let w = self.e[id as usize].h;
            if w != v && self.map.contains_key(&(v, w)) && self.e[id as usize].real { return Ok(false); }
        }
        // (b) otro camino u ~> v: ciclo
        let mut stack: Vec<u32> = self.out[uu].iter().map(|&id| self.e[id as usize].h).filter(|&w| w != v).collect();
        let mut seen: HashSet<u32> = stack.iter().copied().collect();
        while let Some(n) = stack.pop() {
            if n == v { return Ok(false); }
            for &id in &self.out[n as usize] {
                let s = self.e[id as usize].h;
                if !seen.contains(&s) && self.pos[s as usize] <= self.pos[vv] { seen.insert(s); stack.push(s); }
            }
        }
        // (c) semantica
        let mut seeds: HashMap<u32, Vec<u64>> = HashMap::new();
        for &id in &self.out[uu] {
            let ed = &self.e[id as usize];
            if ed.h == v { continue; }
            if !ed.real {
                let mut cur = match seeds.get(&ed.h) { Some(x) => x.clone(), None => self.a[ed.h as usize].clone() };
                for (x, y) in cur.iter_mut().zip(&self.a[vv]) { *x |= *y; }
                seeds.insert(ed.h, cur);
            } else if self.a[uu] != self.a[vv] { return Ok(false); }
        }
        let new = match self.propagate_growth(seeds) { Some(x) => x, None => return Ok(false) };
        // aceptar: fundir u en v
        let en: Vec<u32> = self.inn[uu].clone();
        let sa: Vec<u32> = self.out[uu].clone();
        for &id in en.iter().chain(sa.iter()) { self.detach(id); }
        for &id in &en {
            let p = self.e[id as usize].t;
            if self.map.contains_key(&(p, v)) { self.e[id as usize].alive = false; }
            else { self.e[id as usize].h = v; self.attach(id); }
        }
        for &id in &sa {
            let w = self.e[id as usize].h;
            if w == v { self.e[id as usize].alive = false; continue; }
            if self.map.contains_key(&(v, w)) { self.e[id as usize].alive = false; }
            else {
                self.e[id as usize].t = v; self.attach(id);
                if self.e[id as usize].real { self.real_out[vv] += 1; }
            }
        }
        // los arcos reales de u que salian de u ya no cuentan en u
        self.real_out[uu] = 0;
        for (n, val) in new { self.a[n as usize] = val; }
        self.a[uu].clear();
        self.alive_n[uu] = false;
        self.fit_merged(u, v)?;
        Ok(true)
    }

    fn try_remove(&mut self, u: u32, v: u32) -> bool {
        if self.out[u as usize].len() < 2 || self.inn[v as usize].len() < 2 { return false; }
        let mut new: HashMap<u32, Vec<u64>> = HashMap::new();
        let mut queued: HashSet<u32> = HashSet::new();
        queued.insert(v);
        let mut heap = BinaryHeap::new();
        heap.push(Reverse((self.pos[v as usize], v)));
        while let Some(Reverse((_, n))) = heap.pop() {
            let mut val = vec![0u64; self.w];
            for &id in &self.inn[n as usize] {
                let ed = &self.e[id as usize];
                if ed.t == u && n == v { continue; }
                let base = match new.get(&ed.t) { Some(x) => x, None => &self.a[ed.t as usize] };
                or_edge(&mut val, base, ed, self.d);
            }
            if val == self.a[n as usize] { continue; }
            if self.real_out[n as usize] > 0 { return false; }
            new.insert(n, val);
            for &id in &self.out[n as usize] {
                let s = self.e[id as usize].h;
                if queued.insert(s) { heap.push(Reverse((self.pos[s as usize], s))); }
            }
        }
        let id = self.eid(u, v);
        self.detach(id);
        self.e[id as usize].alive = false;
        for (n, val) in new { self.a[n as usize] = val; }
        true
    }
}

/// `edges`: (cola, cabeza, nombre) en cualquier orden; nudos 0..nn. Devuelve [(0 = contraer u en v | 1 = eliminar u->v, u, v)].
pub fn simplify_ops(nn: usize, edges: &[(u32, u32, String)], sin_atajos: bool) -> Result<Vec<(u8, u32, u32)>, String> {
    let mut reales: Vec<&str> = edges.iter().filter(|e| !e.2.starts_with('@')).map(|e| e.2.as_str()).collect();
    reales.sort_unstable();
    let bit_de: HashMap<&str, u32> = reales.iter().enumerate().map(|(i, &s)| (s, i as u32)).collect();
    let w = (reales.len() + 63) / 64 + 1;
    let mut s = S { w, e: Vec::with_capacity(edges.len()), name: Vec::with_capacity(edges.len()), map: HashMap::with_capacity(edges.len()),
        out: vec![Vec::new(); nn], inn: vec![Vec::new(); nn], real_out: vec![0; nn], alive_n: vec![true; nn], pos: vec![0; nn], a: vec![vec![0u64; w]; nn], d: sin_atajos };
    for (t, h, nombre) in edges {
        let real = !nombre.starts_with('@');
        let id = s.e.len() as u32;
        if s.map.contains_key(&(*t, *h)) { return Err("arcos paralelos".into()); }
        s.e.push(Edge { t: *t, h: *h, real, bit: if real { bit_de[nombre.as_str()] } else { 0 }, alive: true });
        s.name.push(nombre.clone());
        s.attach(id);
        if real { s.real_out[*t as usize] += 1; }
    }
    s.recompute_pos()?;
    let mut orden: Vec<u32> = (0..nn as u32).collect();
    orden.sort_by_key(|&n| s.pos[n as usize]);
    for &n in &orden {
        let mut acc = vec![0u64; w];
        for &id in &s.inn[n as usize] {
            let ed = &s.e[id as usize];
            or_edge(&mut acc, &s.a[ed.t as usize], ed, s.d);
        }
        s.a[n as usize] = acc;
    }
    let mut ops = Vec::new();
    loop {
        let mut cambio = false;
        let mut ids: Vec<u32> = (0..s.e.len() as u32).filter(|&i| s.e[i as usize].alive && !s.e[i as usize].real).collect();
        ids.sort_by(|&x, &y| s.name[x as usize].cmp(&s.name[y as usize]));
        for id in ids {
            if !s.e[id as usize].alive { continue; }
            let (u, v) = (s.e[id as usize].t, s.e[id as usize].h);
            if s.try_contract(u, v)? { ops.push((0, u, v)); cambio = true; }
            else if s.try_remove(u, v) { ops.push((1, u, v)); cambio = true; }
        }
        if !cambio { break; }
    }
    Ok(ops)
}
