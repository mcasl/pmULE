//! Construccion directa de Fondahl/Elmaghraby del grafo de flechas (replica `pmule.fondahl_construct`).
//! Entrada: predecesoras inmediatas por actividad en el orden del diccionario de Python (indices 0..n).
//! Salida: arcos reales (cola, cabeza, actividad) y ficticias (cola, cabeza) en el mismo orden que Python.
//! Nudos: SOURCE = 0, SINK = 1, el resto se numeran por orden de creacion. Las ficticias de cada convergencia se
//! emiten en el orden en que vienen las predecesoras (Python las pasa ordenadas por nombre).
use std::collections::HashMap;

pub fn fondahl(preds: &[Vec<u32>]) -> Result<(Vec<(u32, u32, u32)>, Vec<(u32, u32)>), String> {
    let n = preds.len();
    let mut succ: Vec<Vec<u32>> = vec![Vec::new(); n];
    for (a, ps) in preds.iter().enumerate() { for &p in ps { succ[p as usize].push(a as u32); } }
    let mut indeg: Vec<usize> = preds.iter().map(|p| p.len()).collect();
    let mut cola: Vec<u32> = (0..n as u32).filter(|&a| indeg[a as usize] == 0).collect();
    let mut topo = Vec::with_capacity(n);
    while let Some(a) = cola.pop() {
        topo.push(a);
        for &b in &succ[a as usize] { indeg[b as usize] -= 1; if indeg[b as usize] == 0 { cola.push(b); } }
    }
    if topo.len() != n { return Err("ciclo en las predecesoras".into()); }
    let (source, sink) = (0u32, 1u32);
    let mut next = 2u32;
    let mut head = vec![0u32; n];
    let mut tail = vec![0u32; n];
    let mut users: HashMap<u32, u32> = HashMap::new();
    let mut conv: HashMap<Vec<u32>, u32> = HashMap::new();
    let mut real = Vec::with_capacity(n);
    let mut dummy: Vec<(u32, u32)> = Vec::new();
    for &a in &topo {
        let orden = &preds[a as usize];      // orden de emision de las ficticias (lo fija quien llama: orden de nombre)
        let mut key = orden.clone();
        key.sort_unstable();
        key.dedup();
        let t = if key.is_empty() { source }
        else if let Some(&c) = conv.get(&key) { c }
        else {
            let mut elegido = None;
            if key.len() == 1 {
                let cand = head[key[0] as usize];
                if users.get(&cand).copied().unwrap_or(0) == 0 { elegido = Some(cand); }
            }
            match elegido {
                Some(c) => { conv.insert(key, c); c }
                None => {
                    let node = next; next += 1;
                    for &p in orden { dummy.push((head[p as usize], node)); }
                    conv.insert(key, node);
                    node
                }
            }
        };
        let h = next; next += 1;
        tail[a as usize] = t; head[a as usize] = h;
        *users.entry(t).or_insert(0) += 1;
        real.push((t, h, a));
    }
    let mut tails: std::collections::HashSet<u32> = tail.iter().copied().collect();
    for &(t, _) in &dummy { tails.insert(t); }
    for &a in &topo { if !tails.contains(&head[a as usize]) { dummy.push((head[a as usize], sink)); } }
    Ok((real, dummy))
}
