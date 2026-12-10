//! Independent sequential f64 equations for KronLSTM, not a backend implementation.
//!
//! Paper: https://arxiv.org/abs/2610.26834, Eq. (10), key-major state transpose.
//! Derived from the plain reference at delta-block-lm
//! 6231ba0ae9be3320fbe84b7888eed3b6fed6bc44/crates/mixers/src/reference.rs.
//! Deliberately retains every state and recomputes the bilinear update in the
//! VJP rather than sharing the production checkpoint/replay implementation.
#[derive(Clone, Debug)]
pub struct Token {
    pub q: Vec<f64>,
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub alpha: Vec<f64>,
    pub erase: Vec<f64>,
    pub write: Vec<f64>,
}

impl Token {
    pub fn fields(&self) -> [&[f64]; 6] {
        [&self.q, &self.k, &self.v, &self.alpha, &self.erase, &self.write]
    }

    pub fn field_mut(&mut self, field: usize) -> &mut [f64] {
        match field {
            0 => &mut self.q,
            1 => &mut self.k,
            2 => &mut self.v,
            3 => &mut self.alpha,
            4 => &mut self.erase,
            5 => &mut self.write,
            _ => panic!("Kron has six differentiable input groups"),
        }
    }

    fn zeros_like(&self) -> Self {
        Self {
            q: vec![0.0; self.q.len()], k: vec![0.0; self.k.len()],
            v: vec![0.0; self.v.len()], alpha: vec![0.0; self.alpha.len()],
            erase: vec![0.0; 1], write: vec![0.0; 1],
        }
    }
}

pub struct ReferenceScan {
    pub hidden: Vec<Vec<f64>>,
    pub states: Vec<Vec<f64>>,
    pub surprise: Vec<f64>,
}

pub fn scan(tokens: &[Token], valid: &[bool], reset: &[bool]) -> ReferenceScan {
    assert!(!tokens.is_empty());
    assert_eq!(tokens.len(), valid.len());
    assert_eq!(tokens.len(), reset.len());
    let keys = tokens[0].k.len();
    let values = tokens[0].v.len();
    let mut state = vec![0.0; keys * values];
    let mut hidden = Vec::with_capacity(tokens.len());
    let mut states = Vec::with_capacity(tokens.len());
    let mut surprise = Vec::with_capacity(tokens.len());
    for (t, x) in tokens.iter().enumerate() {
        if !valid[t] {
            hidden.push(vec![0.0; values]);
            states.push(state.clone());
            surprise.push(0.0);
            continue;
        }
        if reset[t] { state.fill(0.0); }
        for i in 0..keys {
            for j in 0..values {
                state[i * values + j] *= x.alpha[i];
            }
        }
        let mut predicted = 0.0;
        for i in 0..keys {
            for j in 0..values {
                predicted += x.k[i] * state[i * values + j] * x.v[j];
            }
        }
        let correction = x.write[0] - x.erase[0] * predicted;
        // Frobenius norm of the active rank-one edit, not of the full state.
        let edit_square = x.v.iter().map(|value| (correction * value).powi(2)).sum::<f64>();
        let key_square = x.k.iter().map(|key| key * key).sum::<f64>();
        surprise.push((key_square * edit_square).sqrt());
        let mut out = vec![0.0; values];
        for i in 0..keys {
            for j in 0..values {
                state[i * values + j] += x.k[i] * correction * x.v[j];
                out[j] += x.q[i] * state[i * values + j] / (keys as f64).sqrt();
            }
        }
        hidden.push(out);
        states.push(state.clone());
    }
    ReferenceScan { hidden, states, surprise }
}

/// VJP of hidden reads and surprise norms for all six input groups.
/// Abs and Euclidean norms use the zero subgradient at their origins.
pub fn backward(
    tokens: &[Token], valid: &[bool], reset: &[bool],
    hidden_adjoint: &[Vec<f64>], surprise_adjoint: &[f64],
) -> Vec<Token> {
    let forward = scan(tokens, valid, reset);
    let keys = tokens[0].k.len();
    let values = tokens[0].v.len();
    assert_eq!(hidden_adjoint.len(), tokens.len());
    assert_eq!(surprise_adjoint.len(), tokens.len());
    let mut adjoint = vec![0.0; keys * values];
    let zero = vec![0.0; keys * values];
    let mut result = tokens.iter().map(Token::zeros_like).collect::<Vec<_>>();
    for t in (0..tokens.len()).rev() {
        if !valid[t] { continue; }
        let x = &tokens[t];
        let g = &mut result[t];
        let previous = if reset[t] || t == 0 { &zero } else { &forward.states[t - 1] };
        let mut decayed = vec![0.0; keys * values];
        for i in 0..keys {
            for j in 0..values {
                let at = i * values + j;
                let dy = hidden_adjoint[t][j] / (keys as f64).sqrt();
                g.q[i] += forward.states[t][at] * dy;
                adjoint[at] += x.q[i] * dy;
                decayed[at] = x.alpha[i] * previous[at];
            }
        }
        let mut predicted = 0.0;
        let mut dcorrection = 0.0;
        for i in 0..keys {
            for j in 0..values {
                let at = i * values + j;
                predicted += decayed[at] * x.k[i] * x.v[j];
                dcorrection += adjoint[at] * x.k[i] * x.v[j];
            }
        }
        let correction = x.write[0] - x.erase[0] * predicted;
        let nk = x.k.iter().map(|key| key * key).sum::<f64>().sqrt();
        let nv = x.v.iter().map(|value| value * value).sum::<f64>().sqrt();
        if nk > 0.0 && nv > 0.0 {
            let sign = if correction > 0.0 { 1.0 } else if correction < 0.0 { -1.0 } else { 0.0 };
            dcorrection += surprise_adjoint[t] * sign * nk * nv;
            for i in 0..keys {
                g.k[i] += surprise_adjoint[t] * correction.abs() * nv / nk * x.k[i];
            }
            for j in 0..values {
                g.v[j] += surprise_adjoint[t] * correction.abs() * nk / nv * x.v[j];
            }
        }
        g.write[0] = dcorrection;
        g.erase[0] = -predicted * dcorrection;
        for i in 0..keys {
            for j in 0..values {
                let at = i * values + j;
                g.k[i] += adjoint[at] * correction * x.v[j]
                    - x.erase[0] * dcorrection * decayed[at] * x.v[j];
                g.v[j] += adjoint[at] * correction * x.k[i]
                    - x.erase[0] * dcorrection * decayed[at] * x.k[i];
                let ddecayed = adjoint[at] - x.erase[0] * dcorrection * x.k[i] * x.v[j];
                g.alpha[i] += ddecayed * previous[at];
                adjoint[at] = if reset[t] { 0.0 } else { x.alpha[i] * ddecayed };
            }
        }
    }
    result
}
