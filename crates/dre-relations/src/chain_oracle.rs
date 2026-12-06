//! Host f64 reference for the chain circuit by enumeration of every fact sequence
//! of a toy document (tests only). Independent of the device code: transitions are
//! materialised as RowNorm(W ⊙ exp G) and every sequence's mass is a product of
//! explicit matrices.
use burn::prelude::*;
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::chain_circuit::{CHAIN_FIELDS, ChainCall, ChainDocument, ChainEvidence, FieldEvidence, TupleSet, VirtualEvidence};
use crate::plan::float;

pub(crate) type Tuple = [usize; CHAIN_FIELDS];

/// One toy document. Weights are linear; `*_base` give the local normalisers, so a
/// flow check can move one weight with every normaliser held.
#[derive(Debug, Clone)]
pub(crate) struct Toy {
    pub slots: usize,
    pub states: usize,
    pub groups: usize,
    /// log ψ/γ `[field][slot][value]`, −∞ outside the support.
    pub potential: [Vec<Vec<f64>>; CHAIN_FIELDS],
    /// log π `[field][value][state]`.
    pub table: [Vec<Vec<f64>>; CHAIN_FIELDS],
    pub initial: Vec<f64>,
    pub transition: Vec<Vec<f64>>,
    pub initial_base: Vec<f64>,
    pub transition_base: Vec<Vec<f64>>,
    /// Transition log-gates `[slot][g][c]` and initial gates `[G]`.
    pub gates: Vec<Vec<Vec<f64>>>,
    pub initial_gates: Vec<f64>,
    /// κλ log m `[field][slot][value]`. EMPTY receives `virtual_values[0][slot][0]` once (H146).
    pub virtual_values: Option<[Vec<Vec<f64>>; CHAIN_FIELDS]>,
    /// γ of the call: `potential` holds log ψ/γ; EMPTY against a fact reads γ·potential.
    pub temperature: f64,
}

fn normalised(values: Vec<f64>) -> Vec<f64> { let total: f64 = values.iter().sum(); values.into_iter().map(|v| v / total).collect() }

impl Toy {
    /// Relation axis `relations` with ordinary EMPTY at index 0;
    /// endpoint axis `width`.
    pub fn random(seed: u64, slots: usize, states: usize, groups: usize, relations: usize, width: usize, soft: bool) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut normal = |scale: f64| (rng.random::<f64>() * 2.0 - 1.0) * scale;
        let potential = std::array::from_fn(|field| (0..slots).map(|_| {
            let classes = if field == 0 { relations } else { width };
            (0..classes).map(|v| normal(1.5)).collect()
        }).collect());
        let table = std::array::from_fn(|field| {
            let classes = if field == 0 { relations } else { width };
            (0..classes).map(|_| (0..states).map(|_| normal(1.0)).collect()).collect()
        });
        let initial = normalised((0..states).map(|_| normal(0.8).exp()).collect());
        let transition: Vec<Vec<f64>> = (0..states).map(|_| normalised((0..states).map(|_| normal(1.2).exp()).collect())).collect();
        let gates = (0..slots).map(|_| (0..groups).map(|_| (0..groups).map(|_| normal(0.9)).collect()).collect()).collect();
        let initial_gates = (0..groups).map(|_| normal(0.7)).collect();
        let virtual_values = if soft {
            Some(std::array::from_fn(|field| (0..slots).map(|_| {
                let classes = if field == 0 { relations } else { width };
                (0..classes).map(|_| normal(0.6)).collect()
            }).collect()))
        } else { None };
        Self { slots, states, groups, potential, table,
            initial_base: initial.clone(), transition_base: transition.clone(),
            initial, transition, gates, initial_gates, virtual_values, temperature: 1.0 }
    }

    /// The same toy decoded at temperature γ (its potentials are read as log ψ/γ).
    pub fn at_temperature(mut self, temperature: f64) -> Self { self.temperature = temperature; self }

    pub fn group(&self, state: usize) -> usize { state / (self.states / self.groups) }
    pub fn relations(&self) -> usize { self.potential[0][0].len() }
    pub fn width(&self) -> usize { self.potential[1][0].len() }

    /// Eq. (10) leaf g_z(v). The relation leaf is split (H107 candidate 1, an extra adaptation):
    /// EMPTY against a fact at temperature 1 from b = γ·potential, the fact's relation at γ
    /// among the positive relations alone.
    pub fn leaf(&self, slot: usize, field: usize, state: usize, value: usize) -> f64 {
        let classes = self.potential[field][slot].len();
        if field == 0 {
            let tempered = |v: usize| (self.potential[0][slot][v] + self.table[0][v][state]).exp();
            let unit = |v: usize| (self.potential[0][slot][v] * self.temperature + self.table[0][v][state]).exp();
            let empty = unit(0) / (0..classes).map(unit).sum::<f64>();
            if value == 0 { return empty; }
            let positive: f64 = (1..classes).map(tempered).sum();
            return if positive > 0.0 { (1.0 - empty) * tempered(value) / positive } else { 0.0 };
        }
        let score = |v: usize| self.potential[field][slot][v] + self.table[field][v][state];
        let total: f64 = (0..classes).map(|v| score(v).exp()).sum();
        score(value).exp() / total
    }

    /// Gated transition W_i(z, z′) of slot i (Eq. (11)).
    pub fn transfer(&self, slot: usize, from: usize, to: usize) -> f64 {
        let gate = |a: usize, b: usize| self.gates[slot][self.group(a)][self.group(b)].exp();
        let total: f64 = (0..self.states).map(|b| self.transition_base[from][b] * gate(from, b)).sum();
        self.transition[from][to] * gate(from, to) / total
    }

    pub fn initial_law(&self) -> Vec<f64> {
        let gate = |z: usize| self.initial_gates[self.group(z)].exp();
        let total: f64 = (0..self.states).map(|z| self.initial_base[z] * gate(z)).sum();
        (0..self.states).map(|z| self.initial[z] * gate(z) / total).collect()
    }

    /// Every positive tuple: relations with finite ψ at slot 0 (the toy's domain is
    /// the same for every slot), every endpoint value.
    pub fn tuples(&self) -> Vec<Tuple> {
        let width = self.width();
        let mut out = vec![[0,width,width,width,width]];
        for r in (1..self.relations()).filter(|&r| self.potential[0][0][r].is_finite()) {
            for code in 0..width.pow(4) {
                out.push([r, code % width, code / width % width, code / width.pow(2) % width, code / width.pow(3)]);
            }
        }
        out
    }

    pub fn sequences(&self) -> Vec<Vec<Tuple>> {
        let tuples = self.tuples();
        let mut frontier = vec![Vec::new()];
        for _ in 0..self.slots {
            let mut next = Vec::new();
            for sequence in &frontier { for tuple in &tuples { let mut s: Vec<Tuple> = sequence.clone(); s.push(*tuple); next.push(s); } }
            frontier = next;
        }
        frontier
    }

    /// Explicit f64 tree oracle with tied transition matrices and gate logits.
    pub fn tree_probability(&self, sequence: &[Tuple]) -> f64 {
        assert_eq!(sequence.len(), self.slots);
        let mut roots = self.initial_law();
        for (slot, tuple) in sequence.iter().enumerate() {
            roots = self.advance_roots(slot, &roots, tuple);
        }
        roots.into_iter().sum()
    }

    pub fn advance_roots(&self, slot: usize, roots: &[f64], tuple: &Tuple) -> Vec<f64> {
        self.advance_roots_with_leaves(slot, roots, tuple, |field, state, value| {
            self.leaf(slot, field, state, value)
        })
    }

    fn advance_roots_with_leaves(
        &self,
        slot: usize,
        roots: &[f64],
        tuple: &Tuple,
        leaf: impl Fn(usize, usize, usize) -> f64,
    ) -> Vec<f64> {
        (0..self.states).map(|root| {
            // Edge 0 passes mass between fact roots. The first root instead reads ρ.
            let incoming = if slot == 0 {
                roots[root]
            } else {
                (0..self.states).map(|previous| roots[previous] * self.transfer(slot, previous, root)).sum()
            };
            let relation_mass = incoming * leaf(0, root, tuple[0]);
            if tuple[0] == 0 {
                return relation_mass;
            }
            // Edges 1–2 form the subject arm and edges 3–4 form the object arm.
            let role_mass = |start_field: usize| {
                let end_field = start_field + 1;
                (0..self.states).map(|start| {
                    let end_mass = (0..self.states).map(|end| {
                        self.transfer(slot, start, end) * leaf(end_field, end, tuple[end_field])
                    }).sum::<f64>();
                    self.transfer(slot, root, start) * leaf(start_field, start, tuple[start_field]) * end_mass
                }).sum::<f64>()
            };
            relation_mass * role_mass(1) * role_mass(3)
        }).collect()
    }

    /// Soft-evidence weight of a sequence under a conditioning state: fields hidden
    /// in the condition weigh their value; EMPTY receives only its single relation factor (H146).
    pub fn soft_weight(&self, sequence: &[Tuple], condition: &ChainEvidence) -> f64 {
        let Some(values) = &self.virtual_values else { return 1.0 };
        let mut log = 0.0;
        for slot in 0..self.slots {
            for field in 0..CHAIN_FIELDS {
                if condition.fields[slot][field] != FieldEvidence::Hidden { continue; }
                if sequence[slot][0] != 0 || field == 0 {
                    log += values[field][slot][sequence[slot][field]];
                }
            }
        }
        log.exp()
    }

    pub fn holds(set: &TupleSet, tuple: &Tuple) -> bool {
        set.relations.contains(&tuple[0]) && set.subjects.iter().any(|pair|pair[0].token==tuple[1]&&pair[1].token==tuple[2]&&pair.iter().all(|p|p.byte_offset==0)) && set.objects.iter().any(|pair|pair[0].token==tuple[3]&&pair[1].token==tuple[4]&&pair.iter().all(|p|p.byte_offset==0))
    }

    pub fn contains(evidence: &ChainEvidence, sequence: &[Tuple]) -> bool {
        let count = sequence.len();
        for (slot, fields) in evidence.fields.iter().enumerate() {
            for (field, value) in fields.iter().enumerate() {
                match value {
                    FieldEvidence::Values(values)=>if slot>=count||!values.contains(&sequence[slot][field]){return false;},
                    FieldEvidence::EndpointValues(values)=>if slot>=count||!values.iter().any(|v|v.token==sequence[slot][field]&&v.byte_offset==0){return false;},
                    FieldEvidence::Hidden=>{},
                }
            }
        }
        if sequence.iter().enumerate().any(|(slot, tuple)| evidence.absent_at(slot).any(|set| Self::holds(set, tuple))) { return false; }
        if let Some(mentions) = &evidence.supplied_endpoint_mentions {
            if sequence.iter().any(|t| t[0]!=0&&(!mentions.iter().any(|p|p[0].token==t[1]&&p[1].token==t[2]) || !mentions.iter().any(|p|p[0].token==t[3]&&p[1].token==t[4]))) { return false; }
        }
        true
    }

    /// log Σ_{x ∈ evidence} P(x) · soft weight under `condition`.
    pub fn tree_log_mass(&self, evidence: &ChainEvidence, condition: &ChainEvidence) -> f64 {
        self.sequences().iter().filter(|s| Self::contains(evidence, s))
            .map(|s| self.tree_probability(s) * self.soft_weight(s, condition)).sum::<f64>().ln()
    }

    /// The device call for this toy as one document in one row.
    pub fn call(&self, device: &Device) -> ChainCall {
        let (slots, states, groups) = (self.slots, self.states, self.groups);
        let width = states / groups;
        let flat3 = |rows: &Vec<Vec<f64>>| rows.iter().flatten().map(|&v| v as f32).collect::<Vec<_>>();
        let potentials = std::array::from_fn(|field| {
            let classes = self.potential[field][0].len();
            float(flat3(&self.potential[field]), [1, slots, classes], device)
        });
        let tables = std::array::from_fn(|field| {
            let classes = self.table[field].len();
            float(flat3(&self.table[field]), [1, classes, states], device)
        });
        let gates = float(self.gates.iter().flatten().flatten().map(|&v| v as f32).collect(), [1, slots, 1, groups, groups], device);
        let initial_gates = float((0..states).map(|z| self.initial_gates[z / width] as f32).collect(), [1, states], device);
        let virtual_evidence = self.virtual_values.as_ref().map(|values| VirtualEvidence {
            values: std::array::from_fn(|field| float(flat3(&values[field]), [1, slots, values[field][0].len()], device)),
            byte_factors:None,
        });
        ChainCall {
            documents: vec![ChainDocument { row: 0, source_document:0, slots: (0..slots).collect() }], counts: vec![slots],no_relation:0,
            potentials, tables, gates, initial_gates, virtual_evidence,
            log_initial: float(self.initial.iter().map(|p| p.ln() as f32).collect(), [states], device),
            log_transition: float(self.transition.iter().flatten().map(|p| p.ln() as f32).collect(), [states, states], device),
            role_log_transitions:None,
            groups, rows: 1, queries: slots, temperature: self.temperature as f32, byte_sums: None,
            byte_log_probabilities:std::array::from_fn(|_|Tensor::zeros([1,slots,self.width(),1],device)),
            query_source:None,endpoint_layout:None,endpoint_order:None,
        }
    }
}

impl Toy {
    /// Plan §B4 state split: state z becomes `copies` states z·c … z·c + c − 1 with
    /// ρ/c, W/c per copy and the leaf row copied; the gate grid keeps
    /// its groups (group g covers the copies of the old states in g).
    pub fn split(&self, copies: usize) -> Self {
        let states = self.states * copies;
        let old = |z: usize| z / copies;
        let spread = |values: &Vec<f64>| (0..states).map(|z| values[old(z)] / copies as f64).collect::<Vec<_>>();
        let keep = |values: &Vec<f64>| (0..states).map(|z| values[old(z)]).collect::<Vec<_>>();
        let matrix = |w: &Vec<Vec<f64>>| (0..states).map(|a| (0..states).map(|b| w[old(a)][old(b)] / copies as f64).collect()).collect();
        Self {
            states,
            table: self.table.each_ref().map(|rows| rows.iter().map(|row| keep(row)).collect()),
            initial: spread(&self.initial), initial_base: spread(&self.initial_base),
            transition: matrix(&self.transition), transition_base: matrix(&self.transition_base),
            ..self.clone()
        }
    }

    /// `copies` identical documents, one per row.
    pub fn call_repeated(&self, device: &Device, copies: usize) -> ChainCall {
        let one = self.call(device);
        let cat3 = |t: &Tensor<3>| Tensor::cat(vec![t.clone(); copies], 0);
        ChainCall {
            documents: (0..copies).map(|row| ChainDocument { row, source_document:0, slots: (0..self.slots).collect() }).collect(),
            counts: vec![self.slots; copies],
            potentials: one.potentials.each_ref().map(cat3), tables: one.tables.each_ref().map(cat3),
            gates: Tensor::cat(vec![one.gates.clone(); copies], 0),
            initial_gates: Tensor::cat(vec![one.initial_gates.clone(); copies], 0),
            virtual_evidence: one.virtual_evidence.as_ref().map(|v| VirtualEvidence {
                values: v.values.each_ref().map(cat3), byte_factors:None }),
            byte_log_probabilities:one.byte_log_probabilities.each_ref().map(|t|Tensor::cat(vec![t.clone();copies],0)),
            rows: copies, ..one
        }
    }

}

/// Independent byte-level oracle. The source is the ASCII text "ab" covered by
/// one token: raw boundaries 0, 1 and 2 share token 0. Index 3 is positive NONE,
/// index 4 is inactive. These supports are literal, never obtained from production
/// pointer enumeration, canonicalization, row builders or marginal queries.
#[derive(Clone)]
pub(crate) struct RawToy {
    pub toy:Toy,
    pub temperature:f64,
    pub byte_logits:[[f64;3];4],
    pub byte_soft:[[f64;4];4],
}

impl RawToy {
    pub fn new(temperature:f64,soft:bool)->Self {
        Self {toy:Toy::random(7091,1,2,2,2,2,soft),temperature,
            byte_logits:[[-0.9,0.7,0.2],[0.8,-0.5,0.3],[-0.3,0.1,1.0],[0.4,0.9,-0.8]],
            byte_soft:[[0.1,-0.4,0.3,-0.2],[-0.2,0.5,-0.1,0.4],[0.6,-0.2,-0.3,0.1],[-0.4,0.2,0.5,-0.1]]}
    }
    pub fn point(index:usize)->crate::pointer::PointerEndpoint {
        assert!(index<4);
        crate::pointer::PointerEndpoint {token:usize::from(index==3),byte_offset:if index==3 {0}else{index}}
    }
    pub fn tuples(&self)->Vec<Tuple> {
        let mut tuples=vec![[0,4,4,4,4]];
        for code in 0..4usize.pow(4) {tuples.push([1,code%4,code/4%4,code/16%4,code/64]);}
        tuples
    }
    fn byte_log_probability(&self,field:usize,index:usize)->f64 {
        if index==3 {return 0.0;}
        let logits=self.byte_logits[field-1];
        logits[index]-logits.iter().map(|x|x.exp()).sum::<f64>().ln()
    }
    /// Its relation leaf is split as `Toy::leaf`: EMPTY against a fact at temperature 1, the
    /// fact's relation at γ among the positive ones (here one positive relation).
    fn leaf(&self,field:usize,state:usize,value:usize)->f64 {
        if field==0 {
            let unit=|v:usize|(self.toy.potential[0][0][v]+self.toy.table[0][v][state]).exp();
            let tempered=|v:usize|(self.toy.potential[0][0][v]/self.temperature+self.toy.table[0][v][state]).exp();
            let empty=unit(0)/(unit(0)+unit(1));
            return if value==0 {empty} else {(1.0-empty)*tempered(value)/tempered(1)};
        }
        let score=|value:usize| {
            let token=usize::from(value==3);
            let byte=self.byte_log_probability(field,value);
            (self.toy.potential[field][0][token]+byte)/self.temperature+self.toy.table[field][token][state]
        };
        score(value).exp()/(0..4).map(|v|score(v).exp()).sum::<f64>()
    }
    pub fn tree_probability(&self, tuple: &Tuple) -> f64 {
        self.toy.advance_roots_with_leaves(0, &self.toy.initial_law(), tuple, |field, state, value| {
            self.leaf(field, state, value)
        }).into_iter().sum()
    }
    pub fn contains(evidence:&ChainEvidence,tuple:&Tuple)->bool {
        assert_eq!(evidence.fields.len(),1);
        for field in 0..5 {
            let ok=match &evidence.fields[0][field] {
                FieldEvidence::Hidden=>true,
                FieldEvidence::Values(values)=>values.contains(&if field==0 {tuple[field]}else if tuple[0]==0 {2}else{Self::point(tuple[field]).token}),
                FieldEvidence::EndpointValues(points)=>tuple[0]!=0&&points.contains(&Self::point(tuple[field])),
            };
            if !ok {return false;}
        }
        if tuple[0]==0 {return true;}
        let subject=[Self::point(tuple[1]),Self::point(tuple[2])];
        let object=[Self::point(tuple[3]),Self::point(tuple[4])];
        if evidence.absent_at(0).any(|set|set.relations.contains(&tuple[0])&&set.subjects.contains(&subject)&&set.objects.contains(&object)) {return false;}
        evidence.supplied_endpoint_mentions.as_ref().is_none_or(|pairs|pairs.contains(&subject)&&pairs.contains(&object))
    }
    fn soft_weight(&self,tuple:&Tuple,condition:&ChainEvidence)->f64 {
        let Some(values)=&self.toy.virtual_values else {return 1.0;};
        (0..5).filter(|&field|condition.fields[0][field]==FieldEvidence::Hidden).map(|field| {
            if field>0&&tuple[0]==0 {0.0}
            else {values[field][0][if field==0 {tuple[0]}else{Self::point(tuple[field]).token}]
                +if field==0 {0.0}else{self.byte_soft[field-1][tuple[field]]}}
        }).sum::<f64>().exp()
    }
    pub fn tree_mass(&self,event:&ChainEvidence,condition:&ChainEvidence)->f64 {
        self.tuples().iter().filter(|tuple|Self::contains(event,tuple))
            .map(|tuple|self.tree_probability(tuple)*self.soft_weight(tuple,condition)).sum()
    }
    pub fn tree_law(&self,condition:&ChainEvidence)->Vec<(Tuple,f64)> {
        let total=self.tree_mass(condition,condition);
        self.tuples().into_iter().filter(|tuple|Self::contains(condition,tuple))
            .map(|tuple|{let probability=self.tree_probability(&tuple)*self.soft_weight(&tuple,condition)/total;(tuple,probability)}).collect()
    }
    pub fn exact(tuple:Tuple)->ChainEvidence {
        let mut evidence=ChainEvidence::hidden(1);
        evidence.fields[0][0]=FieldEvidence::Values(vec![tuple[0]]);
        for field in 1..5 {
            evidence.fields[0][field]=if tuple[0]==0 {FieldEvidence::Values(vec![2])}
                else {FieldEvidence::EndpointValues(vec![Self::point(tuple[field])])};
        }
        evidence
    }
    /// Device inputs only. Expected values above do not read this call.
    pub fn call(&self,device:&Device)->(ChainCall,[Tensor<2>;4]) {
        let (call,logits,_)=self.call_with_potentials(device);
        (call,logits)
    }
    /// Neural ψ leaves precede temperature scaling and the byte-sum graph.
    pub fn call_with_potentials(&self,device:&Device)->(ChainCall,[Tensor<2>;4],[Tensor<3>;5]) {
        let mut call=self.toy.call(device);
        call.temperature=self.temperature as f32;
        let potentials=call.potentials.clone().map(|tensor|
            if device.is_autodiff() {tensor.require_grad()}else{tensor});
        let logits=std::array::from_fn(|field| {
            let values=self.byte_logits[field].iter().map(|&x|x as f32).chain([0.0;3]).collect();
            let tensor=float(values,[2,3],device);
            if device.is_autodiff() {tensor.require_grad()}else{tensor}
        });
        call.byte_log_probabilities=std::array::from_fn(|field| {
            let outside=crate::plan::boolean(vec![false,false,false,false,true,true],[2,3],device);
            burn::tensor::activation::log_softmax(logits[field].clone().mask_fill(outside,f32::NEG_INFINITY),1).reshape([1,1,2,3])
        });
        call.byte_sums=(self.temperature!=1.0).then(||std::array::from_fn(|field| {
            let tempered=call.byte_log_probabilities[field].clone()/self.temperature;
            let maximum=tempered.clone().max_dim(3);
            ((tempered-maximum.clone()).exp().sum_dim(3).log()+maximum).reshape([1,1,2])
        }));
        call.potentials=std::array::from_fn(|field| {
            let potential=potentials[field].clone()/self.temperature;
            if field==0 {potential}else{match &call.byte_sums {Some(sums)=>potential+sums[field-1].clone(),None=>potential}}
        });
        if let Some(evidence)=&mut call.virtual_evidence {
            evidence.byte_factors=Some(crate::chain_circuit::ByteFactors::Dense(std::array::from_fn(|field|float(
                self.byte_soft[field].iter().map(|&x|x as f32).chain([0.0;2]).collect(),[1,1,2,3],device))));
        }
        (call,logits,potentials)
    }
    pub fn reference(device:&Device)->crate::field_state::FieldReference {
        let layout=dre_core::DocumentLayout::one_document_per_row(&[1],1);
        let plan=crate::plan::SlotPlan::queries(&layout,&[vec![1]]).unwrap();
        let context=crate::pointer::SourcePointerContext::new(&plan,Tensor::zeros([1,1,2],device),
            &[crate::pointer::SourcePointerDocument {row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,2)]}],
            Tensor::zeros([2],device)).unwrap();
        crate::field_state::FieldReference::new(&plan,&context).unwrap()
    }
    pub fn conditions()->Vec<ChainEvidence> {
        let hidden=ChainEvidence::hidden(1);
        let mut endpoint=hidden.clone();
        endpoint.fields[0][1]=FieldEvidence::EndpointValues(vec![Self::point(0),Self::point(1)]);
        let mut supplied=hidden.clone();
        supplied.supplied_endpoint_mentions=Some(vec![[Self::point(0),Self::point(1)],[Self::point(1),Self::point(2)]]);
        let mut negative=hidden.clone();
        negative.absent=vec![TupleSet {relations:vec![1],
            subjects:vec![[Self::point(0),Self::point(1)]],objects:vec![[Self::point(1),Self::point(2)]]}];
        let mut combined=supplied.clone();combined.absent=negative.absent.clone();
        // In each pair complement, a start outside the excluded starts must
        // still obey the exact end constraint, even though every byte is token 0.
        let mut negative_fixed_ends=negative.clone();
        negative_fixed_ends.fields[0][2]=FieldEvidence::EndpointValues(vec![Self::point(1)]);
        negative_fixed_ends.fields[0][4]=FieldEvidence::EndpointValues(vec![Self::point(2)]);
        vec![hidden,endpoint,supplied,negative,combined,negative_fixed_ends]
    }
}

/// Exhaustive ordered mass on the toy's endpoint grid. `key` can translate
/// mention spans into supplied entity identities before comparing facts.
fn ordered_mass(
    toy: &Toy,
    condition: &ChainEvidence,
    key: impl Fn(Tuple) -> Tuple,
    event: impl Fn(&[Tuple]) -> bool,
) -> f64 {
    toy.sequences().iter().filter(|sequence| {
        if !Toy::contains(condition, sequence) || !event(sequence) {
            return false;
        }
        let mut last = None;
        for &tuple in sequence.iter().filter(|tuple| tuple[0] != 0) {
            if tuple[1] >= tuple[2] || tuple[3] >= tuple[4] {
                return false;
            }
            let next = key(tuple);
            if last.is_some_and(|previous| previous >= next) {
                return false;
            }
            last = Some(next);
        }
        true
    }).map(|sequence| toy.tree_probability(sequence) * toy.soft_weight(sequence, condition)).sum()
}

#[test]
fn ordered_enumeration_respects_empty_aliases_and_evidence() {
    let toy = Toy::random(971, 3, 2, 2, 3, 2, true);
    let hidden = ChainEvidence::hidden(3);
    let empty = [0, 2, 2, 2, 2];
    let a = [1, 0, 1, 0, 1];
    let b = [2, 0, 1, 0, 1];
    let mass = |event: &[Tuple]| ordered_mass(&toy, &hidden, |x| x, |s| s == event);
    assert_eq!(mass(&[a, empty, a]), 0.0);
    assert_eq!(mass(&[b, empty, a]), 0.0);
    let placements = [[a, empty, b], [empty, a, b], [a, b, empty]];
    let expected: f64 = placements.iter().map(|s| toy.tree_probability(s) * toy.soft_weight(s, &hidden)).sum();
    let set_mass = ordered_mass(&toy, &hidden, |x| x, |s| placements.iter().any(|p| s == p));
    assert!(expected > 0.0 && (set_mass - expected).abs() < 1e-14);
    assert!(mass(&[empty; 3]) > 0.0);

    let mut partial = hidden.clone();
    partial.fields[1][0] = FieldEvidence::Values(vec![0]);
    let z = ordered_mass(&toy, &partial, |x| x, |_| true);
    let marginal = |slot: usize, relation| ordered_mass(&toy, &partial, |x| x, |s| s[slot][0] == relation) / z;
    assert!((marginal(1usize, 0) - 1.0).abs() < 1e-14);
    let expected_count: f64 = (0..3).map(|slot| 1.0 - marginal(slot, 0)).sum();
    assert!(expected_count > 0.0 && expected_count < 2.0);
    partial.fields[1][1] = FieldEvidence::Values(vec![0]);
    assert_eq!(ordered_mass(&toy, &partial, |x| x, |_| true), 0.0);

    let aliases = Toy::random(971, 2, 2, 2, 2, 3, false);
    let hidden = ChainEvidence::hidden(2);
    let alias = [1, 0, 2, 0, 1];
    assert!(ordered_mass(&aliases, &hidden, |x| x, |s| s == [a, alias]) > 0.0);
    assert_eq!(ordered_mass(&aliases, &hidden, |_| a, |s| s == [a, alias]), 0.0);
}

/// Explicit-key forward scan for toy supports. A tuple's evidence weight is
/// supplied separately from the chain's transition and emission factors.
fn ordered_prefix_mass(toy: &Toy, key: impl Fn(Tuple) -> Tuple, weight: impl Fn(usize, Tuple) -> f64) -> f64 {
    let mut tuples = toy.tuples();
    let empty = tuples.remove(0);
    tuples.retain(|t| t[1] < t[2] && t[3] < t[4]);
    tuples.sort_by_key(|&t| key(t));
    let mut none = toy.initial_law();
    let mut messages = vec![vec![0.0; toy.states]; tuples.len()];
    for slot in 0..toy.slots {
        let advance = |input: &[f64], tuple: Tuple| {
            let mut out = toy.advance_roots(slot, input, &tuple);
            let factor = weight(slot, tuple);
            for p in &mut out { *p *= factor; }
            out
        };
        let mut prefix = none.clone();
        none = advance(&none, empty);
        let mut start = 0;
        while start < tuples.len() {
            let end = start + tuples[start..].partition_point(|&t| key(t) == key(tuples[start]));
            let mut outgoing = vec![0.0; toy.states];
            for index in start..end {
                let before = &mut messages[index];
                for (sum, &p) in outgoing.iter_mut().zip(before.iter()) { *sum += p; }
                let emitted = advance(&prefix, tuples[index]);
                let mut next = advance(before, empty);
                for (p, q) in next.iter_mut().zip(emitted) { *p += q; }
                *before = next;
            }
            for (sum, p) in prefix.iter_mut().zip(outgoing) { *sum += p; }
            start = end;
        }
    }
    none.into_iter().chain(messages.into_iter().flatten()).sum()
}

#[test]
fn ordered_prefix_scan_matches_enumeration_with_interior_empty_and_aliases() {
    let toy = Toy::random(109, 3, 2, 2, 2, 3, false);
    let mut condition = ChainEvidence::hidden(3);
    condition.fields[1][0] = FieldEvidence::Values(vec![0]);
    let alias_key = |mut tuple: Tuple| {
        if tuple[1] == 0 { tuple[2] = 1; }
        tuple
    };
    let keys: [fn(Tuple) -> Tuple; 2] = [|tuple| tuple, alias_key];
    for key in keys {
        let mass = ordered_prefix_mass(&toy, key, |slot, tuple| {
            if slot == 1 && tuple[0] != 0 { 0.0 } else { 1.0 }
        });
        let expected = ordered_mass(&toy, &condition, key, |_| true);
        assert!(expected > 0.0 && (mass - expected).abs() < 1e-14, "{mass} vs {expected}");
    }
}

#[test]
fn ordered_prefix_conditional_mass_matches_enumeration_and_gradient() {
    let toy = Toy::random(121, 3, 2, 2, 3, 2, false);
    let hidden = ChainEvidence::hidden(3);
    let a = [1, 0, 1, 0, 1];
    let mass = |required, factor| ordered_prefix_mass(&toy, |t| t, |slot, tuple| {
        if slot != 0 { return 1.0; }
        if tuple == a { factor } else if required { 0.0 } else { 1.0 }
    });
    let expected = ordered_mass(&toy, &hidden, |t| t, |s| s[0] == a)
        / ordered_mass(&toy, &hidden, |t| t, |_| true);
    assert!((mass(true, 1.0) / mass(false, 1.0) - expected).abs() < 1e-14);
    let epsilon = 1e-4;
    let plus = mass(false, f64::exp(epsilon)).ln();
    let minus = mass(false, f64::exp(-epsilon)).ln();
    assert!(((plus - minus) / (2.0 * epsilon) - expected).abs() < 1e-8);
}

/// Sample one full assignment by successive conditional mass queries. Only
/// the tiny explicit-key reference uses this deliberately expensive method.
fn ordered_prefix_sample(
    toy: &Toy,
    uniforms: &[f64],
    weight: impl Fn(usize, Tuple) -> f64,
) -> Option<Vec<Tuple>> {
    assert_eq!(uniforms.len(), toy.slots);
    let tuples = toy.tuples();
    let mut prefix = Vec::with_capacity(toy.slots);
    let mass = |prefix: &[Tuple]| ordered_prefix_mass(toy, |t| t, |slot, tuple| {
        if prefix.get(slot).is_some_and(|&required| required != tuple) {
            0.0
        } else {
            weight(slot, tuple)
        }
    });
    for &u in uniforms {
        assert!((0.0..1.0).contains(&u));
        let mut branch_weights = Vec::new();
        for &tuple in &tuples {
            prefix.push(tuple);
            let p = mass(&prefix);
            prefix.pop();
            if p > 0.0 { branch_weights.push((tuple, p)); }
        }
        let &(last, _) = branch_weights.last()?;
        let mut target = u * branch_weights.iter().map(|x| x.1).sum::<f64>();
        let chosen = branch_weights.into_iter().find_map(|(tuple, p)| {
            if target < p { Some(tuple) } else { target -= p; None }
        }).unwrap_or(last);
        prefix.push(chosen);
    }
    Some(prefix)
}

#[test]
fn ordered_sampler_matches_enumerated_branch_boundaries() {
    let toy = Toy::random(204, 3, 2, 2, 3, 2, false);
    let empty = [0, 2, 2, 2, 2];
    let a = [1, 0, 1, 0, 1];
    let b = [2, 0, 1, 0, 1];
    let ordered = [[empty, empty, empty], [empty, empty, a], [empty, empty, b],
        [a, empty, empty], [a, empty, b], [b, empty, empty]];
    let weight = |slot, tuple| if slot != 1 || tuple == empty { 1.0 } else { 0.0 };
    let mut prefix = Vec::new();
    for uniforms in [[0.0; 3], [0.44, 0.9, 0.75], [0.999; 3]] {
        prefix.clear();
        for u in uniforms {
            let branch = |tuple| ordered.iter().filter(|s| {
                s.starts_with(&prefix) && s[prefix.len()] == tuple
            }).map(|s| toy.tree_probability(s)).sum::<f64>();
            let mut target = u * [empty, a, b].into_iter().map(branch).sum::<f64>();
            let expected = [empty, a, b].into_iter().find(|&tuple| {
                let p = branch(tuple);
                if target < p { true } else { target -= p; false }
            }).unwrap();
            prefix.push(expected);
        }
        assert_eq!(ordered_prefix_sample(&toy, &uniforms, weight).as_ref(), Some(&prefix));
    }
    assert_eq!(ordered_prefix_sample(&toy, &[0.0; 3], |_, _| 0.0), None);
}

#[test]
fn strict_prefix_cores_sum_only_first_differing_digit() {
    // Non-commuting two-state cores; using scalar factors alone would miss
    // reversal of the order of the field contractions.
    let multiply = |left: [u64; 2], right: [[u64; 2]; 2]| {
        std::array::from_fn(|j| left[0] * right[0][j] + left[1] * right[1][j])
    };
    let add = |a: [u64; 2], b: [u64; 2]| [a[0] + b[0], a[1] + b[1]];
    let core = |f: usize, v: usize| [[(f + v + 1) as u64, 1], [v as u64, (f + 1) as u64]];
    let digits = |n: usize| std::array::from_fn::<_, CHAIN_FIELDS, _>(|f| {
        n / 3usize.pow((CHAIN_FIELDS - 1 - f) as u32) % 3
    });
    let mut expected = [0, 0];
    for n in 0..3usize.pow(CHAIN_FIELDS as u32) {
        let query = digits(n);
        let (mut equal, mut less) = ([1, 0], [0, 0]);
        for (f, x) in query.into_iter().enumerate() {
            less = (0..3).fold([0, 0], |acc, v| {
                let from = if v < x { add(equal, less) } else { less };
                add(acc, multiply(from, core(f, v)))
            });
            equal = multiply(equal, core(f, x));
        }
        assert_eq!(less, expected, "query {query:?}");
        expected = add(expected, equal);
    }
}

#[path = "ordered_field_oracle.rs"]
mod ordered_field_oracle;
