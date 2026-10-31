//! Exact valid-positive/EMPTY branch decision, then the positive RAW-tuple
//! marginal mode. Latent maxima are used only for certified search bounds.
use super::*;
use crate::joint_circuit::TerminalFactors;
use std::collections::{BTreeMap,HashMap,hash_map::DefaultHasher};
use std::hash::Hasher;

fn add(a:f64,b:f64)->f64 {
    if a==f64::NEG_INFINITY {return b;}
    if b==f64::NEG_INFINITY {return a;}
    let high=a.max(b);high+(-((a-b).abs())).exp().ln_1p()
}
fn finite_or_impossible_maximum(values:impl Iterator<Item=f64>)->f64 {
    let mut maximum=f64::NEG_INFINITY;
    for value in values {
        if value.is_nan()||value==f64::INFINITY {return f64::NAN;}
        maximum=maximum.max(value);
    }
    maximum
}
fn total(values:impl Iterator<Item=f64>+Clone)->f64 {
    let maximum=finite_or_impossible_maximum(values.clone());
    if maximum.is_nan(){return maximum;}
    if maximum==f64::NEG_INFINITY {return maximum;}
    maximum+values.map(|v|(v-maximum).exp()).sum::<f64>().ln()
}
/// Scaled probability-domain matrix-vector contraction. Extreme finite log
/// ranges use the same exact sum-product in log space to preserve rare support,
/// never an approximate decoder fallback.
fn propagate(input:&[f64],log_matrix:&[f64],probability:Option<&[f64]>,output:&mut [f64],scaled:&mut [f64],backward:bool) {
    let k=input.len();let maximum=finite_or_impossible_maximum(input.iter().copied());
    if maximum.is_nan(){output.fill(maximum);return;}
    if maximum==f64::NEG_INFINITY {output.fill(maximum);return;}
    let minimum=input.iter().copied().filter(|v|v.is_finite()).fold(f64::INFINITY,f64::min);
    if let Some(probability)=probability.filter(|_|maximum-minimum<=300.0) {
        for (target,&value) in scaled.iter_mut().zip(input) {*target=(value-maximum).exp();}
        for j in 0..k {
            let mass=(0..k).map(|i|scaled[i]*probability[if backward {j*k+i}else{i*k+j}]).sum::<f64>();
            output[j]=maximum+mass.ln();
        }
    }else {
        for j in 0..k {output[j]=total((0..k).map(|i|input[i]+log_matrix[if backward {j*k+i}else{i*k+j}]));}
    }
}
struct Alias {point:PointerEndpoint, emission:Vec<f64>}
struct Choice {raw:usize, aliases:Vec<Alias>, mass:Vec<f64>, priority:f64}
#[derive(Clone,Copy)]
struct SubjectMemo {selected:[usize;3],raw:[usize;3]}

fn equal_emission(left:&[f64],right:&[f64])->bool {
    left.len()==right.len()&&left.iter().zip(right).all(|(a,b)|a.to_bits()==b.to_bits())
}
fn hash_emission(hash:&mut DefaultHasher,emission:&[f64]) {
    for value in emission {hash.write_u64(value.to_bits());}
}

/// The R emission is the only value-dependent relation factor. Equal vectors
/// have identical positive downstream distributions, including supplied spans;
/// domain exclusions and known-R evidence are already present in these vectors.
fn prune_equivalent_relations(choices:&mut Vec<Choice>) {
    let mut first=HashMap::<u64,usize>::new();let mut keep=vec![true;choices.len()];
    for (index,choice) in choices.iter().enumerate() {
        let mut hash=DefaultHasher::new();hash_emission(&mut hash,&choice.mass);let signature=hash.finish();
        if let Some(&earlier)=first.get(&signature) {
            if choices[earlier].raw<choice.raw&&equal_emission(&choices[earlier].mass,&choice.mass) {keep[index]=false;}
        }else {first.insert(signature,index);}
    }
    let mut index=0;choices.retain(|_|{let retained=keep[index];index+=1;retained});
}

/// An earlier raw start with equal alias emissions at no-later tokens admits
/// every coherent completion of a later start. Its probability is no smaller,
/// and its raw-coordinate tie break is strictly earlier. Arbitrary supplied
/// inventories do not have this monotonicity and never use this pruning.
fn prune_equivalent_starts(choices:&mut Vec<Choice>) {
    let mut first=HashMap::<u64,usize>::new();let mut keep=vec![true;choices.len()];
    for (index,choice) in choices.iter().enumerate() {
        let mut hash=DefaultHasher::new();hash.write_usize(choice.aliases.len());
        for alias in &choice.aliases {hash_emission(&mut hash,&alias.emission);}
        let signature=hash.finish();
        if let Some(&earlier)=first.get(&signature) {
            let prior=&choices[earlier];
            if prior.raw<choice.raw&&prior.aliases.len()==choice.aliases.len()
                &&prior.aliases.iter().zip(&choice.aliases).all(|(a,b)|
                    a.point.token<=b.point.token&&equal_emission(&a.emission,&b.emission)) {
                keep[index]=false;
            }
        }else {first.insert(signature,index);}
    }
    let mut index=0;choices.retain(|_|{let retained=keep[index];index+=1;retained});
}
struct Search<'a> {
    factors:&'a TerminalFactors, owner:usize, choices:[Vec<Choice>;5],
    supplied:Option<&'a [[usize;4]]>,
    coverage:&'a [(usize,usize)],
    before:[Vec<f64>;5], after:[Vec<f64>;5], suffix:[Vec<f64>;5],
    scratch:Vec<f64>,work:Vec<f64>,scaled:Vec<f64>,probability:Option<Vec<f64>>,
    selected:[usize;5], best:f64, winner:Option<[usize;5]>,
    subject_memo:HashMap<u64,SubjectMemo>,
}
impl Search<'_> {
    fn prepare(&mut self) {
        prune_equivalent_relations(&mut self.choices[0]);
        if self.supplied.is_none() {
            prune_equivalent_starts(&mut self.choices[1]);
            prune_equivalent_starts(&mut self.choices[3]);
        }
        let k=self.factors.states;
        let maximum:[Vec<f64>;5]=std::array::from_fn(|field|(0..k).map(|state|
            finite_or_impossible_maximum(self.choices[field].iter().map(|choice|choice.mass[state]))).collect());
        let matrix=&self.factors.transition[self.owner*k*k..(self.owner+1)*k*k];
        for field in (0..4).rev() {
            for state in 0..k {self.scratch[state]=maximum[field+1][state]+self.suffix[field+1][state];}
            propagate(&self.scratch,matrix,self.probability.as_deref(),&mut self.suffix[field],&mut self.scaled,true);
        }
        // Order only; every candidate remains searchable. A late-document
        // concentration should establish a strong incumbent before diffuse
        // earlier boundaries, not incur a lexicographic exhaustive prefix.
        for field in 0..5 {
            for choice in &mut self.choices[field] {
                choice.priority=total((0..k).map(|state|choice.mass[state]+self.suffix[field][state]
                    +if field==0 {self.before[0][state]}else{0.0}));
            }
            self.choices[field].sort_unstable_by(|a,b|b.priority.total_cmp(&a.priority).then(a.raw.cmp(&b.raw)));
        }
    }
    /// Sum coherent role assignments without enumerating subject × object
    /// tuples. Raw and token order jointly constrain the sweep's start prefix.
    fn role_partition(&mut self,start:usize,tree:&mut Vec<f64>) {
        let end=start+1;let k=self.factors.states;
        let matrix=&self.factors.transition[self.owner*k*k..(self.owner+1)*k*k];
        self.after[end].fill(f64::NEG_INFINITY);
        if let Some(spans)=self.supplied {
            let starts:BTreeMap<_,_>=self.choices[start].iter().flat_map(|c|c.aliases.iter().map(|a|(a.point,a))).collect();
            let ends:BTreeMap<_,_>=self.choices[end].iter().flat_map(|c|c.aliases.iter().map(|a|(a.point,a))).collect();
            for &[ss,se,sb,eb] in spans {
                let s=starts[&PointerEndpoint {token:ss,byte_offset:sb}];
                let e=ends[&PointerEndpoint {token:se,byte_offset:eb}];
                for i in 0..k {self.scratch[i]=self.before[start][i]+s.emission[i];}
                propagate(&self.scratch,matrix,self.probability.as_deref(),&mut self.work,&mut self.scaled,false);
                for j in 0..k {self.after[end][j]=add(self.after[end][j],self.work[j]+e.emission[j]);}
            }
            return;
        }
        let tokens=self.choices[start].iter().chain(&self.choices[end]).flat_map(|c|&c.aliases)
            .map(|a|a.point.token+1).max().unwrap_or(0);
        tree.resize((tokens+1)*k,f64::NEG_INFINITY);tree.fill(f64::NEG_INFINITY);
        let mut first=0;
        for e in &self.choices[end] {
            let covered=self.coverage.partition_point(|&(start,_)|start<e.raw);
            if covered==0 {continue;}
            // Intersection with ANY covered interval suffices; whitespace
            // within a larger span remains legal, not contiguous-only.
            let threshold=e.raw.min(self.coverage[covered-1].1);
            while first<self.choices[start].len()&&self.choices[start][first].raw<threshold {
                for alias in &self.choices[start][first].aliases {
                    let mut index=alias.point.token+1;
                    while index<=tokens {
                        for state in 0..k {tree[index*k+state]=add(tree[index*k+state],alias.emission[state]);}
                        index+=index&index.wrapping_neg();
                    }
                }
                first+=1;
            }
            for alias in &e.aliases {
                self.scratch.fill(f64::NEG_INFINITY);let mut index=alias.point.token+1;
                while index>0 {
                    for state in 0..k {self.scratch[state]=add(self.scratch[state],tree[index*k+state]);}
                    index&=index-1;
                }
                for state in 0..k {self.scratch[state]+=self.before[start][state];}
                propagate(&self.scratch,matrix,self.probability.as_deref(),&mut self.work,&mut self.scaled,false);
                for j in 0..k {self.after[end][j]=add(self.after[end][j],self.work[j]+alias.emission[j]);}
            }
        }
    }
    fn positive_partition(&mut self)->f64 {
        let k=self.factors.states;
        let matrix=&self.factors.transition[self.owner*k*k..(self.owner+1)*k*k];
        for state in 0..k {
            self.after[0][state]=self.before[0][state]+total(self.choices[0].iter().map(|r|r.mass[state]));
        }
        propagate(&self.after[0],matrix,self.probability.as_deref(),&mut self.before[1],&mut self.scaled,false);
        let mut tree=Vec::new();self.role_partition(1,&mut tree);
        let matrix=&self.factors.transition[self.owner*k*k..(self.owner+1)*k*k];
        propagate(&self.after[2],matrix,self.probability.as_deref(),&mut self.before[3],&mut self.scaled,false);
        self.role_partition(3,&mut tree);
        total(self.after[4].iter().copied())
    }
    fn allowed(&self,start:&Alias,end:&Alias,start_raw:usize,end_raw:usize)->bool {
        start_raw<end_raw && start.point.token<=end.point.token && self.supplied.is_none_or(|spans|
            spans.contains(&[start.point.token,end.point.token,start.point.byte_offset,end.point.byte_offset]))
    }
    fn close_role(&mut self,field:usize,index:usize) {
        let start=&self.choices[field-1][self.selected[field-1]];
        let end=&self.choices[field][index];let k=self.factors.states;
        // The start's aliases cannot be collapsed independently of its end:
        // overlapping token covers and supplied inventories couple the pair.
        self.after[field].fill(f64::NEG_INFINITY);
        for e in &end.aliases {
            for i in 0..k {
                self.scratch[i]=self.before[field-1][i]
                    +total(start.aliases.iter().filter(|s|self.allowed(s,e,start.raw,end.raw)).map(|s|s.emission[i]));
            }
            let matrix=&self.factors.transition[self.owner*k*k..(self.owner+1)*k*k];
            propagate(&self.scratch,matrix,self.probability.as_deref(),&mut self.work,&mut self.scaled,false);
            for j in 0..k {self.after[field][j]=add(self.after[field][j],self.work[j]+e.emission[j]);}
        }
    }
    fn subject_pairs(&self,selected:[usize;3])->impl Iterator<Item=(&Alias,&Alias)>+Clone {
        let start=&self.choices[1][selected[1]];let end=&self.choices[2][selected[2]];
        start.aliases.iter().flat_map(move |s|end.aliases.iter().filter_map(move |e|
            self.allowed(s,e,start.raw,end.raw).then_some((s,e))))
    }
    /// Equality of the symbolic role operators, not equality of their rounded
    /// contractions: retain pair multiplicities when aliases share emissions.
    fn equal_subject_operator(&self,left:[usize;3],right:[usize;3])->bool {
        if !equal_emission(&self.choices[0][left[0]].mass,&self.choices[0][right[0]].mass)
            ||self.subject_pairs(left).count()!=self.subject_pairs(right).count() {return false;}
        self.subject_pairs(left).all(|(s,e)| {
            let matches=|(a,b):(&Alias,&Alias)|equal_emission(&s.emission,&a.emission)&&equal_emission(&e.emission,&b.emission);
            self.subject_pairs(left).filter(|&pair|matches(pair)).count()
                ==self.subject_pairs(right).filter(|&pair|matches(pair)).count()
        })
    }
    fn reuse_subject_prefix(&mut self)->bool {
        let selected=[self.selected[0],self.selected[1],self.selected[2]];
        let raw=std::array::from_fn(|field|self.choices[field][selected[field]].raw);
        let mut hash=DefaultHasher::new();hash_emission(&mut hash,&self.choices[0][selected[0]].mass);
        let mut pairs=0u64;let mut count=0usize;
        for (s,e) in self.subject_pairs(selected) {
            let mut pair=DefaultHasher::new();hash_emission(&mut pair,&s.emission);hash_emission(&mut pair,&e.emission);
            pairs=pairs.wrapping_add(pair.finish());count+=1;
        }
        hash.write_u64(pairs);hash.write_usize(count);let signature=hash.finish();
        if let Some(prior)=self.subject_memo.get(&signature).copied() {
            if self.equal_subject_operator(selected,prior.selected) {
                if prior.raw<=raw {return true;}
                self.subject_memo.insert(signature,SubjectMemo {selected,raw});
            }
        }else if self.subject_memo.len()<self.choices[2].len() {
            // A full cache only forgoes reuse; it never excludes a candidate
            // or changes the exact search. Storage stays linear in boundaries.
            self.subject_memo.insert(signature,SubjectMemo {selected,raw});
        }
        false
    }
    fn visit(&mut self,field:usize) {
        let k=self.factors.states;
        if field>0 {
            let matrix=&self.factors.transition[self.owner*k*k..(self.owner+1)*k*k];
            propagate(&self.after[field-1],matrix,self.probability.as_deref(),&mut self.before[field],&mut self.scaled,false);
        }
        for index in 0..self.choices[field].len() {
            self.selected[field]=index;
            if field==2||field==4 {
                let start=self.choices[field-1][self.selected[field-1]].raw;let end=self.choices[field][index].raw;
                let next=self.coverage.partition_point(|&(_,end)|end<=start);
                if start>=end || !self.coverage.get(next).is_some_and(|&(start,_)|start<end) {continue;}
            }
            if field==2||field==4 {self.close_role(field,index);}
            else {for j in 0..k {self.after[field][j]=self.before[field][j]+self.choices[field][index].mass[j];}}
            let bound=total((0..k).map(|j|self.after[field][j]+self.suffix[field][j]));
            // Conservative FP64 error allowance for five sum-product layers.
            // Equal bounds are never pruned; positive ties use raw coordinates
            // independently of traversal.
            let slack=128.0*f64::EPSILON*(1.0+bound.abs()+self.best.abs())*(k as f64+1.0);
            if bound==f64::NEG_INFINITY || bound+slack<self.best {continue;}
            if field==2&&self.reuse_subject_prefix() {continue;}
            if field==4 {
                let tie=bound==self.best&&self.winner.is_some_and(|winner| {
                    let current:[usize;5]=std::array::from_fn(|f|self.choices[f][self.selected[f]].raw);
                    let previous:[usize;5]=std::array::from_fn(|f|self.choices[f][winner[f]].raw);
                    current<previous
                });
                if bound>self.best||tie {self.best=bound;self.winner=Some(self.selected);}
            }else {self.visit(field+1);}
        }
    }
}

impl TripletRound {
    fn terminal_points(&self,owners:std::ops::Range<usize>)->Vec<[usize;4]> {
        let q=self.hidden.dims()[1];let mut points=Vec::new();
        for field in 0..4 {for owner in owners.clone() {
            let row=owner/q;let Some(document)=self.context.slot_documents[row][owner%q]else{continue};
            if let Some(supplied)=&self.supplied_spans {
                for span in &supplied.spans[row][document] {
                    points.push([field,owner,span[field%2],span[2+field%2]]);
                }
            }else {
                for (token,metadata) in self.context.token_offsets[row].iter().enumerate() {
                    if let Some(metadata)=metadata.as_ref().filter(|t|t.document==document) {
                        for &byte in &metadata.valid_offsets {points.push([field,owner,token,byte]);}
                    }
                }
            }
        }}
        points.sort_unstable();points.dedup();points
    }
    pub(super) fn exact_terminal_candidates(&self)->Result<Vec<Option<TripletCandidate>>,String> {
        self.terminal_decode_with_branch(&mut |_,_,_|{})
    }
    pub(super) fn terminal_decode_with_branch(&self,branch:&mut impl FnMut(usize,f64,f64))->Result<Vec<Option<TripletCandidate>>,String> {
        let _phase=dre_core::profile::phase("denoiser.terminal_valid_positive_branch_then_raw_map_v1",||self.hidden.device());
        let prepared=self.prepared_decisions();let factors=prepared.terminal_factors()?;
        let [batch,queries,_]=self.hidden.dims();let k=factors.states;
        let mut coverage=BTreeMap::<(usize,usize),Vec<(usize,usize)>>::new();
        for (row,tokens) in self.context.token_offsets.iter().enumerate() {
            for token in tokens.iter().flatten().filter(|t|t.start<t.end) {
                coverage.entry((row,token.document)).or_default().push((token.start,token.end));
            }
        }
        for intervals in coverage.values_mut() {
            intervals.sort_unstable();let mut count=0;
            for index in 0..intervals.len() {
                let (start,end)=intervals[index];
                if count>0&&start<=intervals[count-1].1 {intervals[count-1].1=intervals[count-1].1.max(end);}
                else {intervals[count]=(start,end);count+=1;}
            }
            intervals.truncate(count);
        }
        let mut chosen=vec![None;batch*queries];
        // Share all byte conditionals across aliases and bound temporary host
        // identities by a small owner tile, not a tuple Cartesian product.
        for first in (0..batch*queries).step_by(16) {
            let end=(first+16).min(batch*queries);let points=self.terminal_points(first..end);
            let bytes=self.raw_byte_point_log_probs(&points).to_data().try_to_vec_as::<f32>().map_err(|e|format!("{e:?}"))?;
            let mut inventories:Vec<[BTreeMap<usize,Vec<Alias>>;4]>=(first..end).map(|_|std::array::from_fn(|_|BTreeMap::new())).collect();
            for (point,byte) in points.iter().zip(bytes) {
                let [field,owner,token,offset]=*point;let row=owner/queries;
                let raw=self.context.token_offsets[row][token].as_ref().expect("source endpoint").start+offset;
                let emission=(0..k).map(|state|factors.emission(owner,field+1,token,state)+f64::from(byte)).collect();
                inventories[owner-first][field].entry(raw).or_default().push(Alias {point:PointerEndpoint {token,byte_offset:offset},emission});
            }
            for (local,inventory) in inventories.into_iter().enumerate() {
                let owner=first+local;let row=owner/queries;let query=owner%queries;
                let Some(document)=self.context.slot_documents[row][query]else{continue};
                let initial=&factors.initial[owner*k..(owner+1)*k];
                let empty=total((0..k).map(|state|initial[state]+factors.emission(owner,0,self.no_relation,state)+factors.empty_backward[owner*k+state]));
                let relation=(0..factors.leaves[0].classes).filter(|&r|r!=self.no_relation).map(|r|Choice {raw:r,aliases:Vec::new(),priority:0.0,
                    mass:(0..k).map(|state|factors.emission(owner,0,r,state)).collect()}).collect();
                let mut roles=inventory.into_iter().map(|map|map.into_iter().map(|(raw,aliases)| {
                    let mass=(0..k).map(|state|total(aliases.iter().map(|a|a.emission[state]))).collect();Choice {raw,aliases,mass,priority:0.0}
                }).collect());
                let choices=[relation,roles.next().unwrap(),roles.next().unwrap(),roles.next().unwrap(),roles.next().unwrap()];
                let matrix=&factors.transition[owner*k*k..(owner+1)*k*k];
                let probability=matrix.iter().all(|&v|v==f64::NEG_INFINITY||(v.is_finite()&&v>=-300.0))
                    .then(||matrix.iter().map(|v|v.exp()).collect());
                let mut search=Search {factors:&factors,owner,choices,
                    supplied:self.supplied_spans.as_ref().map(|s|s.spans[row][document].as_slice()),
                    coverage:coverage.get(&(row,document)).map_or(&[],Vec::as_slice),
                    before:std::array::from_fn(|_|vec![f64::NEG_INFINITY;k]),after:std::array::from_fn(|_|vec![f64::NEG_INFINITY;k]),
                    suffix:std::array::from_fn(|_|vec![0.0;k]),scratch:vec![0.0;k],work:vec![0.0;k],scaled:vec![0.0;k],
                    probability,selected:[0;5],best:empty,winner:None,subject_memo:HashMap::new()};
                search.before[0].copy_from_slice(initial);
                let positive=search.positive_partition();
                if positive.is_nan()||empty.is_nan() {return Err("undefined terminal branch posterior".into());}
                branch(owner,empty,positive);
                if positive>empty {
                    search.best=f64::NEG_INFINITY;
                    search.prepare();search.visit(0);
                    if search.winner.is_none() {return Err("positive branch has mass but no coherent terminal tuple".into());}
                }
                if !search.best.is_finite() {continue;}
                let (value,tokens,byte_offsets)=if let Some(indices)=search.winner {
                    let raw:[usize;5]=std::array::from_fn(|f|search.choices[f][indices[f]].raw);
                    let subject=RawSpan {start:raw[1],end:raw[2]};let object=RawSpan {start:raw[3],end:raw[4]};
                    let endpoints=|role:usize,span:RawSpan|self.context.span_endpoints(row,document,span.start,span.end).into_iter().find(|p|
                        search.supplied.is_none_or(|s|s.contains(&[p[0].token,p[1].token,p[0].byte_offset,p[1].byte_offset]))
                        &&(0..2).all(|endpoint| {
                            let field=1+role*2+endpoint;
                            !factors.known[owner*5+field]||factors.values[owner*5+field]==p[endpoint].token as i32
                        })).expect("winning coherent raw span");
                    let s=endpoints(0,subject);let o=endpoints(1,object);
                    (TripletValue::Fact {subject,relation:raw[0],object},[s[0].token,s[1].token,o[0].token,o[1].token],
                        [s[0].byte_offset,s[1].byte_offset,o[0].byte_offset,o[1].byte_offset])
                }else {(TripletValue::Empty,[0;4],[0;4])};
                let (probability,_)=probability_with_roundoff(search.best.exp())?;
                chosen[owner]=Some(TripletCandidate {value,tokens,byte_offsets,probability});
            }
        }
        Ok(chosen)
    }
}
