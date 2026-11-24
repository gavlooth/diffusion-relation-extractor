use super::*;
use dre_core::DocumentLayout;
use crate::field_state::{FieldConstraint,FieldReference,MaskedState};
use crate::plan::float;
use crate::pointer::PointerEndpoint;
use crate::field_state::FieldAssignment;

fn values<const D:usize>(tensor:&Tensor<D>)->Vec<f32> {tensor.clone().inner().to_data().try_to_vec_as::<f32>().unwrap()}
fn close_named(name:&str,actual:&[f32],expected:&[f32],tolerance:f32) {
    assert_eq!(actual.len(),expected.len(),"{name} shape");
    for (index,(&a,&b)) in actual.iter().zip(expected).enumerate() {
        if a.is_finite()&&b.is_finite(){
            assert!((a-b).abs()<=tolerance*(1.0+b.abs()),"{name}[{index}]: {a} != {b}; actual={actual:?}, expected={expected:?}");
        }else{assert_eq!(a,b,"{name}[{index}]");}
    }
}
fn set<const D:usize>(parameter:&mut Param<Tensor<D>>,value:Tensor<D>) {
    let device=value.device();
    *parameter=parameter.clone().map(|_|if device.is_autodiff(){value.detach().require_grad()}else{value});
}
struct Fixture {head:TripletDenoiser,plan:SlotPlan,cache:TripletSourceCache,context:SourcePointerContext,
    domains:RelationDomains,reference:FieldReference,hidden:MaskedState,relations:Tensor<2>}
const LABELS:usize=3;const NO_RELATION:usize=2;const GROUPS:usize=2;
fn fixture(device:&Device)->Fixture {
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"aéx",token_offsets:&[(0,3),(3,4)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let hidden=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let relations=float((0..LABELS*2).map(|i|((i*7%13) as f32-6.0)/7.0).collect(),[LABELS,2],device);
    Fixture {head,plan,cache,context,domains,reference,hidden,relations}
}
impl Fixture {
    fn run(&self,state:&MaskedState)->NetworkOutputs {
        let device=self.context.values.device();
        self.head.outputs(&self.plan,&self.plan.tensors(&device),&self.cache,&self.context,&self.relations,&self.domains,
            state,&self.reference).unwrap()
    }
    /// Exact-looking marginals of a toy call: relation masses joint with "the slot holds a fact",
    /// endpoint masses over the source width, and P(EMPTY); each field's full law sums to one.
    fn marginals(&self)->FieldMarginals {
        let device=self.context.values.device();let width=self.context.none+1;
        // Slot 0: EMPTY 0.1; slot 1: EMPTY 0.4. Relation positive labels 0, 1.
        let relation=float(vec![0.6,0.3,0.0, 0.5,0.1,0.0],[1,2,LABELS],&device);
        let empty=float(vec![0.1,0.4],[1,2],&device);
        let endpoint=|field:usize|{
            let rows:Vec<f32>=(0..2).flat_map(|slot|{let positive=if slot==0 {0.9} else {0.6};
                let mut row=vec![0.0f32;width];
                for (token,share) in [(0,0.5),(1,0.3),(width-1,0.2)] {row[(token+field)%width]+=positive*share;}
                row}).collect();
            float(rows,[1,2,width],&device)
        };
        FieldMarginals {relation,endpoints:std::array::from_fn(endpoint),empty,stop:Tensor::zeros([1,3],&device),
            log_evidence:Tensor::zeros([1],&device)}
    }
}

/// T14: one row of potentials, gates and stop gates for every slot; EMPTY has no potential and ⊥
/// is no endpoint value; zero gate outputs at initialisation.
fn head_shapes(device:&Device) {
    let fixture=fixture(device);let outputs=fixture.run(&fixture.hidden);let heads=&outputs.heads;
    let width=fixture.context.none+1;
    assert_eq!(heads.relation_log_potential.dims(),[1,2,LABELS]);
    let relation=values(&heads.relation_log_potential);
    for slot in 0..2 {
        assert_eq!(relation[slot*LABELS+NO_RELATION],f32::NEG_INFINITY,"no EMPTY potential");
        assert!(relation[slot*LABELS..slot*LABELS+NO_RELATION].iter().all(|v|v.is_finite()));
    }
    for endpoint in &heads.endpoint_log_potential {assert_eq!(endpoint.dims(),[1,2,width],"tokens and NONE, no ⊥");}
    assert_eq!(heads.transition_log_gates.dims(),[1,2,GROUPS,GROUPS]);
    assert_eq!(heads.stop_log_gates.dims(),[1,2,GROUPS]);
    assert_eq!(heads.initial_log_gates.dims(),[1,2,GROUPS+1]);
    for gates in [values(&heads.transition_log_gates),values(&heads.stop_log_gates),values(&heads.initial_log_gates)] {
        assert!(gates.iter().all(|&gate|gate==0.0),"zero gates give W, s and ρ");
    }
    assert!(heads.virtual_evidence.is_none()&&outputs.soft_mask_strength.is_none(),"call 1 has no soft input");
    assert_eq!(heads.byte_conditionals.queries.dims()[..2],[4,2]);
}
#[test]
fn head_shapes_cube_cpu() {head_shapes(&Device::cpu());}

/// Decision 17: μ is the top 3 of each field's full marginal, renormalised, EMPTY/⊥ included;
/// λ reads the entropy of the full marginal; the byte expectation stays inside μ's tokens.
fn top_three_soft_mask(device:&Device) {
    let fixture=fixture(device);let outputs=fixture.run(&fixture.hidden);
    let marginals=fixture.marginals();
    let mask=SoftMask::from_marginals(&marginals,&outputs.heads.byte_conditionals,&fixture.context,NO_RELATION);
    let relation=values(&mask.relation);
    // Slot 0 full law (0.6, 0.3, EMPTY 0.1): all three kept; slot 1 (0.5, 0.1, 0.4): all three kept.
    close_named("relation μ",&relation,&[0.6,0.3,0.1,0.5,0.1,0.4],1e-6);
    let width=fixture.context.none+1;
    for field in 0..4 {
        let token=values(&mask.token[field]);let inactive=values(&mask.inactive);
        for slot in 0..2 {
            let row=&token[slot*width..(slot+1)*width];
            let kept=row.iter().filter(|&&v|v>0.0).count()+usize::from(inactive[slot*4+field]>0.0);
            assert!(kept<=SOFT_MASK_TOP_K,"at most three values");
            close_named("μ sums to one",&[row.iter().sum::<f32>()+inactive[slot*4+field]],&[1.0],1e-5);
        }
        let bytes=values(&mask.byte);let classes=fixture.context.byte_classes;
        let mass:f32=bytes[field*classes..(field+1)*classes].iter().sum();
        // NONE has no byte inside a token; every real token of μ carries its whole mass.
        assert!(mass>0.0&&mass<=row_mass(&token[..width])+1e-5,"byte expectation stays inside μ's tokens");
        // Slot 0: positive 0.9 split 0.45/0.27/0.18 and ⊥ 0.1: the top 3 drop ⊥.
        assert_eq!(inactive[field],0.0);
    }
    let full=|p:&[f32]|-p.iter().filter(|&&v|v>0.0).map(|&v|v*v.ln()).sum::<f32>();
    close_named("relation entropy of the full law",&values(&mask.entropy)[..1],&[full(&[0.6,0.3,0.1])],1e-5);
    let soft=fixture.hidden.clone().with_soft_mask(mask.clone());
    let read=fixture.run(&soft);
    let entropy=values(&mask.entropy);
    // λ/ω_s, since ω_s starts at 10⁻⁶ (S1 App. B.2) and an absolute tolerance would be vacuous.
    let (expected,scales):(Vec<f32>,Vec<f64>)=entropy.iter().enumerate().map(|(index,&h)|{
        let [scale,steepness,centre]=SOFT_MASK_INITIAL[usize::from(index%5>0)];
        ((1.0/(1.0+(-steepness*(-(h as f64)-centre)).exp())) as f32,scale)}).unzip();
    let relative=values(read.soft_mask_strength.as_ref().unwrap()).iter().zip(&scales).map(|(&lambda,&scale)|(lambda as f64/scale) as f32)
        .collect::<Vec<_>>();
    close_named("λ is S1 Eq.(3) at the initialisation",&relative,&expected,1e-4);
}
fn row_mass(row:&[f32])->f32 {row.iter().sum()}
#[test]
fn top_three_soft_mask_cube_cpu() {top_three_soft_mask(&Device::cpu());}

/// T13 (network half): without a soft mask the query is pure E_MASK; with one it reads μ; a
/// revealed field reads its value; the sign-test path closes the input but keeps λ and the soft
/// evidence; κ = 0 gives zero soft evidence and the factor is κλ log m of the FULL marginal.
fn two_pass_input_and_soft_evidence(device:&Device) {
    let mut fixture=fixture(device);
    // ω_s = 1/2 so that the soft input moves the query by more than the tolerance (the initial
    // ω_s is S1's 10⁻⁶).
    for scalars in [&mut fixture.head.soft_mask_relation,&mut fixture.head.soft_mask_endpoint] {set(&mut scalars[0],float(vec![0.0],[1],device));}
    let marginals=fixture.marginals();
    let base=fixture.run(&fixture.hidden);
    let mask=SoftMask::from_marginals(&marginals,&base.heads.byte_conditionals,&fixture.context,NO_RELATION);
    let soft=fixture.hidden.clone().with_soft_mask(mask.clone());
    let read=fixture.run(&soft);
    assert!(values(&read.hidden).iter().zip(values(&base.hidden)).any(|(a,b)|(a-b).abs()>1e-6),"the soft mask is read");
    let closed=fixture.run(&fixture.hidden.clone().with_soft_mask(mask.clone().with_input_closed()));
    close_named("closed input is pure E_MASK",&values(&closed.hidden),&values(&base.hidden),1e-6);
    assert!(closed.soft_mask_strength.is_some()&&closed.heads.virtual_evidence.is_some(),"λ stays the evidence strength");
    let factors=read.heads.virtual_evidence.clone().unwrap();
    assert!(values(&factors.relation).iter().chain(&values(&factors.relation_empty)).all(|&v|v==0.0),"κ starts at 0");
    set(&mut fixture.head.soft_evidence,float(vec![0.5,-0.25],[2],device));
    let read=fixture.run(&soft);let lambda=values(read.soft_mask_strength.as_ref().unwrap());
    let factors=read.heads.virtual_evidence.unwrap();
    let relation=values(&factors.relation);
    close_named("relation factor",&relation,&[0.5*lambda[0]*0.6f32.ln(),0.5*lambda[0]*0.3f32.ln(),0.0,
        0.5*lambda[5]*0.5f32.ln(),0.5*lambda[5]*0.1f32.ln(),0.0],1e-5);
    close_named("EMPTY factor",&values(&factors.relation_empty),&[0.5*lambda[0]*0.1f32.ln(),0.5*lambda[5]*0.4f32.ln()],1e-5);
    close_named("⊥ factor",&values(&factors.endpoint_missing)[..4],&[1,2,3,4].map(|f|-0.25*lambda[f]*0.1f32.ln()),1e-5);
    let width=fixture.context.none+1;let endpoint=values(&factors.endpoints[0]);
    assert!(endpoint[..width].iter().zip(values(&marginals.endpoints[0])).all(|(&factor,mass)|if mass>0.0 {
        (factor+0.25*lambda[1]*mass.ln()).abs()<1e-5} else {factor==0.0}),"zero mass gets the neutral factor");
    let mut revealed=soft.clone();revealed.reveal(0,0,1).unwrap();
    assert_eq!(values(fixture.run(&revealed).soft_mask_strength.as_ref().unwrap())[0],0.0,"a revealed field reads its value");
    let absent=fixture.hidden.clone().with_soft_mask(mask.kept(&[false,true]));
    let lambda=values(fixture.run(&absent).soft_mask_strength.as_ref().unwrap());
    assert!(lambda[..5].iter().all(|v|*v==0.0)&&lambda[5..].iter().all(|v|*v>0.0),"no soft mask is pure E_MASK");
    let replaced=mask.kept(&[false,true]).with_rows_of(&mask,&[[true;5],[false;5]]);
    close_named("replaced rows read the other mask",&values(&replaced.relation),&values(&mask.relation),0.0);
}
#[test]
fn two_pass_input_and_soft_evidence_cube_cpu() {two_pass_input_and_soft_evidence(&Device::cpu());}

/// Messages between slots stay inside their document; a supplied field of one document never
/// moves another document's slots.
fn graph_messages_respect_documents(device:&Device) {
    let head=TripletDenoiserConfig::new().with_hidden(4).with_heads(1).with_head_dim(4)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(device);
    let layout=BatchLayout::new(DocumentLayout::packed(vec![vec![2,2]],4),device);
    let plan=SlotPlan::queries(&layout.host,&[vec![2,1]]).unwrap().with_slot_padding(5);
    let source=float((0..16).map(|i|(i as f32*0.3).sin()).collect(),[1,4,4],device);
    let context=SourcePointerContext::new(&plan,source.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]},
        crate::pointer::SourcePointerDocument{row:0,document:1,first_token:2,text:"cd",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(source.clone(),source,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let hidden=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let point=|token,byte_offset|PointerEndpoint{token,byte_offset};
    let assignment=FieldAssignment{relation:1,endpoints:[point(0,0),point(0,1),point(1,0),point(1,1)]};
    let changed=hidden.clone().with_supplied(&[Some(FieldConstraint{values:assignment,known:[true,false,false,false,false]}),
        None,None,None,None],&reference,&domains).unwrap();
    let definitions=float(vec![1.0,0.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,0.0,1.0,0.0],[3,4],device);
    let slots=plan.tensors(device);
    let run=|state:&MaskedState|head.outputs(&plan,&slots,&cache,&context,&definitions,&domains,state,&reference).unwrap();
    let a=values(&run(&hidden).hidden);let b=values(&run(&changed).hidden);
    assert!(a[4..8].iter().zip(&b[4..8]).any(|(a,b)|(a-b).abs()>1e-6),"a slot reads another slot of its document");
    close_named("document boundaries hold",&a[8..],&b[8..],5e-6);
}
#[test]
fn graph_messages_respect_documents_cube_cpu() {graph_messages_respect_documents(&Device::cpu());}

/// T11: the attached pass's revealed fields carry no gradient on their potentials; hidden target
/// fields do (S2 A.1 "gradients on observed evidence are masked").
fn revealed_potentials_get_no_gradient(device:&Device) {
    let device=device.clone().autodiff();
    let fixture=fixture(&device);
    let mut state=fixture.hidden.clone();state.reveal(0,0,1).unwrap();
    let mut heads=fixture.run(&state).heads;
    let leaf=|value:Tensor<3>|value.detach().require_grad();
    heads.relation_log_potential=leaf(heads.relation_log_potential);
    heads.endpoint_log_potential=heads.endpoint_log_potential.map(leaf);
    let call=fixture.head.chain_circuit.call(&fixture.context,&heads,1.0);
    let condition=state.to_chain_evidence(call.documents());
    let mut target=condition.clone();
    target[0].fields[0][1]=crate::chain_circuit::FieldEvidence::Values(vec![0]);
    target[0].fields[1][0]=crate::chain_circuit::FieldEvidence::Values(vec![0]);
    let gradients=call.event_nll(&target,&condition).sum().backward();
    let relation=values(&heads.relation_log_potential.grad(&gradients).expect("relation potential gradient"));
    assert!(relation[..LABELS].iter().all(|&g|g==0.0),"the revealed relation of slot 0 has no gradient: {relation:?}");
    assert!(relation[LABELS..].iter().any(|&g|g!=0.0),"the hidden target relation of slot 1 learns");
    let subject=values(&heads.endpoint_log_potential[0].grad(&gradients).expect("endpoint potential gradient"));
    let width=fixture.context.none+1;
    assert!(subject[..width].iter().any(|&g|g!=0.0),"the hidden target subject start of slot 0 learns");
}
#[test]
fn revealed_potentials_get_no_gradient_cube_cpu() {revealed_potentials_get_no_gradient(&Device::cpu());}

/// T10: on the toy chain, App. E's bound L·Eq.(7) ≤ ELBO (S2 Eq.(17)–(21)) with L = n, the
/// document's fixed variable count: n·E_t[w(t)(−log p(x₀^{M_t} | x_t))] by quadrature over t and
/// exact enumeration over masks is at least −log p(x₀), for an exhaustive document (five fields and
/// END) and a partial one (five fields and the variable c). Training weighs by w(t) alone (Eq.(7));
/// L belongs to the bound and drops out as in S2.
#[test]
fn eq7_bounds_the_target_likelihood_on_the_toy_chain() {
    use crate::chain_circuit::{ChainEvidence,FieldEvidence,GapConstraint,TupleSet};
    use crate::chain_oracle::Toy;
    let toy=Toy::random(7,2,2,1,3,2,false);
    let fact=[1,0,1,1,0];
    // Each variable adds its evidence to a document's evidence.
    type Variable=Box<dyn Fn(&mut ChainEvidence)>;
    for exhaustive in [true,false] {
        let mut variables=(0..5).map(|field|Box::new(move |evidence:&mut ChainEvidence|
            evidence.fields[0][field]=FieldEvidence::Values(vec![fact[field]])) as Variable).collect::<Vec<_>>();
        variables.push(if exhaustive {Box::new(|evidence:&mut ChainEvidence|evidence.stopped_by=Some(1))} else {
            let negative=TupleSet {relations:vec![2],subjects:vec![[0,0]],objects:vec![[1,1]]};
            let gap=GapConstraint {facts:vec![TupleSet {relations:vec![1],subjects:vec![[0,1]],objects:vec![[1,0]]}],positions:vec![0]};
            Box::new(move |evidence:&mut ChainEvidence|{evidence.absent=vec![negative.clone()];evidence.gap_constraint=Some(gap.clone());})
        });
        let n=variables.len();
        let evidence=|revealed:&dyn Fn(usize)->bool|{let mut evidence=ChainEvidence::hidden(2);
            for (index,variable) in variables.iter().enumerate() { if revealed(index) {variable(&mut evidence);} }
            evidence};
        let hidden=ChainEvidence::hidden(2);
        let full=toy.log_mass(&evidence(&|_|true),&hidden);
        // Mask terms grouped by size: Σ over masks of size k of −log p(x₀^M | x₀^{¬M}).
        let mut by_size=vec![0.0;n+1];
        for mask in 0..1usize<<n {
            let condition=evidence(&|index|mask>>index&1==0);
            by_size[mask.count_ones() as usize]+=toy.log_mass(&condition,&hidden)-full;
        }
        let points=4000;
        let bound=(0..points).map(|index|{let t=(index as f64+0.5)/points as f64;
            (1..=n).map(|k|t.powi(k as i32)*(1.0-t).powi((n-k) as i32)*by_size[k]).sum::<f64>()*n as f64/t}).sum::<f64>()/points as f64;
        assert!(full.is_finite()&&bound>=-full-1e-6,"Eq.(7) bound {bound} below −log p(x₀) {}",-full);
    }
}

/// Item 10: at γ ≠ 1 the token leaf carries log Σ_b P(b|t)^{1/γ} and the byte inside a drawn token
/// follows P(b|t)^{1/γ} normalised (`tempered_law`, the draw `complete` makes), so the drawn
/// (token, byte) law of the subject start at slot 0 equals the marginal of the circuit whose
/// endpoint values are the (token, byte) pairs with the whole leaf ψ(t)·P(b|t) tempered.
fn tempered_bytes_follow_the_tempered_joint(device:&Device) {
    use crate::chain_circuit::{ChainEvidence,tempered_law};
    let fixture=fixture(device);
    let gamma=0.5f32;
    let step=fixture.head.step(&fixture.plan,&fixture.plan.tensors(device),&fixture.cache,&fixture.context,&fixture.relations,
        &fixture.domains,&fixture.hidden,&fixture.reference,gamma).unwrap();
    let call=&step.call;
    assert!(call.byte_sums().is_some(),"a call at γ ≠ 1 carries its byte sums");
    let (_,slots,_)=call.dims();
    assert_eq!(call.documents()[0].slots,(0..slots).collect::<Vec<_>>());
    let hidden=vec![ChainEvidence::hidden(slots)];
    let (none,classes)=(fixture.context.none,fixture.context.byte_classes);
    let width=none+1;
    let outside=values(&fixture.context.byte_outside.clone().float()).into_iter().map(|flag|flag>0.5).collect::<Vec<_>>();
    let inside=|token:usize|(0..classes).filter(|&b|!outside[token*classes+b]).collect::<Vec<_>>();
    // The expanded values: every (token, byte) of a real token, then NONE.
    let pairs:Vec<(usize,usize)>=(0..none).flat_map(|t|inside(t).into_iter().map(move |b|(t,b))).collect();
    let points:Vec<[usize;4]>=(0..slots).flat_map(|s|pairs.iter().map(move |&(t,b)|[0,s,t,b])).collect();
    let log_byte=values(&step.byte_log_probs(&points)).into_iter().map(f64::from).collect::<Vec<_>>();
    let psi=values(&step.heads.endpoint_log_potential[0]);
    // The drawn law: the call's token marginal times the tempered byte law.
    let token=values(&call.marginals(&hidden).endpoints[0]);
    let mut drawn=Vec::new();
    for t in 0..none {
        let at=pairs.iter().enumerate().filter(|(_,pair)|pair.0==t).map(|(index,_)|index).collect::<Vec<_>>();
        let law=tempered_law(&at.iter().map(|&index|log_byte[index]).collect::<Vec<_>>(),gamma);
        drawn.extend(law.iter().map(|p|token[t]*(*p as f32)));
    }
    drawn.push(token[none]);
    // The expanded circuit: potential (log ψ(t) + log P(b|t))/γ per pair, π(t) per pair.
    let count=pairs.len()+1;
    let mut potential=Vec::with_capacity(slots*count);
    for s in 0..slots {
        for (index,&(t,_)) in pairs.iter().enumerate() {
            potential.push(((f64::from(psi[s*width+t])+log_byte[s*pairs.len()+index])/f64::from(gamma)) as f32);
        }
        potential.push(psi[s*width+none]/gamma);
    }
    let mut expanded=call.clone();
    expanded.potentials[1]=float(potential,[1,slots,count],device);
    let table=call.tables[1].clone();let states=table.dims()[2];
    let rows=crate::plan::int(pairs.iter().map(|&(t,_)|t as i32).chain([none as i32]).collect(),[count],device);
    expanded.tables[1]=table.reshape([width,states]).select(0,rows).reshape([1,count,states]);
    expanded.byte_sums=None;
    let joint=values(&expanded.marginals(&hidden).endpoints[0]);
    close_named("drawn (token, byte) law against the tempered joint",&drawn,&joint[..count],2e-5);
    // The tempered byte law differs from P(b|t) itself, so γ reaches the byte.
    let plain=tempered_law(&log_byte[..inside(0).len()],1.0);let sharp=tempered_law(&log_byte[..inside(0).len()],gamma);
    assert!(plain.iter().zip(&sharp).any(|(a,b)|(a-b).abs()>1e-3),"{plain:?} {sharp:?}");
}
#[test]
fn tempered_bytes_follow_the_tempered_joint_cube_cpu() {tempered_bytes_follow_the_tempered_joint(&Device::cpu());}
#[test]
fn zero_slot_document_reaches_the_production_denoiser_cpu() {
    let device=Device::cpu();
    let head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2).with_graph_hidden(4)
        .with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::logical(&layout.host,&[vec![Vec::<usize>::new()]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let state=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let relations=float(vec![0.0,0.1,0.2,0.3,0.4,0.5],[LABELS,2],&device);
    let prior=CountPriorInput::h070_document(0,0,"klue","en",100,2).unwrap();
    let step=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,1.0,&[prior]).unwrap();
    assert_eq!(step.hidden.dims(),[1,0,2]);
    assert!(step.call.documents().is_empty());
    let distribution=&step.missing_count_laws.as_ref().unwrap()[0];
    assert_eq!(distribution.n_hat,0);
    let probabilities=values(&distribution.log_probabilities.clone().exp());
    for (actual,expected) in probabilities.iter().zip([0.12419122549794061f32,0.325590488375068,0.5502182861269914]) {assert!((actual-expected).abs()<1e-6);}
    if std::env::var_os("H070_COUNT_COMPARE").is_some() {
        println!("H070_COUNTLAW_ZERO_KLUE_EN_100={probabilities:?}");
    }

#[test]
fn production_count_residual_changes_empty_canvas_birth_decision_cpu() {
    fn linear(input:usize,output:usize,weights:Vec<f32>,device:&Device)->Linear {
        Linear {weight:Param::from_tensor(float(weights,[input,output],device)),
            bias:Some(Param::from_tensor(Tensor::zeros([output],device)))}
    }
    let device=Device::cpu();
    let mut head=TripletDenoiserConfig::new().with_hidden(2).with_heads(1).with_head_dim(2)
        .with_graph_hidden(4).with_circuit_states(4).with_gate_groups(GROUPS).with_slot_chunk(2).init(&device);
    let layout=BatchLayout::new(DocumentLayout::one_document_per_row(&[2],2),&device);
    let plan=SlotPlan::logical(&layout.host,&[vec![Vec::<usize>::new()]]).unwrap();
    let features=float(vec![-1.0,0.2,1.0,-0.3],[1,2,2],&device);
    let context=SourcePointerContext::new(&plan,features.clone(),&[
        crate::pointer::SourcePointerDocument{row:0,document:0,first_token:0,text:"ab",token_offsets:&[(0,1),(1,2)]}
    ],head.pointer_head.none.val()).unwrap();
    let cache=head.prepare(features.clone(),features,&layout);
    let domains=RelationDomains::all(&plan,LABELS,NO_RELATION,&device);
    let reference=FieldReference::new(&plan,&context).unwrap();
    let state=MaskedState::hidden(&plan,&domains,&reference,LABELS,NO_RELATION).unwrap();
    let relations=float(vec![0.0,0.1,0.2,0.3,0.4,0.5],[LABELS,2],&device);
    let prior=CountPriorInput::h070_document(0,0,"klue","en",100,2).unwrap();
    let residual_input=2*head.hidden+2;
    let first_weights=(0..residual_input*512).map(|index|if index==residual_input*512-1 {1.0} else {0.0}).collect();
    let second_weights=(0..512*512).map(|index|if index==0 {1.0} else {0.0}).collect();
    let output_weights=(0..512).map(|index|if index==0 {-100.0} else {0.0}).collect();
    let base=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,
        1.0,std::slice::from_ref(&prior)).unwrap();
    let base_log=base.missing_count_laws.as_ref().unwrap()[0].log_probabilities.clone().into_data()
        .convert::<f64>().to_vec::<f64>().unwrap();
    head.count_first=linear(residual_input,512,first_weights,&device);
    head.count_second=linear(512,512,second_weights,&device);
    head.count_output=linear(512,1,output_weights,&device);
    let changed=head.step_with_count_inputs(&plan,&plan.tensors(&device),&cache,&context,&relations,&domains,&state,&reference,
        1.0,std::slice::from_ref(&prior)).unwrap();
    let distribution=&changed.missing_count_laws.as_ref().unwrap()[0];
    let changed_log=distribution.log_probabilities.clone().into_data().convert::<f64>().to_vec::<f64>().unwrap();
    let prior_log=prior.total_count_log_masses.iter().map(|mass|*mass as f64).collect::<Vec<_>>();
    let base_law=crate::slot_born::MissingCountLaw::from_log_masses(&prior_log,0,2,None).unwrap();
    assert!(base_log.iter().zip(base_law.probabilities()).all(|(actual,expected)|(actual.exp()-expected).abs()<1e-6));
    let changed_law=crate::slot_born::MissingCountLaw::from_log_masses(&changed_log,0,2,None).unwrap();
    let base_decision=crate::slot_born::opening_decision(&base_law,0,0,2,1.0,[0;4],0.0).unwrap();
    let changed_decision=crate::slot_born::opening_decision(&changed_law,0,0,2,1.0,[0;4],0.0).unwrap();
    assert_eq!(base_decision.openings,1);
    assert_eq!(changed_decision.kind,crate::slot_born::OpeningKind::NaturalStop);
    assert_eq!(changed_decision.openings,0);
    assert!(changed_log.iter().zip(&prior_log).any(|(actual,prior)|(actual-prior).abs()>1e-3));
    assert_eq!(plan.batch(),1);
}
}
