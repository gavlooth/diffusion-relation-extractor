//! Shared, source-grounded feature assembly for training and inference of the four output heads.
//! Gold identities may select loss-eligible pair rows, but never enter a neural feature.
use std::collections::BTreeMap;
use std::{borrow::Cow,cell::RefCell,rc::Rc,sync::Arc};
use burn::prelude::*;
use burn::tensor::IndexingUpdateOp;
use dre_relations::{DocumentEntities,Entity,PairFeatures,SlotPlan,TokenSpan};
use dre_relations::boundary_pair::{BoundaryCandidates,BoundaryPairOutput,BoundaryRole};
use dre_relations::pointer::{PointerStepOutput,SourcePointerContext,SourcePointerDocument};
use dre_relations::joint_circuit::{CircuitCall,CircuitEvidence,RelationDomains};
use dre_relations::fact_output::FactOutputFeatures;
use dre_relations::duplicate_fact::FactLocation;
use dre_relations::same_entity::{LinkBatch,LinkMention};
use dre_relations::factor_constraints::{EntityFacts,TypeProvenance};
use dre_relations::learned_output::probability_entropy;
use dre_relations::commitment::CommitState;
use crate::{RelationExtractor,RelationExtractorConfig};

#[derive(Clone,Debug)]
pub struct ProvidedEntity {
    pub row:usize,pub document:usize,pub entity:usize,pub id:String,
    pub mentions:Vec<(usize,usize)>,pub selected_alias:(usize,usize),pub facts:Option<EntityFacts>,
}
#[derive(Clone,Debug)]
pub struct FactRow {
    pub row:usize,pub document:usize,pub document_index:usize,pub query:usize,
    pub subject_span:Option<(usize,usize)>,pub object_span:Option<(usize,usize)>,
    pub subject_mention:Option<usize>,pub object_mention:Option<usize>,pub positive_label:usize,
}
/// Diagnostic choices for every real query, captured before output-head row exclusions.
#[derive(Clone,Debug,serde::Serialize)]
pub struct QueryEndpoint {
    pub row:usize,pub document:usize,pub query:usize,pub round:usize,
    pub subject_span:Option<(usize,usize)>,pub object_span:Option<(usize,usize)>,
    pub retained_relation:Option<usize>,pub retained_no_relation:bool,pub zero_mass:bool,
    pub subject_none:bool,pub object_none:bool,pub source_query_plan:bool,
}
pub struct PreparedOutputHeads {
    pub fact_rows:Vec<FactRow>,pub fact:FactOutputFeatures,pub duplicate_base:Tensor<2>,
    pub fact_locations:Vec<Option<FactLocation>>,pub relation_domains:RelationDomains,
    pub link_batch:Arc<LinkBatch>,pub observed_entities:Arc<Vec<Option<(usize,usize,usize)>>>,
    pub prelink_pairs:Vec<Option<(usize,usize)>>,
    pub prelink_facts:Arc<Vec<Vec<Vec<EntityFacts>>>>,pub query_indices:Vec<usize>,
    pub full_local_energy:Tensor<3>,
    pub full_relation_probabilities:Tensor<3>,
    /// Boundary owner-pair index for each fact row; retained NO_RELATION has no fact row.
    pub owner_indices:Vec<usize>,
    pub fixed_labels:Vec<Option<usize>>,
    /// Counts of real queries omitted because the chosen spans have zero circuit mass, by batch row.
    pub zero_mass_relation_rows:Vec<usize>,
}

/// Fixed supplied endpoints and bank metadata for one A5 relation chain. A graph is reused
/// whenever the same set of relation rows is live; retained NO_RELATION and impossible
/// span evidence still remove their rows exactly as in the ordinary preparation path.
/// Ontology preparation shares the same immutable config/bank lifetime as this live-mask cache;
/// new physical plans or changed facts/configs require a new chain, not a process-global graph.
pub(crate) struct PairChainHeads {
    pub candidates:BoundaryCandidates,
    pub boundary:BoundaryPairOutput,
    span_evidence:CircuitEvidence,
    rows:Vec<FactRow>,
    geometry:Vec<[f32;3]>,
    document_bytes:BTreeMap<(usize,usize),usize>,
    link_batch:Arc<LinkBatch>,
    observed:Arc<Vec<Option<(usize,usize,usize)>>>,
    facts:Arc<Vec<Vec<Vec<EntityFacts>>>>,
    pairs:Vec<Option<(usize,usize)>>,
    ontology:crate::guidance::PreparedOntology,
    graphs:RefCell<BTreeMap<Vec<bool>,Rc<crate::guidance::OutputHeadGraph>>>,
    local:Tensor<3>,
    forbidden:Tensor<3,Bool>,
    no_relation:Tensor<3,Bool>,
    relation_domains:RelationDomains,
}

pub(crate) fn prepare_pair_chain(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,relation_domains:&RelationDomains,
    pairs:&PairFeatures,context:&SourcePointerContext,first:&PointerStepOutput,state:&dre_relations::pointer::PointerState,
    supplied:&CircuitEvidence,source_docs:&[SourcePointerDocument<'_>],provided:&[ProvidedEntity],
    mention_selection:Option<&dyn Fn(&LinkMention)->bool>)->Result<PairChainHeads,String>{
    let candidates=BoundaryCandidates::fixed(context,state,first);
    let boundary=candidates.fixed_output();
    let span_evidence=chosen_span_evidence(supplied,&candidates,&boundary);
    let device=pairs.pairs.device();
    dre_core::publish_pending_cuda_work(&device).map_err(|error|format!("publishing pair-chain preparation: {error:?}"))?;
    let docs:BTreeMap<_,_>=source_docs.iter().map(|doc|((doc.row,doc.document),doc)).collect();
    let doc_indices:BTreeMap<_,_>=docs.keys().copied().enumerate().map(|(index,key)|(key,index)).collect();
    let (facts,inventory,observed,lookup)=provided_inventory(plan,&docs,Some(provided))?;
    let selected_aliases=provided.iter().map(|entity|((entity.row,entity.document,entity.entity),entity.selected_alias)).collect::<BTreeMap<_,_>>();
    let (b,m)=(plan.batch(),plan.slots_per_row());
    let mut rows=Vec::with_capacity(plan.slot_count());let mut geometry=Vec::with_capacity(plan.slot_count());
    let mut resolved=vec![None;b*m];
    for (index,owners) in candidates.owners.chunks_exact(2).enumerate(){
        let (subject,object)=(&owners[0],&owners[1]);
        if subject.role!=BoundaryRole::Subject||object.role!=BoundaryRole::Object||subject.row!=object.row
            ||subject.query!=object.query||subject.document!=object.document{return Err("boundary roles are not paired in query order".into());}
        let (row,document,query)=(subject.row,subject.document,subject.query);
        let doc=docs.get(&(row,document)).ok_or("missing learned-output source document")?;
        if doc.text.is_empty(){return Err("real learned query has an empty source document".into());}
        let slot=plan.slot(row,query).ok_or("boundary owner does not identify a real query")?;
        if slot.document!=document{return Err("boundary owner does not match its query source document".into());}
        let spans=[boundary.chosen[2*index],boundary.chosen[2*index+1]];
        let entities=[slot.subject,slot.object];let mut mentions=[None;2];
        for role in 0..2{
            if let Some(span)=spans[role]{
                if selected_aliases.get(&(row,document,entities[role]))!=Some(&span){return Err("pair endpoint differs from its selected source alias".into());}
                mentions[role]=Some(*lookup.get(&(row,document,entities[role],span))
                    .ok_or("fixed boundary is not an observed provided mention")?);
            }
        }
        if mentions.iter().all(Option::is_some){resolved[row*m+query]=Some((slot.subject,slot.object));}
        rows.push(FactRow{row,document,document_index:doc_indices[&(row,document)],query,
            subject_span:spans[0],object_span:spans[1],subject_mention:mentions[0],object_mention:mentions[1],
            positive_label:config.no_relation_label()});
        geometry.push(span_geometry(spans));
    }
    let ontology=crate::guidance::PreparedOntology::new(config)?;
    let graph=crate::guidance::output_head_graph(config,&ontology,plan,&resolved,&facts,&device)?;
    let local=graph.topology.zero_padding(model.energy.local.forward(
        graph.topology.zero_padding(pairs.pairs.clone().cast(burn::tensor::DType::F32))));
    let r=config.ontology.labels.len();
    let forbidden=Tensor::from_data(TensorData::new(graph.allowed_positive.iter()
        .flat_map(|mask|mask.iter().map(|&allowed|!allowed)).collect::<Vec<_>>(),[b,m,r]),&device);
    let mut nr_mask=vec![false;r];nr_mask[config.no_relation_label()]=true;
    let no_relation=Tensor::<1,Bool>::from_data(TensorData::new(nr_mask,[r]),&device).reshape([1,1,r]).expand([b,m,r]);
    let document_bytes=docs.iter().map(|(&key,doc)|(key,doc.text.len())).collect();
    let key=vec![true;rows.len()];let mut graphs=BTreeMap::new();graphs.insert(key,Rc::new(graph));
    let link_batch=Arc::new(prepare_link_batch(inventory,mention_selection)?);
    Ok(PairChainHeads{candidates,boundary,span_evidence,rows,geometry,link_batch,observed:Arc::new(observed),
        facts:Arc::new(facts),pairs:resolved,ontology,graphs:RefCell::new(graphs),local,forbidden,no_relation,document_bytes,
        relation_domains:relation_domains.clone()})
}

type ProvidedInventory=(Vec<Vec<Vec<EntityFacts>>>,Vec<LinkMention>,Vec<Option<(usize,usize,usize)>>,
    BTreeMap<(usize,usize,usize,(usize,usize)),usize>);
fn provided_inventory(plan:&SlotPlan,docs:&BTreeMap<(usize,usize),&SourcePointerDocument<'_>>,
    provided:Option<&[ProvidedEntity]>)->Result<ProvidedInventory,String>{
    let mut facts:Vec<Vec<Vec<EntityFacts>>>=(0..plan.batch()).map(|row|
        (0..plan.documents_in_row(row)).map(|_|Vec::new()).collect()).collect();
    let mut inventory=Vec::new();let mut observed=Vec::new();let mut lookup=BTreeMap::new();
    if let Some(bank)=provided{
        let mut bank:Vec<_>=bank.iter().collect();bank.sort_by_key(|entity|(entity.row,entity.document,entity.entity));
        for entity in bank{
            let doc=docs.get(&(entity.row,entity.document)).ok_or("missing provided source document")?;
            let entities=&mut facts[entity.row][entity.document];
            if entity.entity!=entities.len(){return Err("provided entity indices are not contiguous within their source document".into());}
            if !entity.mentions.contains(&entity.selected_alias){return Err("selected entity alias is absent from its source mentions".into());}
            entities.push(entity.facts.clone().unwrap_or_else(||unknown(entity.id.clone())));
            for &span in &entity.mentions{
                let index=inventory.len();inventory.push(mention(doc,span)?);observed.push(Some((entity.row,entity.document,entity.entity)));
                lookup.entry((entity.row,entity.document,entity.entity,span)).or_insert(index);
            }
        }
    }
    Ok((facts,inventory,observed,lookup))
}

fn span_geometry(spans:[Option<(usize,usize)>;2])->[f32;3]{
    let lengths=spans.map(|span|span.map_or(0.0,|span|((span.1-span.0) as f32).ln_1p()));
    let gap=match(spans[0],spans[1]){
        (Some(subject),Some(object))=>{let gap=object.0 as f64-subject.1 as f64;(gap.signum()*gap.abs().ln_1p()) as f32},
        _=>0.0,
    };
    [lengths[0],lengths[1],gap]
}

fn prepare_link_batch(inventory:Vec<LinkMention>,selection:Option<&dyn Fn(&LinkMention)->bool>)->Result<LinkBatch,String>{
    let mut documents=BTreeMap::<(usize,usize),Vec<usize>>::new();
    for (index,mention) in inventory.iter().enumerate(){
        if selection.is_none_or(|selection|selection(mention)){documents.entry((mention.row,mention.document)).or_default().push(index);}
    }
    let mut pairs=Vec::new();
    for mentions in documents.values(){for left in 0..mentions.len(){for right in left+1..mentions.len(){pairs.push((mentions[left],mentions[right]));}}}
    LinkBatch::with_pairs(inventory,pairs).map_err(|e|e.to_string())
}
fn gpu_index(value:usize,axis_len:usize)->i32{
    debug_assert!(value<axis_len,"host index {value} exceeds source axis {axis_len}");
    debug_assert!(value<=i32::MAX as usize,"host index {value} exceeds the GPU i32 index range");
    value as i32
}
fn int(values:Vec<i32>,axis_len:usize,device:&Device)->Tensor<1,Int>{
    debug_assert!(values.iter().all(|&value|value>=0&&(value as usize)<axis_len),"GPU indices contain a negative sentinel or exceed source axis {axis_len}");
    let n=values.len();Tensor::from_data(TensorData::new(values,[n]),device)
}
fn matrix(values:Vec<f32>,rows:usize,width:usize,device:&Device)->Tensor<2>{Tensor::from_data(TensorData::new(values,[rows,width]),device)}
fn unknown(id:String)->EntityFacts{EntityFacts{id,canonical_id:None,types:Vec::new(),provenance:TypeProvenance::Unknown,types_complete:false}}
fn aligned(doc:&SourcePointerDocument<'_>,span:(usize,usize))->Result<TokenSpan,String>{
    let raw=dre_text::ByteSpan::new(span.0,span.1).map_err(|e|e.to_string())?;
    if span.1>doc.text.len()||!doc.text.is_char_boundary(span.0)||!doc.text.is_char_boundary(span.1){return Err("output mention is not source-grounded UTF-8".into());}
    dre_relations::plan::raw_covers_to_tokens(doc.token_offsets.iter().copied(),raw.start(),raw.end()).ok_or("output mention has no source-token overlap".into())
}
fn mention(doc:&SourcePointerDocument<'_>,span:(usize,usize))->Result<LinkMention,String>{
    let tokens=aligned(doc,span)?;
    Ok(LinkMention{row:doc.row,document:doc.document,token_start:doc.first_token+tokens.start,
        token_end:doc.first_token+tokens.end,byte_start:span.0,byte_end:span.1,text:doc.text[span.0..span.1].to_owned()})
}

fn pointer_entropy(probabilities:Tensor<3>,outside:Tensor<3,Bool>,observed:Tensor<3,Bool>)->Tensor<3>{
    let [b,m,k]=probabilities.dims();
    debug_assert_eq!(outside.dims(),[b,m,k]);debug_assert_eq!(observed.dims(),[b,m,1]);
    // Invalid channels and supplied fields are not predicted entropy inputs. Select them
    // before the log, then select the exact supplied-field constant after the reduction.
    let probabilities=probabilities.mask_fill(outside,0.0).mask_fill(observed.clone().expand([b,m,k]),0.0);
    probability_entropy(probabilities.reshape([b*m,k])).reshape([b,m,1]).mask_fill(observed,0.0)
}

/// Pool only actual decoded ordered span pairs. Reusing identical neural inputs is a computation
/// optimization, not an entity link or an output deduplication decision.
fn decoded_pair_context(model:&RelationExtractor,plan:&SlotPlan,context:&SourcePointerContext,
    rows:&[FactRow],documents:&BTreeMap<(usize,usize),&SourcePointerDocument<'_>>,selected:Option<&[bool]>)->Result<Tensor<3>,String>{
    let source=context.h_final.clone().inner();let device=source.device();let [b,_,h]=source.dims();
    debug_assert_eq!(b,plan.batch());debug_assert_eq!(context.h_final.dims()[1],plan.tokens());
    let mut pooled=Vec::with_capacity(b);let mut candidates=Vec::with_capacity(b);let mut lengths=Vec::with_capacity(b);
    let mut keys=BTreeMap::new();
    for row in 0..b{
        let mut row_entities=Vec::new();let mut row_pairs=Vec::new();let mut row_lengths=Vec::new();
        for document in 0..plan.documents_in_row(row){
            let doc=documents.get(&(row,document)).ok_or("missing decoded energy source document")?;
            debug_assert_eq!(doc.first_token,plan.document_range(row,document).0);
            debug_assert_eq!(doc.token_offsets.len(),plan.document_range(row,document).1-plan.document_range(row,document).0+1);
            row_lengths.push(doc.token_offsets.len());
            let mut spans=BTreeMap::new();let mut entities=Vec::new();let mut pairs=Vec::new();let mut pair_indices=BTreeMap::new();
            for fact in rows.iter().filter(|fact|fact.row==row&&fact.document==document
                &&selected.is_none_or(|mask|mask[fact.row*plan.slots_per_row()+fact.query])){
                let (Some(subject),Some(object))=(fact.subject_span,fact.object_span)else{continue;};
                let mut pool=|span|->Result<usize,String>{
                    if let Some(&index)=spans.get(&span){return Ok(index);}
                    let index=entities.len();entities.push(Entity::provided(vec![aligned(doc,span)?]));spans.insert(span,index);Ok(index)
                };
                let pair=(pool(subject)?,pool(object)?);
                let next=pairs.len();let index=*pair_indices.entry(pair).or_insert_with(||{pairs.push(pair);next});
                keys.insert((row,fact.query),(document,index));
            }
            row_entities.push(DocumentEntities{entities});row_pairs.push(pairs);
        }
        pooled.push(row_entities);candidates.push(row_pairs);lengths.push(row_lengths);
    }
    let layout=dre_core::DocumentLayout::packed(lengths,plan.tokens());
    let pooled_plan=SlotPlan::new_resolved(&layout,&pooled,candidates).map_err(|e|e.to_string())?;
    if pooled_plan.slot_count()==0{return Ok(Tensor::zeros([b,plan.slots_per_row(),h],&device));}
    let projected=model.pairs.valid().forward(source,&pooled_plan.tensors(&device)).pairs;
    let width=pooled_plan.slots_per_row();let mut lookups=Vec::with_capacity(b);
    for slots in pooled_plan.rows(){
        let mut within=BTreeMap::new();let mut counts=BTreeMap::<usize,usize>::new();
        for (query,slot) in slots.iter().enumerate(){let index=counts.entry(slot.document).or_default();within.insert((slot.document,*index),query);*index+=1;}
        lookups.push(within);
    }
    let mut queries=Vec::new();let mut pool_indices=Vec::new();
    for ((row,query),pair) in keys{
        queries.push(gpu_index(row*plan.slots_per_row()+query,b*plan.slots_per_row()));
        pool_indices.push(gpu_index(row*width+lookups[row][&pair],b*width));
    }
    debug_assert_eq!(projected.dims(),[b,width,h]);
    let count=queries.len();let updates=projected.reshape([b*width,h]).select(0,int(pool_indices,b*width,&device));
    Ok(Tensor::<2>::zeros([b*plan.slots_per_row(),h],&device)
        .select_assign(0,int(queries,b*plan.slots_per_row(),&device),updates.reshape([count,h]),IndexingUpdateOp::Assign)
        .reshape([b,plan.slots_per_row(),h]))
}
/// Condition on the exact selected token values, not a second tokenization of raw byte spans.
/// An externally supplied endpoint wins even when the learned role readout chooses NONE.
fn chosen_span_evidence(supplied:&CircuitEvidence,candidates:&BoundaryCandidates,boundary:&BoundaryPairOutput)->CircuitEvidence {
    let [b,m,fields]=supplied.values.dims();assert_eq!(fields,5);
    assert_eq!(candidates.owners.len(),boundary.chosen_tokens.len());
    let mut values=supplied.values.to_data().try_to_vec_as::<i64>().expect("supplied circuit values");
    let supplied_known=supplied.known.clone().int().to_data().try_to_vec_as::<i32>().expect("supplied circuit mask");
    let mut known=vec![false;b*m*5];
    for (owner,tokens) in candidates.owners.iter().zip(&boundary.chosen_tokens) {
        let first=if owner.role==BoundaryRole::Subject {1}else{3};
        for side in 0..2 {
            let index=(owner.row*m+owner.query)*5+first+side;
            if supplied_known[index]==0 {values[index]=tokens[side] as i64;}
            known[index]=true;
        }
    }
    CircuitEvidence::from_host(values,known,b,m,&supplied.values.device())
}


pub fn prepare_head_batch(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,relation_domains:&RelationDomains,pairs:&PairFeatures,
    context:&SourcePointerContext,last:&PointerStepOutput,circuit:&CircuitCall,supplied:&CircuitEvidence,
    candidates:&BoundaryCandidates,boundary:&BoundaryPairOutput,source_docs:&[SourcePointerDocument<'_>],
    provided:Option<&[ProvidedEntity]>,mention_selection:Option<&dyn Fn(&LinkMention)->bool>,retained:Option<&CommitState>)->Result<PreparedOutputHeads,String>{
    prepare_head_batch_observed(model,config,plan,relation_domains,pairs,context,last,circuit,supplied,candidates,boundary,
        source_docs,provided,mention_selection,retained,None)
}
/// Optional endpoint capture reuses the already selected BoundaryPair choices and relation mask.
pub fn prepare_head_batch_observed(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,relation_domains:&RelationDomains,pairs:&PairFeatures,
    context:&SourcePointerContext,last:&PointerStepOutput,circuit:&CircuitCall,supplied:&CircuitEvidence,
    candidates:&BoundaryCandidates,boundary:&BoundaryPairOutput,source_docs:&[SourcePointerDocument<'_>],
    provided:Option<&[ProvidedEntity]>,mention_selection:Option<&dyn Fn(&LinkMention)->bool>,retained:Option<&CommitState>,
    endpoints:Option<&mut Vec<QueryEndpoint>>)->Result<PreparedOutputHeads,String>{
    let source=HeadBatchSource::Fresh {supplied,source_docs,provided,mention_selection};
    prepare_head_batch_impl(model,config,plan,relation_domains,pairs,context,last,circuit,candidates,boundary,
        source,retained,endpoints)
}

pub(crate) fn prepare_pair_round(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,pairs:&PairFeatures,
    context:&SourcePointerContext,last:&PointerStepOutput,circuit:&CircuitCall,
    retained:&CommitState,chain:&PairChainHeads)->Result<PreparedOutputHeads,String>{
    prepare_head_batch_impl(model,config,plan,&chain.relation_domains,pairs,context,last,circuit,&chain.candidates,&chain.boundary,
        HeadBatchSource::PairChain(chain),Some(retained),None)
}

/// Fresh preparation consumes bank inputs; a prepared chain already owns that fixed metadata.
enum HeadBatchSource<'a,'source> {
    Fresh {supplied:&'a CircuitEvidence,source_docs:&'a [SourcePointerDocument<'source>],
        provided:Option<&'a [ProvidedEntity]>,mention_selection:Option<&'a dyn Fn(&LinkMention)->bool>},
    PairChain(&'a PairChainHeads),
}

fn prepare_head_batch_impl(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,relation_domains:&RelationDomains,pairs:&PairFeatures,
    context:&SourcePointerContext,last:&PointerStepOutput,circuit:&CircuitCall,
    candidates:&BoundaryCandidates,boundary:&BoundaryPairOutput,source:HeadBatchSource<'_,'_>,
    retained:Option<&CommitState>,
    mut endpoints:Option<&mut Vec<QueryEndpoint>>)->Result<PreparedOutputHeads,String>{
    let device=last.annotations.relation.device();let [b,m,r]=last.annotations.relation.dims();let h=config.denoiser.hidden;
    debug_assert_eq!([b,m],[plan.batch(),plan.slots_per_row()]);
    debug_assert_eq!(context.h_final.dims(),[b,plan.tokens(),h]);
    debug_assert_eq!(context.none,plan.tokens());
    debug_assert_eq!(pairs.pairs.dims(),[b,m,h]);
    debug_assert_eq!(boundary.selected_span_features.dims(),[2*plan.slot_count(),h]);
    debug_assert_eq!(candidates.scored_roles.len(),boundary.selected_indices.dims()[0]);
    debug_assert!(candidates.scored_roles.iter().all(|&role|role<candidates.owners.len()));
    debug_assert_eq!(candidates.field_observed.dims(),[b,m,4]);
    let n=plan.slot_count();
    if candidates.owners.len()!=2*n||boundary.chosen.len()!=2*n||boundary.chosen_tokens.len()!=2*n||last.hidden.dims()!=[b,m,h]
        ||last.pointers.token.iter().any(|field|field.dims()!=[b,m,context.none+1]){
        return Err("learned output batch does not match terminal query layout".into());
    }
    let (chain,docs,provided,mention_selection,span_evidence)=match source {
        HeadBatchSource::Fresh {supplied,source_docs,provided,mention_selection}=>(None,
            source_docs.iter().map(|doc|((doc.row,doc.document),doc)).collect::<BTreeMap<_,_>>(),
            provided,mention_selection,chosen_span_evidence(supplied,candidates,boundary)),
        HeadBatchSource::PairChain(chain)=>(Some(chain),BTreeMap::new(),None,None,chain.span_evidence.clone()),
    };
    let doc_indices:BTreeMap<_,_>=docs.keys().copied().enumerate().map(|(index,key)|(key,index)).collect();
    let relation_logits=relation_domains.mask_logits(circuit.relation_given_spans(&span_evidence));
    let zero_mass=relation_logits.clone().max_dim(2).equal_elem(f32::NEG_INFINITY);
    // Impossible endpoint evidence has zero mass, not an invented normalized distribution.
    // Remove it from output rows below; selecting zeros also keeps unused feature arithmetic safe.
    let full_relation_probabilities=burn::tensor::activation::softmax(
        relation_logits.mask_fill(zero_mass.clone().expand([b,m,r]),0.0),2)
        .mask_fill(zero_mass.clone().expand([b,m,r]),0.0);
    // All five values are exact integer metadata. Packing them does not round probabilities,
    // and no score-network/RNG operation moves across a round.
    let round_data=chain.map(|chain|{
        let answer=retained.expect("pair chains retain relation decisions per round");
        let positive=relation_domains.mask_logits(full_relation_probabilities.clone().mask_fill(chain.no_relation.clone(),-1.0));
        Tensor::cat(vec![zero_mass.clone().int(),answer.known.clone().slice([0..b,0..m,0..1]).int(),
            answer.values.clone().slice([0..b,0..m,0..1]),positive.clone().argmax(2),
            relation_domains.mask_logits(positive.mask_fill(chain.forbidden.clone(),-1.0)).argmax(2)],2)
            .to_data().try_to_vec_as::<i32>().map_err(|e|e.to_string())
    }).transpose()?;
    let zero_mass_relation=if let Some(data)=&round_data {(0..b*m).map(|flat|data[flat*5]).collect()}
        else{zero_mass.clone().int().to_data().try_to_vec_as::<i32>().map_err(|e|e.to_string())?};
    let zero_mass_relation_rows=plan.rows().iter().enumerate().map(|(row,slots)|
        (0..slots.len()).filter(|&query|zero_mass_relation[row*m+query]!=0).count()).collect();
    let (mut facts,mut inventory,mut observed,provided_lookup)=if let Some(chain)=chain {
        (Cow::Borrowed(chain.facts.as_ref()),Vec::new(),Cow::Borrowed(chain.observed.as_ref()),BTreeMap::new())
    }else{
        let (facts,inventory,observed,lookup)=provided_inventory(plan,&docs,provided)?;
        (Cow::Owned(facts),inventory,Cow::Owned(observed),lookup)
    };
    let selected_aliases=provided.into_iter().flatten().map(|entity|((entity.row,entity.document,entity.entity),entity.selected_alias)).collect::<BTreeMap<_,_>>();
    let mut rows=Vec::with_capacity(n);let mut query_indices=Vec::with_capacity(n);let mut prelink_pairs=vec![None;b*m];
    let retained_filled=retained.filter(|_|chain.is_none()).map(|answer|answer.known.clone().int().to_data().try_to_vec_as::<i32>().expect("committed fields"));
    let retained_values=retained.filter(|_|chain.is_none()).map(|answer|answer.values.to_data().try_to_vec_as::<i32>().expect("committed choices"));
    let fixed_relation=|flat:usize|if let Some(data)=&round_data {
        (data[flat*5+1]!=0).then_some(data[flat*5+2] as usize)
    }else{retained_filled.as_ref().filter(|filled|filled[flat*5]!=0)
        .map(|_|retained_values.as_ref().expect("committed values")[flat*5] as usize)};
    let mut owner_indices=Vec::with_capacity(n);let mut fixed_labels=Vec::with_capacity(n);
    let mut geometry=Vec::with_capacity(n*3);
    let scored_roles:std::collections::BTreeSet<_>=candidates.scored_roles.iter().copied().collect();
    for (index,owners) in candidates.owners.chunks_exact(2).enumerate(){
        if let Some(chain)=chain{
            let row=&chain.rows[index];let flat=row.row*m+row.query;let fixed=fixed_relation(flat);
            if zero_mass_relation[flat]!=0||fixed==Some(config.no_relation_label()){continue;}
            rows.push(row.clone());query_indices.push(flat);prelink_pairs[flat]=chain.pairs[flat];
            owner_indices.push(index);fixed_labels.push(fixed);geometry.extend(chain.geometry[index]);
            continue;
        }
        let (subject,object)=(&owners[0],&owners[1]);
        if subject.role!=BoundaryRole::Subject||object.role!=BoundaryRole::Object||subject.row!=object.row||subject.query!=object.query||subject.document!=object.document{return Err("boundary roles are not paired in query order".into());}
        let (row,document,query)=(subject.row,subject.document,subject.query);
        debug_assert!(row<b&&query<m&&document<plan.documents_in_row(row));
        let doc=docs.get(&(row,document)).ok_or("missing learned-output source document")?;
        let spans=[boundary.chosen[2*index],boundary.chosen[2*index+1]];
        let slot=plan.slot(row,query).ok_or("boundary owner does not identify a real query")?;
        if slot.document!=document{return Err("boundary owner does not match its query source document".into());}
        let flat=row*m+query;let fixed_label=fixed_relation(flat);
        if let Some(endpoints)=endpoints.as_deref_mut(){
            endpoints.push(QueryEndpoint{row,document,query,round:0,subject_span:spans[0],object_span:spans[1],
                retained_relation:fixed_label,retained_no_relation:fixed_label==Some(config.no_relation_label()),
                zero_mass:zero_mass_relation[flat]!=0,subject_none:spans[0].is_none(),object_none:spans[1].is_none(),
                source_query_plan:plan.is_source_query_plan()});
        }
        if zero_mass_relation[flat]!=0||fixed_label==Some(config.no_relation_label()){continue;}
        owner_indices.push(index);fixed_labels.push(fixed_label);
        let mut mentions=[None;2];let mut logical=[None;2];
        for role in 0..2{
            let predicted=scored_roles.contains(&(2*index+role));
            let Some(span)=spans[role]else{continue;};
            if provided.is_some()&&!predicted{
                let entity=if role==0{slot.subject}else{slot.object};
                if selected_aliases.get(&(row,document,entity))!=Some(&span){return Err("provided endpoint differs from its selected source alias".into());}
                mentions[role]=Some(*provided_lookup.get(&(row,document,entity,span)).ok_or("fixed boundary is not an observed provided mention")?);
                logical[role]=Some(entity);
            }else{
                let mention_index=inventory.len();inventory.push(mention(doc,span)?);observed.to_mut().push(None);mentions[role]=Some(mention_index);
                logical[role]=Some(facts[row][document].len());facts.to_mut()[row][document].push(unknown(format!("mention_{mention_index}")));
            }
        }
        let flat=row*m+query;query_indices.push(flat);
        if let (Some(subject),Some(object))=(logical[0],logical[1]){prelink_pairs[flat]=Some((subject,object));}
        if doc.text.is_empty(){return Err("real learned query has an empty source document".into());}
        geometry.extend(span_geometry(spans));
        rows.push(FactRow{row,document,document_index:doc_indices[&(row,document)],query,subject_span:spans[0],object_span:spans[1],
            subject_mention:mentions[0],object_mention:mentions[1],positive_label:config.no_relation_label()});
    }
    let n=rows.len();
    let query_index=int(query_indices.iter().map(|&index|gpu_index(index,b*m)).collect(),b*m,&device);
    let relation=full_relation_probabilities.clone().reshape([b*m,r]).select(0,query_index.clone());
    let graph=if let Some(chain)=chain{
        let live=chain.rows.iter().map(|row|{
            let flat=row.row*m+row.query;zero_mass_relation[flat]==0&&fixed_relation(flat)!=Some(config.no_relation_label())
        }).collect::<Vec<_>>();
        let mut graphs=chain.graphs.borrow_mut();
        if let Some(graph)=graphs.get(&live){graph.clone()}else{
            dre_core::publish_pending_cuda_work(&device).map_err(|error|format!("publishing output graph preparation: {error:?}"))?;
            let graph=Rc::new(crate::guidance::output_head_graph(config,&chain.ontology,plan,&prelink_pairs,&facts,&device)?);
            graphs.insert(live,graph.clone());graph
        }
    }else{
        dre_core::publish_pending_cuda_work(&device).map_err(|error|format!("publishing output graph preparation: {error:?}"))?;
        let ontology=crate::guidance::PreparedOntology::new(config)?;
        Rc::new(crate::guidance::output_head_graph(config,&ontology,plan,&prelink_pairs,&facts,&device)?)
    };
    dre_core::profile::memory_phase("heads_output_head_graph",&device,||serde_json::json!({"fact_rows":n,"labels":r,
        "slots":[b,m],"energy_edges":graph.topology.edge_count(),"factor_index_bytes":graph.factors.index_bytes()}).to_string());
    let allowed:Vec<_>=query_indices.iter().map(|&flat|&graph.allowed_positive[flat]).collect();
    let nr=config.no_relation_label();
    let (raw_argmax,allowed_argmax)=if let Some(data)=&round_data {
        (query_indices.iter().map(|&flat|data[flat*5+3]).collect(),query_indices.iter().map(|&flat|data[flat*5+4]).collect())
    }else if n==0 {(Vec::new(),Vec::new())}else{
        let mut nr_mask=vec![false;r];nr_mask[nr]=true;
        let nr_mask=Tensor::<1,Bool>::from_data(TensorData::new(nr_mask,[r]),&device).reshape([1,r]).expand([n,r]);
        let positive=relation_domains.mask_logits(full_relation_probabilities.clone()).reshape([b*m,r])
            .select(0,query_index.clone()).mask_fill(nr_mask,-1.0);
        let raw=positive.clone().argmax(1).reshape([n]).to_data().try_to_vec_as::<i32>().map_err(|e|e.to_string())?;
        let forbidden:Vec<bool>=allowed.iter().enumerate().flat_map(|(index,mask)|{
            let row=&rows[index];mask.iter().enumerate().map(move|(label,&allowed)|
                !allowed||!relation_domains.contains(row.row,row.query,label))
        }).collect();
        let allowed_mask=Tensor::<2,Bool>::from_data(TensorData::new(forbidden,[n,r]),&device);
        let allowed=positive.mask_fill(allowed_mask,f32::NEG_INFINITY).argmax(1).reshape([n]).to_data().try_to_vec_as::<i32>().map_err(|e|e.to_string())?;
        (raw,allowed)
    };
    debug_assert!(raw_argmax.iter().chain(&allowed_argmax).all(|&label|label>=0&&(label as usize)<r),"relation argmax index outside the ontology");
    let mut labels=vec![nr;b*m];
    for index in 0..n{
        let any=allowed[index].iter().enumerate().any(|(label,&value)|value&&relation_domains.contains(rows[index].row,rows[index].query,label));
        let raw=raw_argmax[index] as usize;
        if fixed_labels[index].is_some_and(|label|!relation_domains.contains(rows[index].row,rows[index].query,label)){
            return Err("retained relation is outside the requested output schema".into());
        }
        let label=fixed_labels[index].unwrap_or_else(||if any{allowed_argmax[index] as usize}else{raw});
        rows[index].positive_label=label;
        if prelink_pairs[query_indices[index]].is_some(){labels[query_indices[index]]=label;}
    }
    let categorical=int(labels.iter().map(|&label|gpu_index(label,r)).collect(),r,&device).reshape([b,m]);
    let (local,terms)=if let Some(chain)=chain{
        model.energy.output_features_categorical_from_local(chain.local.clone(),categorical,&graph.topology,&graph.factors)
    }else{
        let pair_context=if provided.is_none(){decoded_pair_context(model,plan,context,&rows,&docs,None)?}
            else if candidates.scored_roles.is_empty(){pairs.pairs.clone()}
            else{
                let mut predicted=vec![false;b*m];
                for &role in &candidates.scored_roles{
                    let owner=&candidates.owners[role];predicted[owner.row*m+owner.query]=true;
                }
                let decoded=decoded_pair_context(model,plan,context,&rows,&docs,Some(&predicted))?;
                let decoded=if pairs.pairs.device().is_autodiff(){decoded.autodiff()}else{decoded};
                let predicted=Tensor::<3,Bool>::from_data(TensorData::new(predicted,[b,m,1]),&device).expand(pairs.pairs.dims());
                pairs.pairs.clone().mask_where(predicted,decoded)
            };
        if provided.is_some(){model.energy.output_features_categorical(pair_context,categorical,&graph.topology,&graph.factors)}
            else{model.energy.valid().output_features_categorical(pair_context,categorical,&graph.topology,&graph.factors)}
    };
    dre_core::profile::memory_phase("heads_energy_output_features",&device,||serde_json::json!({"local":local.dims(),"terms":terms.dims(),
        "energy_edges":graph.topology.edge_count(),"labels":r}).to_string());
    let full_local_energy=local.clone();
    let compact=|value:Tensor<3>,width|value.reshape([b*m,width]).select(0,query_index.clone());
    let query_hidden=compact(last.hidden.clone(),h);
    let roles=int(owner_indices.iter().map(|&index|gpu_index(2*index,2*plan.slot_count())).collect(),2*plan.slot_count(),&device);
    let subject=boundary.selected_span_features.clone().select(0,roles.clone());
    let object=boundary.selected_span_features.clone().select(0,roles.clone().add_scalar(1));
    // Duplicate links may train pooled source spans, but relation posteriors are readout features.
    let duplicate_relation=if device.is_autodiff(){relation.clone().inner().autodiff()}else{relation.clone()};
    let duplicate_base=Tensor::cat(vec![query_hidden.clone(),subject,object,duplicate_relation],1);
    let token_entropies=if candidates.scored_roles.is_empty(){Tensor::zeros([n,4],&device)}else{
        let mut entropies=Vec::with_capacity(4);
        for (field,probabilities) in candidates.token_probabilities.iter().enumerate(){
            if !candidates.scored_roles.iter().any(|role|role%2==field/2){
                entropies.push(Tensor::zeros([n,1],&device));continue;
            }
            let observed=candidates.field_observed.clone().slice([0..b,0..m,field..field+1]).greater_elem(0.5);
            let entropy=pointer_entropy(probabilities.clone(),context.outside.clone(),observed);
            let entropy=if let Some((filled,cached))=&candidates.committed_token_entropies {
                entropy.mask_where(filled.clone().slice([0..b,0..m,field..field+1]),
                    cached.clone().slice([0..b,0..m,field..field+1]))
            }else{entropy};
            entropies.push(compact(entropy,1));
        }
        Tensor::cat(entropies,1)
    };
    let relation_entropy=probability_entropy(relation.clone()).reshape([n,1]);
    let role_indices=int(owner_indices.iter().flat_map(|&index|[gpu_index(2*index,2*plan.slot_count()),
        gpu_index(2*index+1,2*plan.slot_count())]).collect(),2*plan.slot_count(),&device);
    let select_roles=|value:Tensor<2>,width:usize|value.select(0,role_indices.clone()).reshape([n,width*2]);
    let selected_labels=int(rows.iter().map(|row|gpu_index(row.positive_label,r)).collect(),r,&device).reshape([n,1]);
    let selected_relation_probability=relation.clone().gather(1,selected_labels.clone());
    let selected_relation=if n==0 {Tensor::zeros([0,r],&device)}else{
        Tensor::<1,Int>::arange(0..r as i64,&device).reshape([1,r]).expand([n,r])
            .equal(selected_labels.expand([n,r])).float()
    };
    let fact=FactOutputFeatures{query_hidden,relation_probabilities:relation,
        span_probabilities:select_roles(boundary.selected_probability.clone().unsqueeze_dim(1),1),
        none_probabilities:select_roles(boundary.none_probability.clone().unsqueeze_dim(1),1),
        byte_probabilities:select_roles(boundary.selected_byte_probability.clone(),2),
        entropies:Tensor::cat(vec![relation_entropy,select_roles(boundary.entropies.clone().unsqueeze_dim(1),1),
            token_entropies,select_roles(boundary.selected_byte_entropies.clone(),2)],1),
        local_energy:compact(local,r),energy_terms:compact(terms,5),geometry:matrix(geometry,n,3,&device),
        selected_relation,selected_relation_probability};
    let link_batch=if let Some(chain)=chain{chain.link_batch.clone()}
        else{Arc::new(prepare_link_batch(inventory,mention_selection)?)};
    let fact_locations:Vec<_>=rows.iter().map(|fact|{
        let (Some(subject),Some(object))=(fact.subject_span,fact.object_span)else{return None;};
        Some(FactLocation{document:fact.document_index,subject,object,relation:fact.positive_label,
            document_bytes:chain.map_or_else(||docs[&(fact.row,fact.document)].text.len(),|chain|chain.document_bytes[&(fact.row,fact.document)]),
            source_index:fact.row*m+fact.query})
    }).collect();
    let (facts,observed)=if let Some(chain)=chain{(chain.facts.clone(),chain.observed.clone())}
        else{(Arc::new(facts.into_owned()),Arc::new(observed.into_owned()))};
    Ok(PreparedOutputHeads{fact_rows:rows,fact,duplicate_base,owner_indices,fixed_labels,
        fact_locations,relation_domains:relation_domains.clone(),link_batch,observed_entities:observed,prelink_pairs,prelink_facts:facts,query_indices,
        full_local_energy,full_relation_probabilities,zero_mass_relation_rows})
}

#[derive(Clone,Debug)]
pub struct OutputEntityGroup {
    pub row:usize,pub document:usize,pub mentions:Vec<usize>,pub provided_entity:Option<usize>,
}
pub struct OutputDecisions {
    pub labels:Vec<usize>,pub emitted:Vec<bool>,pub fact_probabilities:Vec<f32>,
    pub entity_of_mention:Vec<usize>,pub entity_groups:Vec<OutputEntityGroup>,
    pub duplicate_representative_for:Vec<Option<usize>>,
    pub hard_repaired:Vec<bool>,pub limited_search_conflicts:Vec<bool>,
    pub relation_probabilities:Vec<f32>,pub constraints:Vec<crate::guidance::DocumentConstraintReport>,
    pub energy_candidates:usize,pub duplicate_pairs_scored:usize,pub same_entity_pairs_scored:usize,
    pub duplicate_links:Vec<(usize,usize,f32)>,pub same_entity_links:Vec<(usize,usize,f32)>,
}

pub const DEBUG_INVALID_FACT_INPUTS_ENV:&str="DRE_DEBUG_INVALID_FACT_INPUTS";

fn fact_input_diagnostic(features:&FactOutputFeatures,failed_row:usize)->serde_json::Value{
    use serde_json::json;
    let mut groups=Vec::with_capacity(11);
    for (name,tensor) in [
        ("query_hidden",&features.query_hidden),("relation_probabilities",&features.relation_probabilities),
        ("span_probabilities",&features.span_probabilities),("none_probabilities",&features.none_probabilities),
        ("byte_probabilities",&features.byte_probabilities),("entropies",&features.entropies),
        ("local_energy",&features.local_energy),("energy_terms",&features.energy_terms),("geometry",&features.geometry),
        ("selected_relation",&features.selected_relation),("selected_relation_probability",&features.selected_relation_probability),
    ]{
        let [rows,width]=tensor.dims();
        let values=match tensor.to_data().try_to_vec_as::<f32>(){
            Ok(values)=>values,Err(error)=>{groups.push(json!({"group":name,"dimensions":[rows,width],"read_error":error.to_string()}));continue;}
        };
        if values.len()!=rows*width||failed_row>=rows{
            groups.push(json!({"group":name,"dimensions":[rows,width],"elements":values.len(),"read_error":"failed output row does not match this input tensor"}));continue;
        }
        let row=&values[failed_row*width..(failed_row+1)*width];
        let first=row.iter().position(|value|!value.is_finite()).map(|column|json!({
            "row":failed_row,"column":column,"flat_index":failed_row*width+column,"value":format!("{:?}",row[column])}));
        let minimum=row.iter().copied().filter(|value|value.is_finite()).reduce(f32::min);
        let maximum=row.iter().copied().filter(|value|value.is_finite()).reduce(f32::max);
        groups.push(json!({"group":name,"dimensions":[rows,width],"failed_row":failed_row,
            "matrix_nonfinite_count":values.iter().filter(|value|!value.is_finite()).count(),
            "nonfinite_in_failed_row":row.iter().filter(|value|!value.is_finite()).count(),
            "first_nonfinite_in_failed_row":first,"minimum_finite_in_failed_row":minimum,"maximum_finite_in_failed_row":maximum}));
    }
    let first=groups.iter().find(|group|!group["first_nonfinite_in_failed_row"].is_null()).map(|group|json!({
        "group":group["group"],"dimensions":group["dimensions"],"location":group["first_nonfinite_in_failed_row"]}));
    let all_finite=groups.iter().all(|group|group["read_error"].is_null()&&group["nonfinite_in_failed_row"]==0);
    json!({"failed_output_index":failed_row,"all_failed_row_inputs_finite":all_finite,"first_invalid_input":first,"groups":groups})
}

fn pointer_row_diagnostic(probabilities:&Tensor<3>,outside:&[bool],shape:[usize;3],row:usize,query:usize)->serde_json::Value{
    use serde_json::json;
    if probabilities.dims()!=shape||row>=shape[0]||query>=shape[1]||outside.len()!=shape.iter().product::<usize>(){
        return json!({"read_error":"pointer row or outside-mask dimensions do not match","dimensions":probabilities.dims(),"outside_dimensions":shape});
    }
    let values=match probabilities.to_data().try_to_vec_as::<f32>(){
        Ok(values)=>values,Err(error)=>return json!({"read_error":error.to_string(),"dimensions":shape}),
    };
    if values.len()!=outside.len(){return json!({"read_error":"pointer tensor element count differs from mask","dimensions":shape});}
    let start=(row*shape[1]+query)*shape[2];
    let values=&values[start..start+shape[2]];let outside=&outside[start..start+shape[2]];
    let term=|value:f32|{let value=f64::from(value);if value==0.0{0.0}else{-(value*value.ln())}};
    let entropy: f64=values.iter().zip(outside).map(|(&value,&outside)|if outside{0.0}else{term(value)}).sum();
    let unmasked: f64=values.iter().copied().map(term).sum();
    let one_hot=values.iter().zip(outside).filter(|(_,outside)|!**outside).all(|(&value,_)|value==0.0||value==1.0)
        &&values.iter().zip(outside).filter(|(value,outside)|!**outside&&**value==1.0).count()==1;
    json!({"dimensions":shape,"physical_row":row,"query":query,"one_hot_on_valid_channels":one_hot,
        "valid_nonfinite_count":values.iter().zip(outside).filter(|(value,outside)|!**outside&&!value.is_finite()).count(),
        "outside_nonfinite_count":values.iter().zip(outside).filter(|(value,outside)|**outside&&!value.is_finite()).count(),
        "cpu_masked_entropy_f64":format!("{entropy:?}"),"cpu_unmasked_entropy_f64":format!("{unmasked:?}"),
        "probabilities":values.iter().map(|value|format!("{value:?}")).collect::<Vec<_>>(),"outside":outside})
}

struct FactFailureInputs<'a>{
    prepared:&'a PreparedOutputHeads,context:&'a SourcePointerContext,candidates:&'a BoundaryCandidates,
}
fn debug_fact_inputs_after_failure(head:&str,inputs:FactFailureInputs<'_>,index:usize,value:f32){
    // Release-capable, debug-only opt-in. Never read features before an ordinary head fails:
    // such a barrier could hide a history-sensitive fusion/ownership error.
    if std::env::var(DEBUG_INVALID_FACT_INPUTS_ENV).as_deref()!=Ok("1"){return;}
    let FactFailureInputs{prepared,context,candidates}=inputs;
    let mut report=fact_input_diagnostic(&prepared.fact,index);
    report["kind"]=serde_json::json!("invalid_fact_input_diagnostic");
    report["head"]=serde_json::json!(head);
    report["first_bad_output_value"]=serde_json::json!(format!("{value:?}"));
    report["query_context"]=serde_json::json!(prepared.fact_rows.get(index).map(|row|serde_json::json!({
        "physical_row":row.row,"document":row.document,"document_index":row.document_index,"query":row.query,
        "subject_span":row.subject_span,"object_span":row.object_span,"positive_label":row.positive_label,
        "subject_mention":row.subject_mention,"object_mention":row.object_mention})));
    report["pointer_entropy_rows"]=if let Some(row)=prepared.fact_rows.get(index){
        match context.outside.to_data().try_to_vec_as::<bool>(){
            Ok(outside)=>serde_json::json!((0..4).map(|field|{
                let mut pointer=pointer_row_diagnostic(&candidates.token_probabilities[field],&outside,context.outside.dims(),row.row,row.query);
                pointer["field"]=serde_json::json!(["subject_start","subject_end","object_start","object_end"][field]);
                pointer["fact_entropy_column"]=serde_json::json!(3+field);
                pointer["role_fully_observed"]=serde_json::json!(candidates.scored_roles.binary_search(&(2*prepared.owner_indices[index]+field/2)).is_err());
                pointer
            }).collect::<Vec<_>>()),
            Err(error)=>serde_json::json!({"read_error":error.to_string()}),
        }
    }else{serde_json::json!({"read_error":"no source query metadata for failed Fact row"})};
    eprintln!("{report}");
}

fn probabilities(head:&str,values:Tensor<1>,failed_fact_inputs:Option<FactFailureInputs<'_>>)->Result<Vec<f32>,String>{
    if std::env::var("DRE_VALIDATION_PROFILE").as_deref()==Ok("1"){
        eprintln!("{}",serde_json::json!({"kind":"validation_probability_readback","head":head,
            "dimensions":values.dims(),"thread":format!("{:?}",std::thread::current().id()),
            "provenance":"lazy graph synchronization; head label does not identify the rejected kernel"}));
    }
    let values=values.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())?;
    if let Some((index,value))=values.iter().enumerate().find(|(_,value)|!value.is_finite()||!(0.0..=1.0).contains(*value)){
        if let Some(inputs)=failed_fact_inputs{debug_fact_inputs_after_failure(head,inputs,index,*value);}
        return Err(format!("{} head={head}; first_bad_index={index}; first_bad_value={value:?}",
            crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT));
    }
    Ok(values)
}

/// Predicted entity groups shared by the deployed decoder and its training trajectory.
pub(crate) fn output_entity_groups(model:&RelationExtractor,context:&SourcePointerContext,prepared:&PreparedOutputHeads,capture:bool)
    ->Result<(Vec<usize>,Vec<OutputEntityGroup>,Vec<(usize,usize,f32)>,usize),String>{
    use dre_relations::same_entity::link_groups;
    let mut entity_of_mention=vec![0;prepared.link_batch.mentions().len()];let mut entity_groups=Vec::new();
    let mut links_out=Vec::new();let mut count=0;
    if prepared.observed_entities.iter().all(Option::is_some){
        let mut groups=BTreeMap::<(usize,usize,usize),Vec<usize>>::new();
        for (index,entity) in prepared.observed_entities.iter().enumerate(){groups.entry(entity.ok_or("missing observed entity")?).or_default().push(index);}
        for ((row,document,entity),mentions) in groups{
            let group=entity_groups.len();for &mention in &mentions{entity_of_mention[mention]=group;}
            entity_groups.push(OutputEntityGroup{row,document,mentions,provided_entity:Some(entity)});
        }
    }else{
        let mut links=probabilities("same_entity_linker",burn::tensor::activation::sigmoid(model.same_entity_linker.valid()
            .forward(context.h_final.clone().inner(),&prepared.link_batch,None)),None)?;
        // Supplied clusters are immutable facts, including in partially supplied queries.
        // Learned source-only mentions may link to one another, not rewrite supplied clusters.
        for (&(left,right),probability) in prepared.link_batch.pairs().iter().zip(&mut links){
            match (prepared.observed_entities[left],prepared.observed_entities[right]){
                (Some(a),Some(b))=>*probability=f32::from(a==b),
                (Some(_),None)|(None,Some(_))=>*probability=0.0,
                (None,None)=>{}
            }
        }
        count=links.len();let groups=link_groups(&prepared.link_batch,&links);entity_of_mention=groups.entity_of_mention;
        for group in groups.entities{
            let provided_entity=group.mentions.first().and_then(|&mention|prepared.observed_entities[mention].map(|(_,_,entity)|entity));
            entity_groups.push(OutputEntityGroup{row:group.row,document:group.document,mentions:group.mentions,provided_entity});
        }
        if capture{links_out=prepared.link_batch.pairs().iter().zip(&links).filter_map(|(&(a,b),&p)|(p>=0.5).then_some((a,b,p))).collect();}
    }
    Ok((entity_of_mention,entity_groups,links_out,count))
}

pub(crate) fn assertion_entity_ids(prepared:&PreparedOutputHeads,entity_of_mention:&[usize])->Vec<[Option<usize>;2]>{
    prepared.fact_rows.iter().map(|row|[row.subject_mention.map(|mention|entity_of_mention[mention]),
        row.object_mention.map(|mention|entity_of_mention[mention])]).collect()
}

/// Neural calls use one flattened physical-mode list. Host operations only construct graph
/// metadata and apply learned links; neither byte equality nor a NO_RELATION argmax omits a fact.
pub fn decide_outputs(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,
    context:&SourcePointerContext,candidates:&BoundaryCandidates,prepared:&PreparedOutputHeads,capture:bool)->Result<OutputDecisions,String>{
    decide_outputs_at_threshold(model,config,plan,context,candidates,prepared,capture,0.5)
}
/// Diagnostic replay runs the actual duplicate graph and hard-rule selection for this active set.
/// Excluded queries have no Fact row and never receive a probability here.
pub fn decide_outputs_at_threshold(model:&RelationExtractor,config:&RelationExtractorConfig,plan:&SlotPlan,
    context:&SourcePointerContext,candidates:&BoundaryCandidates,prepared:&PreparedOutputHeads,capture:bool,
    threshold:f32)->Result<OutputDecisions,String>{
    if !threshold.is_finite()||!(0.0..=1.0).contains(&threshold){return Err("Fact threshold must be in [0,1]".into());}
    use dre_relations::factor_constraints::{ConstraintSlot,SolverLimits};
    use rand::{Rng,SeedableRng,rngs::StdRng};
    let n=prepared.fact_rows.len();let r=config.ontology.labels.len();let nr=config.no_relation_label();
    let fact_probabilities=probabilities("fact_output_decider",model.fact_output_decider.probabilities(&prepared.fact),
        Some(FactFailureInputs{prepared,context,candidates}))?;
    let relation_probabilities=prepared.fact.relation_probabilities.to_data().try_to_vec_as::<f32>().map_err(|e|e.to_string())?;
    let (entity_of_mention,entity_groups,same_entity_links,same_entity_pairs_scored)=output_entity_groups(model,context,prepared,capture)?;
    let entity_ids=assertion_entity_ids(prepared,&entity_of_mention);
    let eligible=prepared.fact_rows.iter().map(|row|prepared.relation_domains.contains(row.row,row.query,row.positive_label)).collect::<Vec<_>>();
    let accepted=fact_probabilities.iter().map(|&probability|probability>=threshold).collect::<Vec<_>>();
    let duplicate=crate::output_selection::select_outputs(&model.output_selection,&model.duplicate_fact_detector,
        crate::output_selection::SelectionInputs{base:&prepared.duplicate_base,fact:&prepared.fact,locations:&prepared.fact_locations,
            entity_ids:&entity_ids,probabilities:&fact_probabilities,eligible:&eligible,accepted:&accepted},None)?;
    let duplicate_representative_for=duplicate.representative_for;
    let representatives=duplicate.representatives;
    let duplicate_links=if capture{duplicate.admissions}else{Vec::new()};
    let mut result=OutputDecisions{labels:prepared.fact_rows.iter().map(|row|row.positive_label).collect(),
        emitted:vec![false;n],fact_probabilities,entity_of_mention,entity_groups,duplicate_representative_for,
        hard_repaired:vec![false;n],limited_search_conflicts:vec![false;n],relation_probabilities,constraints:Vec::new(),
        energy_candidates:0,duplicate_pairs_scored:duplicate.comparisons,same_entity_pairs_scored,duplicate_links,same_entity_links};
    if representatives.is_empty(){return Ok(result);}
    let mut ids:Vec<Vec<Vec<Option<usize>>>>=prepared.prelink_facts.iter().map(|documents|
        documents.iter().map(|entities|vec![None;entities.len()]).collect()).collect();
    let mut source_counts=BTreeMap::<(usize,usize),usize>::new();
    for (mention,metadata) in prepared.link_batch.mentions().iter().enumerate(){
        let local=if let Some((_,_,entity))=prepared.observed_entities[mention]{entity}else{
            let count=source_counts.entry((metadata.row,metadata.document)).or_default();let index=*count;*count+=1;index
        };
        ids[metadata.row][metadata.document][local]=Some(result.entity_of_mention[mention]);
    }
    let ids:Vec<Vec<Vec<usize>>>=ids.into_iter().map(|documents|documents.into_iter().map(|entities|
        entities.into_iter().map(|entity|entity.ok_or("entity facts have no actual mention group"))
            .collect::<Result<Vec<_>,_>>()).collect::<Result<Vec<_>,_>>()).collect::<Result<Vec<_>,_>>()?;
    // Output group IDs are batch-global; every energy document needs its own compact entity axis.
    // Provided groups retain their supplied facts. Proposed groups contain only unknown facts.
    let mut grouped_facts:Vec<Vec<Vec<EntityFacts>>>=prepared.prelink_facts.iter().map(|documents|
        documents.iter().map(|_|Vec::new()).collect()).collect();
    let mut local_groups=BTreeMap::new();
    for (row,documents) in prepared.prelink_facts.iter().enumerate(){for (document,entities) in documents.iter().enumerate(){
        for (entity,facts) in entities.iter().enumerate(){
            let group=ids[row][document][entity];
            local_groups.entry((row,document,group)).or_insert_with(||{
                let output=&mut grouped_facts[row][document];let local=output.len();
                let mut facts=facts.clone();facts.id=format!("entity_group_{group}");output.push(facts);local
            });
        }
    }}
    let mut final_pairs=vec![None;plan.batch()*plan.slots_per_row()];
    let mut documents=BTreeMap::<(usize,usize),Vec<usize>>::new();
    for &index in &representatives{
        let row=&prepared.fact_rows[index];let flat=prepared.query_indices[index];
        let (subject,object)=prepared.prelink_pairs[flat].ok_or("retained fact has no real endpoint pair")?;
        let local=|entity|local_groups.get(&(row.row,row.document,ids[row.row][row.document][entity])).copied()
            .ok_or("retained fact has no document-local output entity group");
        final_pairs[flat]=Some((local(subject)?,local(object)?));
        documents.entry((row.row,row.document)).or_default().push(index);
    }
    for rows in documents.values_mut(){rows.sort_by_key(|&index|prepared.query_indices[index]);}
    let ontology=crate::guidance::PreparedOntology::new(config)?;
    let solver=&ontology.solver;
    let limits=SolverLimits{max_component_slots:config.guidance.max_component_slots,max_assignments:config.guidance.max_assignments,
        max_total_assignments:config.guidance.max_total_assignments.unwrap_or(usize::MAX)};
    let fixed:Vec<Vec<_>>=documents.values().map(|rows|rows.iter().map(|&index|prepared.fixed_labels[index]).collect()).collect();
    struct Candidate{labels:Vec<usize>,reports:BTreeMap<(usize,usize),crate::guidance::DocumentConstraintReport>,
        repairs:Vec<bool>,limited:Vec<bool>,retained:BTreeMap<(usize,usize),(f64,usize,f64)>,counts:Vec<[u64;4]>}
    let count=if config.guidance.energy_enabled{config.guidance.energy_rerank_candidates}else{1};
    // Every document replays single-document draws independently across candidates.
    let mut rngs:Vec<_>=(0..if count>1{documents.len()}else{0})
        .map(|_|StdRng::seed_from_u64(config.train.sampling_seed)).collect();
    let mut candidates=Vec::with_capacity(count);
    let graph=crate::guidance::output_head_graph(config,&ontology,plan,&final_pairs,&grouped_facts,&context.h_final.device())?;
    for candidate in 0..count{
        let mut labels=vec![nr;plan.batch()*plan.slots_per_row()];let mut reports=BTreeMap::new();
        let mut repairs=vec![false;n];let mut limited=vec![false;n];let mut retained=BTreeMap::new();
        for (document_index,(&(row,document),rows)) in documents.iter().enumerate(){
            let slots:Vec<_>=rows.iter().map(|&index|{
                let (subject,object)=prepared.prelink_pairs[prepared.query_indices[index]].expect("retained grounded query");
                ConstraintSlot{subject,object}
            }).collect();
            let scores:Vec<Vec<f64>>=rows.iter().map(|&index|(0..r).map(|label|{
                let probability=f64::from(result.relation_probabilities[index*r+label]);
                let noise=if candidate==0{0.0}else{-(-rngs[document_index].random::<f64>().clamp(1e-12,1.0-1e-12).ln()).ln()};
                probability.ln()+noise
            }).collect()).collect();
            let fact:Vec<_>=rows.iter().map(|&index|f64::from(result.fact_probabilities[index])).collect();
            let output_domains=rows.iter().map(|&index|prepared.relation_domains.labels(row,prepared.fact_rows[index].query)).collect::<Vec<_>>();
            let projected=solver.project_facts(&slots,&prepared.prelink_facts[row][document],&ids[row][document],&scores,&fact,Some(&fixed[document_index]),&output_domains,limits)?;
            if !solver.validate_assignments(&slots,&prepared.prelink_facts[row][document],&ids[row][document],&projected.solution.labels)?{
                return Err("learned output projection violated a mandatory hard rule".into());
            }
            let mut mass=0.0;let mut kept=0;let mut posterior=0.0;
            for (&index,&label) in rows.iter().zip(&projected.solution.labels){
                labels[prepared.query_indices[index]]=label;
                if label!=nr{mass+=f64::from(result.fact_probabilities[index]);kept+=1;posterior+=f64::from(result.relation_probabilities[index*r+label]).ln();}
            }
            for local in projected.repaired{repairs[rows[local]]=true;}
            for local in projected.limited_search_conflicts{limited[rows[local]]=true;}
            retained.insert((row,document),(mass,kept,posterior));
            reports.insert((row,document),crate::guidance::DocumentConstraintReport{row,document,report:projected.solution.report});
        }
        let mut feature_counts=Vec::with_capacity(graph.topology.documents.len());
        for &(row,document) in &graph.topology.documents{
            let rows=documents.get(&(row,document)).map(Vec::as_slice).unwrap_or(&[]);
            let slots:Vec<_>=rows.iter().map(|&index|{let (subject,object)=final_pairs[prepared.query_indices[index]].expect("retained grouped query");ConstraintSlot{subject,object}}).collect();
            let selected:Vec<_>=rows.iter().map(|&index|labels[prepared.query_indices[index]]).collect();
            let mut features=[0u64;4];
            for spec in &config.guidance.constraint_specs{
                for (feature,value) in features.iter_mut().zip(spec.discrete_features(&slots,&grouped_facts[row][document],&config.ontology.labels,nr,&selected)?){
                    *feature=feature.checked_add(value).ok_or("soft factor feature count overflow")?;
                }
            }
            feature_counts.push(features);
        }
        candidates.push(Candidate{labels,reports,repairs,limited,retained,counts:feature_counts});
    }
    let energy=if config.guidance.energy_enabled{
        let labels:Vec<_>=candidates.iter().map(|candidate|candidate.labels.as_slice()).collect();
        let counts:Vec<_>=candidates.iter().map(|candidate|candidate.counts.clone()).collect();
        model.energy.discrete_energies_projected(&prepared.full_local_energy,&labels,&graph.topology,&counts)
    }else{vec![vec![0.0;graph.topology.documents.len()];count]};
    result.energy_candidates=count;
    for (document_index,&(row,document)) in graph.topology.documents.iter().enumerate(){
        let Some(rows)=documents.get(&(row,document))else{continue;};
        let mut best=0;
        for candidate in 1..count{
            let a=candidates[candidate].retained[&(row,document)];let b=candidates[best].retained[&(row,document)];
            let order=a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then_with(||{
                if config.guidance.energy_enabled{energy[best][document_index].total_cmp(&energy[candidate][document_index])}else{a.2.total_cmp(&b.2)}
            });
            if order.is_gt(){best=candidate;}
        }
        let chosen=&candidates[best];
        for &index in rows{
            let label=chosen.labels[prepared.query_indices[index]];
            let fact=&prepared.fact_rows[index];
            if !prepared.relation_domains.contains(fact.row,fact.query,label){return Err("output projection selected a relation outside the requested schema".into());}
            result.emitted[index]=label!=nr;
            if label!=nr{result.labels[index]=label;}
            result.hard_repaired[index]=chosen.repairs[index];result.limited_search_conflicts[index]=chosen.limited[index];
        }
        result.constraints.push(chosen.reports[&(row,document)].clone());
    }
    Ok(result)
}

#[cfg(test)]
mod probability_error_tests{
    use super::*;
    #[test]
    fn a5_prepared_pair_chain_matches_per_round_values_decisions_and_gradients_cpu(){
        if crate::test_support::run_with_cpu_default(concat!(module_path!(),"::a5_prepared_pair_chain_matches_per_round_values_decisions_and_gradients_cpu")){return;}
        use dre_relations::{Candidates,StepOutput,pointer::PointerState};
        use dre_relations::learned_output::KnownBinaryTargets;
        use burn::tensor::Distribution;
        use burn::module::{ModuleVisitor,Param};
        let device=Device::ndarray().autodiff();device.seed(20261024);
        let mut config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),32),
            crate::OntologyConfig::new(vec!["NO_RELATION".into(),"R1".into(),"R2".into()],"NO_RELATION".into()));
        config.guidance.energy_enabled=true;config.guidance.energy_rerank_candidates=4;
        let model=config.init(&device).unwrap();
        struct Initialize;
        impl ModuleVisitor for Initialize{
            fn visit_float<const D:usize>(&mut self,param:&Param<Tensor<D>>){let _=param.val();}
        }
        // Production initializes lazy parameters before reseeding each training microbatch.
        // Initialize only the modules exercised by this CPU fixture.
        for module in [&model.fact_output_decider.mlp,&model.duplicate_fact_detector.mlp]{module.visit(&mut Initialize);}
        model.fact_output_decider.output.visit(&mut Initialize);model.duplicate_fact_detector.output.visit(&mut Initialize);
        model.output_selection.visit(&mut Initialize);
        model.pairs.visit(&mut Initialize);model.energy.visit(&mut Initialize);
        model.denoiser.pointer_head.visit(&mut Initialize);model.denoiser.joint_circuit.visit(&mut Initialize);
        let layout=dre_core::DocumentLayout::packed(vec![vec![2,2]],4);
        let entities=DocumentEntities{entities:(0..2).map(|token|Entity::provided(vec![TokenSpan::new(token,token+1)])).collect()};
        let plan=SlotPlan::new(&layout,&[vec![entities.clone(),entities]],&Candidates::AllOrderedPairs).unwrap().with_slot_padding(8);
        let domains=RelationDomains::all(&plan,config.ontology.labels.len(),config.no_relation_label(),&device);
        let docs=[SourcePointerDocument{row:0,document:0,first_token:0,text:"é B",token_offsets:&[(0,2),(3,4)]},
            SourcePointerDocument{row:0,document:1,first_token:2,text:"C D",token_offsets:&[(0,1),(2,3)]}];
        let provided=docs.iter().flat_map(|doc|(0..2).map(move|entity|ProvidedEntity{row:0,document:doc.document,entity,
            id:format!("d{}e{entity}",doc.document),mentions:vec![doc.token_offsets[entity]],selected_alias:doc.token_offsets[entity],facts:None})).collect::<Vec<_>>();
        let run=|reuse:bool|{
            device.seed(8172);
            let source=Tensor::<3>::from_data(TensorData::new((0..4*512).map(|index|(index%41) as f32/73.0-0.2)
                .collect::<Vec<_>>(),[1,4,512]),&device).require_grad();
            let context=SourcePointerContext::new(&plan,source.clone(),&docs,model.denoiser.pointer_head.none.val()).unwrap();
            let mut observed=vec![[None;4];8];
            for (query,slot) in plan.rows()[0].iter().enumerate(){
                let endpoints=|entity:usize|{let span=docs[slot.document].token_offsets[entity];
                    context.span_endpoints(0,slot.document,span.0,span.1)[0]};
                let subject=endpoints(slot.subject);let object=endpoints(slot.object);
                observed[query]=[Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])];
            }
            let state=PointerState::initial(&context,&observed).unwrap();
            let valid=plan.tensors(&device).slot_valid;let supplied=state.circuit_evidence(&valid);
            let pairs=model.pairs.forward(source.clone(),&plan.tensors(&device));
            let tables=model.denoiser.joint_circuit.endpoint_tables(&context);
            let first_hidden=Tensor::zeros([1,8,512],&device);
            let first=PointerStepOutput{annotations:StepOutput{relation:Tensor::zeros([1,8,3],&device),
                evidence_start:Tensor::zeros([1,8,4],&device),evidence_end:Tensor::zeros([1,8,4],&device)},
                pointers:model.denoiser.pointer_head.logits(first_hidden.clone(),&context,0..8),hidden:first_hidden};
            let chain=reuse.then(||prepare_pair_chain(&model,&config,&plan,&domains,&pairs,&context,&first,&state,&supplied,&docs,&provided,None).unwrap());
            let mut values=Vec::new();let mut decisions=Vec::new();let mut losses=Tensor::zeros([1],&device);
            let mut round_inputs=Vec::new();
            for round in 0..7{
                let hidden=Tensor::<3>::from_data(TensorData::new((0..8*512).map(|index|
                    ((index+round*7)%59) as f32/91.0-0.3).collect::<Vec<_>>(),[1,8,512]),&device).require_grad();
                let relation=Tensor::<3>::from_data(TensorData::new((0..24).map(|index|
                    ((index*3+round*11)%17) as f32/13.0).collect::<Vec<_>>(),[1,8,3]),&device).require_grad();
                let mut pointers=model.denoiser.pointer_head.logits(hidden.clone(),&context,0..8);
                if round==4{
                    let mut impossible=vec![false;8*5];impossible[2*5+2]=true;
                    pointers.token[0]=pointers.token[0].clone().mask_fill(
                        Tensor::from_data(TensorData::new(impossible,[1,8,5]),&device),f32::NEG_INFINITY);
                }
                let last=PointerStepOutput{annotations:StepOutput{relation:relation.clone(),evidence_start:Tensor::zeros([1,8,4],&device),
                    evidence_end:Tensor::zeros([1,8,4],&device)},pointers,hidden:hidden.clone()};
                let circuit=model.denoiser.joint_circuit.call(hidden.clone(),relation.clone(),&last.pointers.token,&tables,&valid,&supplied);
                let mut retained=CommitState::empty(1,8,&device);let mut filled=vec![false;8*5];let mut labels=vec![0i32;8*5];
                for query in 0..4{
                    if round==5||(round%3==1&&query==0)||(round%3==2&&query==1){
                        filled[query*5]=true;labels[query*5]=if round==5||query==0{0}else{2};
                    }
                }
                retained.known=Tensor::from_data(TensorData::new(filled,[1,8,5]),&device);
                retained.values=Tensor::from_data(TensorData::new(labels,[1,8,5]),&device);
                let fresh=chain.is_none().then(||BoundaryCandidates::fixed(&context,&state,&last));
                let candidates=chain.as_ref().map(|chain|&chain.candidates).unwrap_or_else(||fresh.as_ref().unwrap());
                let fresh_boundary=chain.is_none().then(||candidates.fixed_output());
                let boundary=chain.as_ref().map(|chain|&chain.boundary).unwrap_or_else(||fresh_boundary.as_ref().unwrap());
                let prepared=if let Some(chain)=&chain{
                    prepare_pair_round(&model,&config,&plan,&pairs,&context,&last,&circuit,&retained,chain).unwrap()
                }else{prepare_head_batch(&model,&config,&plan,&domains,&pairs,&context,&last,&circuit,&supplied,candidates,boundary,
                    &docs,Some(&provided),None,Some(&retained)).unwrap()};
                if round==4{assert_eq!(prepared.zero_mass_relation_rows,vec![1]);}
                if round==5{assert!(prepared.fact_rows.is_empty());}
                decisions.push((prepared.query_indices.clone(),prepared.fixed_labels.clone(),
                    prepared.fact_rows.iter().map(|row|row.positive_label).collect::<Vec<_>>(),prepared.fact_locations.clone(),prepared.prelink_pairs.clone()));
                for feature in [&prepared.fact.query_hidden,&prepared.fact.relation_probabilities,&prepared.fact.span_probabilities,
                    &prepared.fact.none_probabilities,&prepared.fact.byte_probabilities,&prepared.fact.entropies,
                    &prepared.fact.local_energy,&prepared.fact.energy_terms,&prepared.fact.geometry,&prepared.duplicate_base]{
                    values.push(feature.to_data().try_to_vec_as::<f32>().unwrap());
                }
                let fact_targets=KnownBinaryTargets{labels:vec![1.0;prepared.fact_rows.len()],weights:vec![1.0;prepared.fact_rows.len()]};
                let fact=model.fact_output_decider.loss(&prepared.fact,&fact_targets).total;
                let entity_ids=prepared.fact_rows.iter().map(|row|[row.subject_mention,row.object_mention]).collect::<Vec<_>>();
                let probabilities=model.fact_output_decider.valid().probabilities(&prepared.fact).to_data().try_to_vec_as::<f32>().unwrap();
                let eligible=vec![true;prepared.fact_rows.len()];let accepted=probabilities.iter().map(|&value|value>=0.5).collect::<Vec<_>>();
                let targets=prepared.fact_rows.iter().map(|row|crate::output_selection::SourceTarget{subject:row.subject_span.map(|span|span.0),
                    object:row.object_span.map(|span|span.0),valid:Some(true)}).collect::<Vec<_>>();
                let selection=crate::output_selection::select_outputs(&model.output_selection,&model.duplicate_fact_detector,
                    crate::output_selection::SelectionInputs{base:&prepared.duplicate_base,fact:&prepared.fact,locations:&prepared.fact_locations,
                        entity_ids:&entity_ids,probabilities:&probabilities,eligible:&eligible,accepted:&accepted},Some(&targets)).unwrap();
                let duplicate=if selection.loss.logits.is_empty(){Tensor::zeros([1],&device)}else{
                    selection.loss.targets.prepare(&device).bce(Tensor::cat(selection.loss.logits,0))};
                let output=decide_outputs(&model,&config,&plan,&context,candidates,&prepared,false).unwrap();
                values.push(output.fact_probabilities);values.push(output.relation_probabilities);
                decisions.push((output.labels.into_iter().enumerate().filter_map(|(index,label)|output.emitted[index].then_some(index*3+label)).collect(),
                    Vec::new(),output.entity_of_mention,Vec::new(),Vec::new()));
                losses=losses+(fact+duplicate+prepared.full_local_energy.sum()*0.01+prepared.fact.energy_terms.sum()*0.01
                    +prepared.full_relation_probabilities.slice([0..1,0..4,1..2]).sum()*0.03)/7.0;
                round_inputs.push((hidden,relation));
            }
            values.push(losses.to_data().try_to_vec_as::<f32>().unwrap());
            values.push(Tensor::<1>::random([13],Distribution::Uniform(0.0,1.0),&device).to_data().try_to_vec_as::<f32>().unwrap());
            if let Some(chain)=&chain{assert!(chain.graphs.borrow().len()>1,"round-dependent omissions must have distinct graphs");}
            let gradients=losses.backward();
            let mut gradients_values=vec![source.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()];
            for (hidden,relation) in round_inputs{
                gradients_values.push(hidden.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap());
                gradients_values.push(relation.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap());
            }
            for parameter in [model.energy.local.weight.val(),model.energy.interaction.weight.val(),model.fact_output_decider.output.weight.val(),
                model.fact_output_decider.mlp.first.weight.val(),model.output_selection.representative.weight.val(),
                model.denoiser.joint_circuit.relation_table.val()]{
                gradients_values.push(parameter.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap());
            }
            (values,decisions,gradients_values)
        };
        let (old_values,old_decisions,old_gradients)=run(false);
        let (new_values,new_decisions,new_gradients)=run(true);
        assert_eq!(old_values.len(),new_values.len());
        for (index,(old,new)) in old_values.iter().zip(&new_values).enumerate(){
            assert_eq!(old,new,"prepared-chain feature/loss/RNG array {index} changed");
        }
        assert_eq!(old_decisions,new_decisions,"retained decisions, output decisions and graph ownership must be unchanged");
        for (old,new) in old_gradients.iter().zip(&new_gradients){
            assert_eq!(old.len(),new.len());
            for (&old,&new) in old.iter().zip(new){
                assert!(old.is_finite()&&new.is_finite());
                assert!((old-new).abs()<=2e-5+2e-4*old.abs(),"gradient mismatch {old} != {new}");
            }
        }
        assert!(old_gradients[0].iter().any(|value|value.abs()>1e-8));
    }

    fn circuit_relation_readout_case(device:&Device,check_schema:bool) {
        use burn::module::Param;
        use dre_relations::{Candidates,StepOutput,pointer::{PointerEndpoint,PointerState}};
        let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),32),
            crate::OntologyConfig::new(vec!["NO_RELATION".into(),"redfm:P17".into(),"sredfm:P495".into()],"NO_RELATION".into()));
        let mut model=config.init(device).unwrap().valid();
        model.denoiser.joint_circuit=dre_relations::joint_circuit::JointCircuitConfig::new(512,3).with_states(2).init(device);
        model.denoiser.joint_circuit.relation_table=Param::from_tensor(Tensor::from_data(
            TensorData::new(vec![0.0f32,0.0,4.0,-4.0,-4.0,4.0],[3,2]),device));
        model.denoiser.joint_circuit.transition_logits=Param::from_tensor(Tensor::from_data(
            TensorData::new(vec![12.0f32,-12.0,-12.0,12.0].repeat(4),[4,2,2]),device));
        for endpoint in &mut model.denoiser.joint_circuit.endpoints {
            let mut weights=vec![0.0f32;512*2];weights[0]=4.0;weights[1]=-4.0;
            endpoint.weight=Param::from_tensor(Tensor::from_data(TensorData::new(weights,[512,2]),device));
            endpoint.bias=Some(Param::from_tensor(Tensor::zeros([2],device)));
        }
        let layout=dre_core::DocumentLayout::one_document_per_row(&[2],2);
        let plan=SlotPlan::new(&layout,&[vec![DocumentEntities{entities:vec![
            Entity::provided(vec![TokenSpan{start:0,end:1}]),Entity::provided(vec![TokenSpan{start:0,end:1}])]}]],
            &Candidates::Supplied(vec![vec![vec![(0,1)]]])).unwrap();
        let mut source=vec![0.0f32;2*512];source[0]=1.0;source[512]=-1.0;
        let source=Tensor::from_data(TensorData::new(source,[1,2,512]),device);
        let documents=[SourcePointerDocument{row:0,document:0,first_token:0,text:"A B",token_offsets:&[(0,1),(2,3)]}];
        let context=SourcePointerContext::new(&plan,source.clone(),&documents,model.denoiser.pointer_head.none.val()).unwrap();
        let state=PointerState::initial(&context,&[[Some(PointerEndpoint{token:0,byte_offset:0}),
            Some(PointerEndpoint{token:0,byte_offset:1}),Some(PointerEndpoint{token:0,byte_offset:0}),
            Some(PointerEndpoint{token:0,byte_offset:1})]]).unwrap();
        let valid=plan.tensors(device).slot_valid;
        let supplied=state.circuit_evidence(&valid);
        let hidden=Tensor::zeros([1,1,512],device);
        let last=PointerStepOutput{annotations:StepOutput{relation:Tensor::from_data([[[0.0f32,0.0,0.2]]],device),
            evidence_start:Tensor::zeros([1,1,2],device),evidence_end:Tensor::zeros([1,1,2],device)},
            pointers:model.denoiser.pointer_head.logits(hidden.clone(),&context,0..1),hidden};
        let tables=model.denoiser.joint_circuit.endpoint_tables(&context);
        let circuit=model.denoiser.joint_circuit.call(last.hidden.clone(),last.annotations.relation.clone(),&last.pointers.token,&tables,&valid,&supplied);
        let candidates=BoundaryCandidates::fixed(&context,&state,&last);
        let boundary=candidates.fixed_output();
        assert_eq!(boundary.chosen,vec![Some((0,1));2],"supplied spans bypass the learned boundary scorer unchanged");
        assert_eq!(boundary.chosen_tokens,vec![[0,0];2]);
        let empty=CircuitEvidence::empty(1,1,device);
        let selected=chosen_span_evidence(&empty,&candidates,&boundary);
        assert_eq!(selected.known.clone().int().to_data().try_to_vec_as::<i32>().unwrap(),vec![0,1,1,1,1]);
        assert_eq!(selected.values.to_data().try_to_vec_as::<i64>().unwrap(),vec![0;5]);
        let mut none=boundary.clone();none.chosen_tokens[1]=[context.none;2];
        let selected=chosen_span_evidence(&empty,&candidates,&none);
        assert_eq!(selected.values.to_data().try_to_vec_as::<i64>().unwrap(),vec![0,0,0,2,2]);
        let supplied_selected=chosen_span_evidence(&supplied,&candidates,&none);
        assert_eq!(supplied_selected.values.to_data().try_to_vec_as::<i64>().unwrap(),vec![0;5],
            "external endpoint evidence must take precedence over a learned NONE role");
        let pairs=model.pairs.forward(source,&plan.tensors(device));
        let provided=(0..2).map(|entity|ProvidedEntity{row:0,document:0,entity,id:format!("e{entity}"),
            mentions:vec![(0,1)],selected_alias:(0,1),facts:None}).collect::<Vec<_>>();
        if check_schema{
            let domains=RelationDomains::new(&plan,&[(0,0,vec![0,1])],3,0,device).unwrap();
            let mut foreign=last.clone();foreign.annotations.relation=Tensor::from_data([[[0.0f32,-10.0,100.0]]],device);
            let circuit=model.denoiser.joint_circuit.call(foreign.hidden.clone(),foreign.annotations.relation.clone(),&foreign.pointers.token,&tables,&valid,&supplied);
            assert_eq!(foreign.annotations.relation.clone().argmax(2).to_data().try_to_vec_as::<i32>().unwrap(),vec![2]);
            let prepared=prepare_head_batch(&model,&config,&plan,&domains,&pairs,&context,&foreign,&circuit,&supplied,
                &candidates,&boundary,&documents,Some(&provided),None,None).unwrap();
            assert_eq!(prepared.fact_rows[0].positive_label,1);
            assert_eq!(prepared.fixed_labels,vec![None],"uncommitted projection must respect the same requested domain");
            assert_eq!(prepared.fact.relation_probabilities.to_data().try_to_vec_as::<f32>().unwrap()[2],0.0);
            model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros([512,1],device));
            model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::full([1],8.0,device)));
            let output=decide_outputs(&model,&config,&plan,&context,&candidates,&prepared,false).unwrap();
            assert_eq!(output.emitted,vec![true]);assert_eq!(output.labels,vec![1]);
            return;
        }
        let domains=RelationDomains::all(&plan,config.ontology.labels.len(),config.no_relation_label(),device);
        let prepare=|retained|prepare_head_batch(&model,&config,&plan,&domains,&pairs,&context,&last,&circuit,&supplied,
            &candidates,&boundary,&documents,Some(&provided),None,retained).unwrap();
        let prepared=prepare(None);
        assert_eq!(last.annotations.relation.clone().argmax(2).to_data().try_to_vec_as::<i32>().unwrap(),vec![2]);
        assert_eq!(prepared.fact_rows[0].positive_label,1,"chosen-span circuit evidence must replace the raw positive-label choice");
        let expected=circuit.relation_given_spans(&chosen_span_evidence(&supplied,&candidates,&boundary)).exp();
        let expected=expected.to_data().try_to_vec_as::<f32>().unwrap();
        let actual=prepared.fact.relation_probabilities.to_data().try_to_vec_as::<f32>().unwrap();
        for (actual,expected) in actual.iter().zip(&expected) {assert!((actual-expected).abs()<1e-6);}
        assert!(actual[1]>actual[2]);
        let mut retained=CommitState::empty(1,1,device);
        retained.known=Tensor::from_data([[[true,false,false,false,false]]],device);
        retained.values=Tensor::from_data([[[2i32,0,0,0,0]]],device);
        let prepared=prepare(Some(&retained));
        assert_eq!(prepared.fixed_labels,vec![Some(2)]);
        assert_eq!(prepared.fact_rows[0].positive_label,2,"retained labels must not follow the new span-conditioned proposal");
        let current=prepared.fact.relation_probabilities.to_data().try_to_vec_as::<f32>().unwrap();
        for (actual,expected) in current.iter().zip(&expected) {assert!((actual-expected).abs()<1e-6,
            "a committed label never overrides current endpoint-conditioned confidence");}
    }

    #[test]
    fn energy_reranking_final_batch_row_matches_single_document_cpu() {
        use burn::module::Param;
        use dre_relations::{Candidates,StepOutput,pointer::PointerState};
        let device=Device::ndarray();device.seed(20261022);
        let mut config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),32),
            crate::OntologyConfig::new(vec!["NO_RELATION".into(),"R1".into(),"R2".into()],"NO_RELATION".into()));
        config.train.sampling_seed=0;config.guidance.energy_enabled=true;config.guidance.energy_rerank_candidates=4;
        let mut model=config.init(&device).unwrap().valid();
        for (output,bias) in [(&mut model.fact_output_decider.output,100.0),(&mut model.duplicate_fact_detector.output,-100.0)] {
            output.weight=Param::from_tensor(Tensor::zeros(output.weight.val().dims(),&device));
            output.bias=Some(Param::from_tensor(Tensor::full([1],bias,&device)));
        }
        model.energy.interaction.weight=Param::from_tensor(Tensor::zeros([3,3],&device));
        model.energy.interaction.bias=Some(Param::from_tensor(Tensor::zeros([3],&device)));
        let decide=|batch,documents| {
            let (tokens,queries)=(3*documents,4*documents);
            let layout=dre_core::DocumentLayout::packed(vec![vec![3;documents];batch],tokens);
            let entities=DocumentEntities{entities:(0..3).map(|token|Entity::provided(vec![TokenSpan{start:token,end:token+1}])).collect()};
            let plan=SlotPlan::new(&layout,&vec![vec![entities;documents];batch],
                &Candidates::Supplied(vec![vec![vec![(0,1),(1,2),(2,0),(1,0)];documents];batch])).unwrap();
            let source=Tensor::zeros([batch,tokens,512],&device);
            let docs=(0..batch).flat_map(|row|(0..documents).map(move|document|SourcePointerDocument{
                row,document,first_token:document*3,text:"A B C",token_offsets:&[(0,1),(2,3),(4,5)]})).collect::<Vec<_>>();
            let context=SourcePointerContext::new(&plan,source.clone(),&docs,model.denoiser.pointer_head.none.val()).unwrap();
            let observed=plan.rows().iter().flatten().map(|slot|{
                let endpoints=|entity|context.span_endpoints(0,slot.document,2*entity,2*entity+1)[0];
                let subject=endpoints(slot.subject);let object=endpoints(slot.object);
                [Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])]
            }).collect::<Vec<_>>();
            let state=PointerState::initial(&context,&observed).unwrap();
            let hidden=Tensor::zeros([batch,queries,512],&device);
            let last=PointerStepOutput{annotations:StepOutput {relation:Tensor::zeros([batch,queries,3],&device),
                evidence_start:Tensor::zeros([batch,queries,tokens],&device),evidence_end:Tensor::zeros([batch,queries,tokens],&device)},
                pointers:model.denoiser.pointer_head.logits(hidden.clone(),&context,0..queries),hidden};
            let candidates=BoundaryCandidates::fixed(&context,&state,&last);let boundary=candidates.fixed_output();
            let tables=model.denoiser.joint_circuit.endpoint_tables(&context);let valid=plan.tensors(&device).slot_valid;
            let circuit=model.denoiser.joint_circuit.call(last.hidden.clone(),last.annotations.relation.clone(),&last.pointers.token,&tables,&valid,&state.circuit_evidence(&valid));
            let provided=(0..batch).flat_map(|row|(0..documents).flat_map(move|document|(0..3).map(move|entity|ProvidedEntity{
                row,document,entity,id:format!("e{entity}"),mentions:vec![(2*entity,2*entity+1)],selected_alias:(2*entity,2*entity+1),facts:None}))).collect::<Vec<_>>();
            let pairs=model.pairs.forward(source,&plan.tensors(&device));
            let domains=RelationDomains::all(&plan,config.ontology.labels.len(),config.no_relation_label(),&device);
            let mut prepared=prepare_head_batch(&model,&config,&plan,&domains,&pairs,&context,&last,&circuit,&state.circuit_evidence(&valid),
                &candidates,&boundary,&docs,Some(&provided),None,None).unwrap();
            prepared.fact.relation_probabilities=matrix(vec![0.01f32,0.50,0.49].repeat(batch*queries),batch*queries,3,&device);
            prepared.full_local_energy=Tensor::from_data(TensorData::new(
                (0..batch*queries).flat_map(|query|[0.0f32,1.0,-((query%4+1) as f32)]).collect::<Vec<_>>(),[batch,queries,3]),&device);
            for row in 0..batch {for document in 0..documents {
                // Earlier rounds and packed documents exercise different fixed-label skips.
                let first=row*queries+document*4;prepared.fixed_labels[first]=Some(1);
                if row+1<batch||document+1<documents {prepared.fixed_labels[first+1]=Some(2);}
            }}
            decide_outputs(&model,&config,&plan,&context,&candidates,&prepared,false).unwrap()
        };
        let single=decide(1,1);let batched=decide(8,1);let packed=decide(1,2);
        assert_eq!(single.energy_candidates,4);assert_eq!(batched.energy_candidates,4);
        assert!(single.emitted.iter().all(|&emitted|emitted));
        assert_eq!(single.labels,vec![1,1,2,2],"single-document sampling must retain its previous decisions");
        assert_eq!(&batched.labels[7*4..8*4],single.labels.as_slice());
        assert_eq!(&batched.emitted[7*4..8*4],single.emitted.as_slice());
        assert_eq!(&packed.labels[4..8],single.labels.as_slice());
        assert_eq!(&packed.emitted[4..8],single.emitted.as_slice());
    }

    #[test]
    fn zero_mass_chosen_spans_have_finite_relation_probabilities_and_gradients_cpu() {
        use dre_relations::{Candidates,StepOutput,pointer::PointerState};
        use burn::module::Param;
        let device=Device::ndarray().autodiff();
        let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),32),
            crate::OntologyConfig::new(vec!["NO_RELATION".into(),"R1".into(),"R2".into()],"NO_RELATION".into()));
        let mut model=config.init(&device).unwrap();
        model.fact_output_decider.output.weight=Param::from_tensor(Tensor::zeros(
            model.fact_output_decider.output.weight.val().dims(),&device));
        model.fact_output_decider.output.bias=Some(Param::from_tensor(Tensor::full([1],100.0,&device)));
        let layout=dre_core::DocumentLayout::one_document_per_row(&[2],2);
        let entities=DocumentEntities{entities:vec![Entity::provided(vec![TokenSpan{start:0,end:1}]),
            Entity::provided(vec![TokenSpan{start:1,end:2}])]};
        let plan=SlotPlan::new(&layout,&[vec![entities]],&Candidates::Supplied(vec![vec![vec![(0,1),(1,0)]]])).unwrap();
        let source=Tensor::ones([1,2,512],&device).require_grad();
        let docs=[SourcePointerDocument{row:0,document:0,first_token:0,text:"A B",token_offsets:&[(0,1),(2,3)]}];
        let context=SourcePointerContext::new(&plan,source.clone(),&docs,model.denoiser.pointer_head.none.val()).unwrap();
        let observed=plan.rows()[0].iter().map(|slot|{
            let endpoints=|entity|context.span_endpoints(0,0,if entity==0{0}else{2},if entity==0{1}else{3})[0];
            let subject=endpoints(slot.subject);let object=endpoints(slot.object);
            [Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])]
        }).collect::<Vec<_>>();
        let state=PointerState::initial(&context,&observed).unwrap();
        let hidden=Tensor::zeros([1,2,512],&device).require_grad();
        let relation=Tensor::from_data([[[0.2f32,-0.3,0.7],[0.1,0.4,-0.2]]],&device).require_grad();
        let mut pointers=model.denoiser.pointer_head.logits(hidden.clone(),&context,0..2);
        pointers.token[0]=pointers.token[0].clone().mask_fill(
            Tensor::<3,Bool>::from_data([[[true,false,false],[false,false,false]]],&device),f32::NEG_INFINITY);
        let last=PointerStepOutput{annotations:StepOutput{relation:relation.clone(),
            evidence_start:Tensor::zeros([1,2,2],&device),evidence_end:Tensor::zeros([1,2,2],&device)},
            pointers,hidden:hidden.clone()};
        let valid=plan.tensors(&device).slot_valid;
        let supplied=state.circuit_evidence(&valid);
        let tables=model.denoiser.joint_circuit.endpoint_tables(&context);
        let circuit=model.denoiser.joint_circuit.call(hidden.clone(),relation.clone(),&last.pointers.token,&tables,&valid,&supplied);
        let candidates=BoundaryCandidates::fixed(&context,&state,&last);let boundary=candidates.fixed_output();
        let logs=circuit.relation_given_spans(&chosen_span_evidence(&supplied,&candidates,&boundary));
        assert!(logs.clone().slice([0..1,0..1]).to_data().try_to_vec_as::<f32>().unwrap()
            .iter().all(|&value|value==f32::NEG_INFINITY));
        let provided=(0..2).map(|entity|ProvidedEntity{row:0,document:0,entity,id:format!("e{entity}"),
            mentions:vec![if entity==0{(0,1)}else{(2,3)}],selected_alias:if entity==0{(0,1)}else{(2,3)},facts:None}).collect::<Vec<_>>();
        let pairs=model.pairs.forward(source.clone(),&plan.tensors(&device));
        let domains=RelationDomains::all(&plan,config.ontology.labels.len(),config.no_relation_label(),&device);
        let prepared=prepare_head_batch(&model,&config,&plan,&domains,&pairs,&context,&last,&circuit,&supplied,
            &candidates,&boundary,&docs,Some(&provided),None,None).unwrap();
        let actual=prepared.full_relation_probabilities.to_data().try_to_vec_as::<f32>().unwrap();
        assert!(actual.iter().all(|value|value.is_finite()));
        assert_eq!(&actual[..3],&[0.0f32;3],"impossible span evidence cannot invent conditional probability mass");
        let expected=burn::tensor::activation::softmax(logs.slice([0..1,1..2]),2).to_data().try_to_vec_as::<f32>().unwrap();
        assert_eq!(actual[3..].iter().map(|value|value.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|value|value.to_bits()).collect::<Vec<_>>());
        assert_eq!(prepared.fact_rows.iter().map(|row|row.query).collect::<Vec<_>>(),vec![1],
            "zero-mass span evidence must omit the fact row, as retained NO_RELATION does");
        assert_eq!(prepared.zero_mass_relation_rows,vec![1]);
        for tensor in [&prepared.fact.relation_probabilities,&prepared.fact.query_hidden,&prepared.fact.span_probabilities,
            &prepared.fact.none_probabilities,&prepared.fact.byte_probabilities,&prepared.fact.entropies,
            &prepared.fact.local_energy,&prepared.fact.energy_terms,&prepared.fact.geometry] {
            assert!(tensor.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|value|value.is_finite()));
        }
        let decisions=decide_outputs(&model,&config,&plan,&context,&candidates,&prepared,false).unwrap();
        assert_eq!(decisions.labels.len(),1);assert_eq!(decisions.emitted,vec![true]);
        let fact_probabilities=model.fact_output_decider.probabilities(&prepared.fact);
        let gradients=(prepared.full_relation_probabilities.slice([0..1,0..2,0..1]).sum()+fact_probabilities.sum()).backward();
        for gradient in [source.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
            relation.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
            hidden.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
            model.denoiser.joint_circuit.relation_table.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
            model.denoiser.joint_circuit.initial_logits.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap(),
            model.denoiser.joint_circuit.transition_logits.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()] {
            assert!(gradient.iter().all(|value|value.is_finite()));
        }
        assert!(model.fact_output_decider.output.weight.val().grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap()
            .iter().all(|value|value.is_finite()));
    }

    #[test]
    fn exp004_terminal_relation_uses_chosen_spans_and_preserves_retained_posteriors_cpu() {
        circuit_relation_readout_case(&Device::ndarray(),false);
    }

    #[cfg(feature="cuda")]
    #[test]
    #[ignore = "Spark CUDA; requires DRE_TEST_GPU=1"]
    fn exp004_terminal_relation_uses_chosen_spans_and_preserves_retained_posteriors_cuda() {
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        circuit_relation_readout_case(&dre_core::gpu_device(),false);
    }

    #[test]
    fn requested_schema_masks_foreign_head_logits_and_uncommitted_output_projection_cpu(){
        circuit_relation_readout_case(&Device::ndarray(),true);
    }

    #[test]
    fn exp004_probability_error_reports_actual_head_first_index_and_value_without_clamping_cpu(){
        let device=Device::ndarray();
        let tensor=|values:Vec<f32>|{let n=values.len();Tensor::<1>::from_data(TensorData::new(values,[n]),&device)};
        assert_eq!(probabilities("fact_output_decider",tensor(vec![0.0,0.5,1.0]),None).unwrap(),vec![0.0,0.5,1.0]);
        for (head,values,index,value) in [
            ("fact_output_decider",vec![0.4,f32::NAN,1.2],1,"NaN"),
            ("duplicate_fact_detector",vec![0.5,1.0684011,f32::NAN],1,"1.0684011"),
            ("same_entity_linker",vec![-0.1,0.8],0,"-0.1"),
        ]{
            let error=probabilities(head,tensor(values),None).unwrap_err();
            assert!(error.starts_with(crate::train::production_checkpoint::INVALID_PROBABILITY_OUTPUT));
            assert!(error.contains(&format!("head={head}")));
            assert!(error.contains(&format!("first_bad_index={index}")));
            assert!(error.contains(&format!("first_bad_value={value}")));
        }
    }
    #[test]
    fn exp004_pointer_entropy_selects_dirty_inactive_channels_before_arithmetic_and_has_finite_gradients_cpu(){
        let device=Device::ndarray().autodiff();
        let probabilities=Tensor::<3>::from_data([[[0.5f32,f32::NAN,0.5,f32::INFINITY],
            [f32::NAN,f32::NEG_INFINITY,f32::NAN,1.0]]],&device).require_grad();
        let outside=Tensor::<3,Bool>::from_data([[[false,true,false,true],[true,true,true,false]]],&device);
        let entropy=pointer_entropy(probabilities.clone(),outside,Tensor::from_data([[[false],[false]]],&device));
        let values=entropy.to_data().try_to_vec_as::<f32>().unwrap();
        assert!((values[0]-std::f32::consts::LN_2).abs()<1e-6);assert_eq!(values[1],0.0);
        let gradients=entropy.reshape([2]).select(0,int(vec![0],2,&device)).sum().backward();
        let gradient=probabilities.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        assert!(gradient.iter().all(|value|value.is_finite()));
        let expected=-(0.5f32.ln()+1.0);
        assert!((gradient[0]-expected).abs()<1e-6);assert!((gradient[2]-expected).abs()<1e-6);
        for index in [1,3,4,5,6,7]{assert_eq!(gradient[index],0.0,"inactive entropy input must have zero derivative");}
        let plain=Device::ndarray();
        let valid_nan=pointer_entropy(Tensor::from_data([[[f32::NAN,1.0]]],&plain),
            Tensor::from_data([[[false,false]]],&plain),Tensor::from_data([[[false]]],&plain));
        assert!(valid_nan.to_data().try_to_vec_as::<f32>().unwrap()[0].is_nan(),"real input NaNs must not be hidden");
    }
    #[test]
    fn exp004_failed_fact_input_diagnostic_reads_actual_groups_at_the_failed_row_cpu(){
        let device=Device::ndarray();
        let mut features=FactOutputFeatures{
            query_hidden:matrix(vec![f32::INFINITY,0.0,1.0,2.0],2,2,&device),
            relation_probabilities:matrix(vec![1.0,0.0,0.0,1.0,0.0,0.0],2,3,&device),
            span_probabilities:matrix(vec![1.0;4],2,2,&device),none_probabilities:matrix(vec![0.0;4],2,2,&device),
            byte_probabilities:matrix(vec![1.0;8],2,4,&device),entropies:matrix(vec![0.0;22],2,11,&device),
            local_energy:matrix(vec![0.0,0.0,0.0,1.0,f32::NAN,2.0],2,3,&device),
            energy_terms:matrix(vec![0.0;10],2,5,&device),geometry:matrix(vec![0.0;6],2,3,&device),
            selected_relation:matrix(vec![0.0,1.0,0.0].repeat(2),2,3,&device),
            selected_relation_probability:matrix(vec![0.0;2],2,1,&device)};
        let report=fact_input_diagnostic(&features,1);
        assert_eq!(report["groups"].as_array().unwrap().len(),11);
        assert_eq!(report["first_invalid_input"]["group"],"local_energy");
        assert_eq!(report["first_invalid_input"]["dimensions"],serde_json::json!([2,3]));
        assert_eq!(report["first_invalid_input"]["location"]["row"],1);
        assert_eq!(report["first_invalid_input"]["location"]["column"],1);
        assert_eq!(report["first_invalid_input"]["location"]["flat_index"],4);
        assert_eq!(report["first_invalid_input"]["location"]["value"],"NaN");
        assert_eq!(report["groups"][0]["matrix_nonfinite_count"],1);
        assert_eq!(report["groups"][0]["nonfinite_in_failed_row"],0,"unrelated rows must not be reported as the failed row");
        features.local_energy=matrix(vec![0.0;6],2,3,&device);
        let report=fact_input_diagnostic(&features,1);
        assert_eq!(report["all_failed_row_inputs_finite"],true);assert!(report["first_invalid_input"].is_null());
    }
    #[test]
    fn exp004_root_compact_selectors_preserve_physical_batch_padding_full_roles_and_assignments_cpu(){
        let device=Device::ndarray();let (b,m,r)=(2,4,3);
        let queries=vec![0,1,4,5,6];let n=queries.len();
        let payload:Vec<_>=(0..b*m).flat_map(|row|(0..r).map(move|label|(100*row+label) as f32)).collect();
        let full=Tensor::<3>::from_data(TensorData::new(payload.clone(),[b,m,r]),&device).reshape([b*m,r]);
        let selected=int(queries.iter().map(|&row|gpu_index(row,b*m)).collect(),b*m,&device);
        let compact=full.select(0,selected.clone());
        let expected:Vec<_>=queries.iter().flat_map(|&row|(0..r).map(move|label|(100*row+label) as f32)).collect();
        assert_eq!(compact.dims(),[n,r]);assert_eq!(compact.to_data().try_to_vec_as::<f32>().unwrap(),expected);
        let scattered=Tensor::<2>::zeros([b*m,r],&device).select_assign(0,selected,compact,IndexingUpdateOp::Assign);
        let values=scattered.to_data().try_to_vec_as::<f32>().unwrap();
        for row in 0..b*m{for label in 0..r{assert_eq!(values[row*r+label],if queries.contains(&row){payload[row*r+label]}else{0.0});}}
        let role_values:Vec<_>=(0..2*n).map(|role|role as f32).collect();
        let roles=matrix(role_values,2*n,1,&device);
        let subject=int((0..n).map(|row|gpu_index(2*row,2*n)).collect(),2*n,&device);
        assert_eq!(roles.clone().select(0,subject.clone()).to_data().try_to_vec_as::<f32>().unwrap(),
            (0..n).map(|row|(2*row) as f32).collect::<Vec<_>>());
        assert_eq!(roles.select(0,subject.add_scalar(1)).to_data().try_to_vec_as::<f32>().unwrap(),
            (0..n).map(|row|(2*row+1) as f32).collect::<Vec<_>>());
        let labels=[0,1,2,0,2,1,0,0];
        let categorical=int(labels.iter().enumerate().map(|(row,&label)|gpu_index(row*r+label,b*m*r)).collect(),b*m*r,&device);
        let values=Tensor::<1>::zeros([b*m*r],&device).select_assign(0,categorical,Tensor::ones([b*m],&device),IndexingUpdateOp::Assign)
            .to_data().try_to_vec_as::<f32>().unwrap();
        for row in 0..b*m{for label in 0..r{assert_eq!(values[row*r+label],if labels[row]==label{1.0}else{0.0});}}
    }
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected="host index")]
    fn exp004_root_host_index_rejects_usize_sentinel_before_cast_cpu(){let _=gpu_index(usize::MAX,8);}
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected="GPU i32 index range")]
    fn exp004_root_host_index_rejects_i32_overflow_before_cast_cpu(){
        let _=gpu_index(i32::MAX as usize+1,i32::MAX as usize+2);
    }
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected="negative sentinel")]
    fn exp004_root_host_index_rejects_negative_sentinel_before_upload_cpu(){
        let _=int(vec![-1],8,&Device::ndarray());
    }
    #[test]
    fn exp004_failed_pointer_row_capture_preserves_actual_values_mask_and_cpu_entropy_reference_cpu(){
        let device=Device::ndarray();
        let probabilities=Tensor::<3>::from_data([[[0.5f32,f32::INFINITY,0.5,0.0],[0.0,0.0,1.0,0.0]]],&device);
        let outside=Tensor::<3,Bool>::from_data([[[false,true,false,false],[false,true,false,false]]],&device);
        let mask=outside.to_data().try_to_vec_as::<bool>().unwrap();
        let diagnostic=pointer_row_diagnostic(&probabilities,&mask,outside.dims(),0,0);
        assert_eq!(diagnostic["probabilities"][1],"inf");assert_eq!(diagnostic["outside"][1],true);
        assert_eq!(diagnostic["valid_nonfinite_count"],0);assert_eq!(diagnostic["outside_nonfinite_count"],1);
        let entropy=diagnostic["cpu_masked_entropy_f64"].as_str().unwrap().parse::<f64>().unwrap();
        assert!((entropy-std::f64::consts::LN_2).abs()<1e-12);
        assert_eq!(diagnostic["cpu_unmasked_entropy_f64"],"-inf");
        let point=pointer_row_diagnostic(&probabilities,&mask,outside.dims(),0,1);
        assert_eq!(point["one_hot_on_valid_channels"],true);
        assert_eq!(point["cpu_masked_entropy_f64"].as_str().unwrap().parse::<f64>().unwrap(),0.0);
        let invalid=Tensor::<3>::from_data([[[f32::NAN,0.0,1.0,0.0],[0.0,0.0,1.0,0.0]]],&device);
        let invalid=pointer_row_diagnostic(&invalid,&mask,outside.dims(),0,0);
        assert_eq!(invalid["valid_nonfinite_count"],1);assert_eq!(invalid["cpu_masked_entropy_f64"],"NaN");
    }
    #[test]
    fn exp004_root_pointer_entropy_observed_flags_are_exact_with_awkward_tail_and_finite_gradients_cpu(){
        let device=Device::ndarray().autodiff();let (rows,keys)=(240,189);
        let mut values=vec![0.0f32;rows*keys];let mut observed=vec![false;rows];
        for row in 0..rows{
            values[row*keys+row%keys]=1.0;observed[row]=row%2==0;
        }
        // Values from an observed field are not predicted inputs; its supplied entropy is zero.
        values[0]=f32::NAN;values[1]=f32::INFINITY;
        values[(rows-1)*keys..].fill(1.0/keys as f32);
        let probabilities=Tensor::<3>::from_data(TensorData::new(values,[1,rows,keys]),&device).require_grad();
        let entropy=pointer_entropy(probabilities.clone(),Tensor::from_data(TensorData::new(vec![false;rows*keys],[1,rows,keys]),&device),
            Tensor::from_data(TensorData::new(observed.clone(),[1,rows,1]),&device));
        let actual=entropy.to_data().try_to_vec_as::<f32>().unwrap();
        assert!(actual[..rows-1].iter().all(|&value|value==0.0));
        assert!((actual[rows-1]-(keys as f32).ln()).abs()<1e-5);
        let gradients=entropy.sum().backward();
        let gradient=probabilities.grad(&gradients).unwrap().to_data().try_to_vec_as::<f32>().unwrap();
        assert!(gradient.iter().all(|value|value.is_finite()));
        for row in 0..rows{
            if observed[row]{assert!(gradient[row*keys..(row+1)*keys].iter().all(|&value|value==0.0));}
        }
    }
    #[cfg(feature="cuda")]
    #[test]
    #[ignore="Spark only: set DRE_TEST_GPU=1"]
    fn exp004_cuda_root_onehot_entropy_and_mixed_fact_features_are_exact_and_finite(){
        use burn::module::Param;
        use dre_relations::{Candidates,StepOutput,pointer::PointerState};
        assert_eq!(std::env::var("DRE_TEST_GPU").as_deref(),Ok("1"));
        let device=dre_core::gpu_device().autodiff();device.seed(20261020);
        let (h,r,entities,t,m)=(512,942,16,188,240);
        let labels=(0..r).map(|index|if index==0{"NO_RELATION".into()}else{format!("R{index}")}).collect();
        let config=RelationExtractorConfig::for_tokenizer(crate::TextConfig::new("unused.model".into(),"a".repeat(64),32),
            crate::OntologyConfig::new(labels,"NO_RELATION".into()));
        let mut model=config.init(&device).unwrap();
        model.denoiser.relation_head.weight=Param::from_tensor(Tensor::zeros([h,r],&device));
        let mut bias=vec![-1024.0f32;r];bias[r-1]=0.0;
        model.denoiser.relation_head.bias=Some(Param::from_tensor(Tensor::from_data(TensorData::new(bias,[r]),&device)));
        model.denoiser.pointer_head.none=Param::from_tensor(Tensor::zeros([h],&device));
        let text=(0..t).map(|token|format!("t{token:03}")).collect::<Vec<_>>().join(" ");
        let offsets:Vec<_>=(0..t).map(|token|(5*token,5*token+4)).collect();
        let entity_tokens:Vec<_>=(0..entities).map(|entity|entity*(t-1)/(entities-1)).collect();
        let documents=vec![DocumentEntities{entities:entity_tokens.iter().map(|&token|Entity::provided(vec![TokenSpan{start:token,end:token+1}])).collect()}];
        let layout=dre_core::DocumentLayout::one_document_per_row(&[t],t);
        let plan=SlotPlan::new(&layout,&[documents],&Candidates::AllOrderedPairs).unwrap();
        assert_eq!(plan.slots_per_row(),m);
        let source=Tensor::<3>::from_data(TensorData::new((0..t).flat_map(|token|vec![(token+1) as f32/t as f32;h]).collect::<Vec<_>>(),[1,t,h]),&device).require_grad();
        let docs=[SourcePointerDocument{row:0,document:0,first_token:0,text:&text,token_offsets:&offsets}];
        let context=SourcePointerContext::new(&plan,source.clone(),&docs,model.denoiser.pointer_head.none.val()).unwrap();
        let pairs=model.pairs.forward(source.clone(),&plan.tensors(&device));
        let supplied:Vec<_>=entity_tokens.iter().enumerate().map(|(entity,&token)|ProvidedEntity{
            row:0,document:0,entity,id:format!("e{entity}"),mentions:vec![offsets[token]],selected_alias:offsets[token],facts:None}).collect();
        let initial:Vec<_>=plan.rows()[0].iter().map(|slot|{
            let endpoint=|entity:usize|{let span=offsets[entity_tokens[entity]];context.span_endpoints(0,0,span.0,span.1)[0]};
            let subject=endpoint(slot.subject);let object=endpoint(slot.object);
            [Some(subject[0]),Some(subject[1]),Some(object[0]),Some(object[1])]
        }).collect();
        let valid=plan.tensors(&device).slot_valid;
        let tables=model.denoiser.joint_circuit.endpoint_tables(&context);
        for case in 0..3{
            model.denoiser.pointer_head.object_end_query.weight=Param::from_tensor(if case==2{
                Tensor::zeros([h,h],&device)}else{Tensor::eye(h,&device).mul_scalar(1000.0)});
            let mut observations=initial.clone();if case>0{observations[m-1][3]=None;}
            let state=PointerState::initial(&context,&observations).unwrap();
            let hidden=Tensor::ones([1,m,h],&device);
            let last=PointerStepOutput{annotations:StepOutput{
                relation:model.denoiser.relation_head.forward(hidden.clone()),
                evidence_start:Tensor::zeros([1,m,t],&device),evidence_end:Tensor::zeros([1,m,t],&device)},
                pointers:model.denoiser.pointer_head.logits(hidden.clone(),&context,0..m),hidden};
            let supplied_evidence=state.circuit_evidence(&valid);
            let circuit=model.denoiser.joint_circuit.call(last.hidden.clone(),last.annotations.relation.clone(),&last.pointers.token,&tables,&valid,&supplied_evidence);
            let (_,conditional_tokens)=circuit.conditional_log_marginals(&supplied_evidence,true);
            let candidates=if case==0{BoundaryCandidates::fixed(&context,&state,&last)}
                else{model.boundary_pair_scorer.candidates(&model.denoiser.pointer_head,&context,&state,&last,&conditional_tokens,None)};
            let boundary=if candidates.scored_roles.is_empty(){candidates.fixed_output()}
                else{model.boundary_pair_scorer.forward(&candidates,&vec![false;candidates.scored_roles.len()])};
            let domains=RelationDomains::all(&plan,config.ontology.labels.len(),config.no_relation_label(),&device);
            let prepared=prepare_head_batch(&model,&config,&plan,&domains,&pairs,&context,&last,&circuit,&supplied_evidence,
                &candidates,&boundary,&docs,Some(&supplied),None,None).unwrap();
            let entropy=prepared.fact.entropies.to_data().try_to_vec_as::<f32>().unwrap();
            assert!(entropy.iter().all(|value|value.is_finite()));
            assert!(entropy[..(m-1)*11].iter().all(|&value|value==0.0),"earlier fully observed rows retain exact zero entropy");
            if case==0{
                assert!(entropy.iter().all(|&value|value==0.0));
                assert!(prepared.fact.span_probabilities.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==1.0));
                assert!(prepared.fact.none_probabilities.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==0.0));
                assert!(prepared.fact.byte_probabilities.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|&value|value==1.0));
            }else{
                assert_eq!(candidates.scored_roles,vec![2*(m-1)+1]);
                let flags=candidates.field_observed.to_data().try_to_vec_as::<f32>().unwrap();
                assert_eq!(&flags[(m-1)*4..m*4],&[1.0,1.0,1.0,0.0]);
                let last_row=&entropy[(m-1)*11..m*11];
                for column in [0,1,3,4,5,7,8,9]{assert_eq!(last_row[column],0.0,"observed field remains its exact constant");}
                if case==1{
                    let actual=candidates.token_probabilities[3].to_data().try_to_vec_as::<f32>().unwrap();
                    let actual=&actual[(m-1)*(t+1)..m*(t+1)];
                    assert_eq!(actual[t-1],1.0,"computed unobserved OE selects the last source token");
                    assert!(actual.iter().enumerate().all(|(key,&value)|key==t-1||value==0.0),"computed distribution is genuinely one-hot, including NONE");
                    assert_eq!(last_row[6],0.0,"actual unobserved one-hot entropy, 240x189 awkward tail");
                }
                else{assert!((last_row[6]-((t+1) as f32).ln()).abs()<1e-5,"unobserved uniform entropy must be computed, never replaced by zero");}
            }
            let probabilities=model.fact_output_decider.probabilities(&prepared.fact);
            assert!(probabilities.to_data().try_to_vec_as::<f32>().unwrap().iter().all(|value|value.is_finite()&&(0.0..=1.0).contains(value)));
            let gradients=probabilities.sum().backward();
            let gradient=model.fact_output_decider.output.weight.val().grad(&gradients).unwrap();
            let gradient=gradient.to_data().try_to_vec_as::<f32>().unwrap();
            assert!(gradient.iter().all(|value|value.is_finite()));assert!(gradient.iter().any(|&value|value!=0.0));
            assert!(source.grad(&gradients).is_none(),"Fact inputs remain detached");
        }
    }
}
