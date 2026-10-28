//! Additional encoder + H2-only diagnosis after the full extraction trace; never used by inference.
//! Uses the saved head decoder as ground truth. Only gold byte-alternative ranks are computed here.
use super::*;
use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use dre_relations::mention_head::{MentionOutput, MentionSpan, ScoredMention};
use dre_relations::pointer::{SourcePointerContext, SourcePointerDocument};

#[derive(Debug, Clone, Copy, Default, Serialize)]
struct ProposalEvidence {
    actual_head_proposal: bool,
    geometry_available: bool,
    byte_alternative_survives: bool,
    above_score_cutoff: bool,
}
impl ProposalEvidence {
    fn merge(&mut self, other: Self) {
        self.actual_head_proposal |= other.actual_head_proposal;
        self.geometry_available |= other.geometry_available;
        self.byte_alternative_survives |= other.byte_alternative_survives;
        self.above_score_cutoff |= other.above_score_cutoff;
    }
    fn cause(self) -> &'static str {
        if self.actual_head_proposal { "actual_head_proposal" }
        else if !self.geometry_available { "no_legal_geometry_within_saved_W" }
        else if !self.byte_alternative_survives { "byte_alternatives_pruned" }
        else if !self.above_score_cutoff { "score_cutoff" }
        else { "document_topk" }
    }
}

// Match mention_head::compare_mentions, including f32 score ties and token-representation ties.
// This ranks targeted gold alternatives only; head.decode still performs the actual selection.
fn compare_probe_mentions(left: &ScoredMention, right: &ScoredMention) -> std::cmp::Ordering {
    right.score.partial_cmp(&left.score).expect("validated finite mention scores")
        .then_with(|| (left.raw_start,left.raw_end,left.span,left.start_byte,left.end_byte)
            .cmp(&(right.raw_start,right.raw_end,right.span,right.start_byte,right.end_byte)))
}

struct MentionReadouts {
    logits: Vec<f32>,
    starts: Vec<f32>,
    ends: Vec<f32>,
    classes: usize,
    interval_rows: BTreeMap<usize,usize>,
}
impl MentionReadouts {
    fn read(output: &MentionOutput, context: &SourcePointerContext, selected: &BTreeSet<usize>) -> Result<Self,String> {
        let count = output.spans.len();
        if output.logits.dims() != [count] || output.start_byte_log_probs.dims() != [count,context.byte_classes]
            || output.end_byte_log_probs.dims() != [count,context.byte_classes] {
            return Err("head output dimensions differ from its enumerated spans/source byte classes".into());
        }
        let interval_rows = selected.iter().copied().enumerate().map(|(row,interval)| (interval,row)).collect();
        if selected.is_empty() {
            return Ok(Self {logits:Vec::new(),starts:Vec::new(),ends:Vec::new(),classes:context.byte_classes,interval_rows});
        }
        let indices = Tensor::<1,Int>::from_data(TensorData::new(selected.iter().map(|&index| index as i32).collect::<Vec<_>>(),
            [selected.len()]),&output.logits.device());
        Ok(Self {
            logits: output.logits.clone().select(0,indices.clone()).to_data().try_to_vec_as::<f32>()
                .map_err(|error| format!("proposal logits: {error:?}"))?,
            starts: output.start_byte_log_probs.clone().select(0,indices.clone()).to_data().try_to_vec_as::<f32>()
                .map_err(|error| format!("proposal start bytes: {error:?}"))?,
            ends: output.end_byte_log_probs.clone().select(0,indices).to_data().try_to_vec_as::<f32>()
                .map_err(|error| format!("proposal end bytes: {error:?}"))?,
            classes: context.byte_classes, interval_rows,
        })
    }
    fn score(&self, interval: usize, start_byte: usize, end_byte: usize) -> Result<f32,String> {
        let score = self.logits[interval] + self.starts[interval*self.classes+start_byte]
            + self.ends[interval*self.classes+end_byte];
        if !score.is_finite() { return Err("nonfinite legal gold-alternative score in proposal probe".into()); }
        Ok(score)
    }
}

#[derive(Debug, Serialize)]
struct GoldProposalRepresentation {
    interval_index: usize,
    token_span: [usize;2],
    byte_offsets: [usize;2],
    interval_logit: f32,
    start_byte_log_probability: f32,
    end_byte_log_probability: f32,
    joint_score: f32,
    byte_alternative_rank: usize,
    legal_byte_alternatives: usize,
    survives_byte_alternatives: bool,
    at_or_above_score_cutoff: bool,
}
#[derive(Debug, Serialize)]
struct GoldProposalAlias {
    span: [usize;2],
    minimum_token_width: Option<usize>,
    evidence: ProposalEvidence,
    cause: &'static str,
    best_joint_score: Option<f32>,
    best_surviving_joint_score: Option<f32>,
    best_byte_alternative_rank: Option<usize>,
    representations: Vec<GoldProposalRepresentation>,
}

fn probe_gold_alias(context: &SourcePointerContext, intervals: &[MentionSpan], readouts: &MentionReadouts,
    actual: &BTreeSet<(usize,usize)>, byte_alternatives: usize, threshold: f64,
    raw_start: usize, raw_end: usize) -> Result<GoldProposalAlias,String> {
    let endpoints = context.span_endpoints(0,0,raw_start,raw_end);
    let minimum_token_width = endpoints.iter().map(|[start,end]| end.token+1-start.token).min();
    let mut evidence = ProposalEvidence { actual_head_proposal: actual.contains(&(raw_start,raw_end)), ..Default::default() };
    let mut representations = Vec::new();
    for [first,last] in endpoints {
        let span = MentionSpan {row:0,document:0,token_start:first.token,token_end:last.token+1};
        let Ok(interval) = intervals.binary_search(&span) else { continue; };
        let score_row = *readouts.interval_rows.get(&interval).ok_or("gold interval was not included in diagnostic readouts")?;
        evidence.geometry_available = true;
        let start = context.token_offsets[0][first.token].as_ref().ok_or("gold start has no source metadata")?;
        let end = context.token_offsets[0][last.token].as_ref().ok_or("gold end has no source metadata")?;
        let score = readouts.score(score_row,first.byte_offset,last.byte_offset)?;
        let target = ScoredMention {span,raw_start,raw_end,start_byte:first.byte_offset,end_byte:last.byte_offset,score};
        let mut rank = 1;
        let mut legal = 0;
        for &start_byte in &start.valid_offsets {
            for &end_byte in &end.valid_offsets {
                let candidate_start = start.start+start_byte;
                let candidate_end = end.start+end_byte;
                if candidate_start >= candidate_end { continue; }
                legal += 1;
                let candidate = ScoredMention {span,raw_start:candidate_start,raw_end:candidate_end,start_byte,end_byte,
                    score:readouts.score(score_row,start_byte,end_byte)?};
                rank += usize::from(compare_probe_mentions(&candidate,&target).is_lt());
            }
        }
        let survives = rank <= byte_alternatives;
        let above = f64::from(score) >= threshold;
        evidence.byte_alternative_survives |= survives;
        evidence.above_score_cutoff |= survives && above;
        representations.push(GoldProposalRepresentation {interval_index:interval,token_span:[span.token_start,span.token_end],
            byte_offsets:[first.byte_offset,last.byte_offset],interval_logit:readouts.logits[score_row],
            start_byte_log_probability:readouts.starts[score_row*readouts.classes+first.byte_offset],
            end_byte_log_probability:readouts.ends[score_row*readouts.classes+last.byte_offset],joint_score:score,
            byte_alternative_rank:rank,legal_byte_alternatives:legal,survives_byte_alternatives:survives,
            at_or_above_score_cutoff:above});
    }
    if evidence.actual_head_proposal && !evidence.above_score_cutoff {
        return Err(format!("actual head proposal [{raw_start},{raw_end}) lacks a surviving above-cutoff exact representation"));
    }
    let best_joint_score = representations.iter().map(|representation| representation.joint_score).max_by(f32::total_cmp);
    let best_surviving_joint_score = representations.iter().filter(|representation| representation.survives_byte_alternatives)
        .map(|representation| representation.joint_score).max_by(f32::total_cmp);
    let best_byte_alternative_rank = representations.iter().map(|representation| representation.byte_alternative_rank).min();
    Ok(GoldProposalAlias {span:[raw_start,raw_end],minimum_token_width,evidence,cause:evidence.cause(),
        best_joint_score,best_surviving_joint_score,best_byte_alternative_rank,representations})
}

#[derive(Debug, Default, Serialize)]
struct ProposalCounts {
    entities: u64,
    aliases: u64,
    alias_rescued_entities: u64,
    entity_causes: BTreeMap<&'static str,u64>,
    alias_causes: BTreeMap<&'static str,u64>,
}
impl ProposalCounts {
    fn add(&mut self, evidence: ProposalEvidence, aliases: &[GoldProposalAlias]) {
        self.entities += 1;
        self.aliases += aliases.len() as u64;
        let emitted = aliases.iter().filter(|alias| alias.evidence.actual_head_proposal).count();
        self.alias_rescued_entities += u64::from(emitted > 0 && emitted < aliases.len());
        *self.entity_causes.entry(evidence.cause()).or_default() += 1;
        for alias in aliases { *self.alias_causes.entry(alias.cause).or_default() += 1; }
    }
    fn merge(&mut self, other: &Self) {
        self.entities += other.entities;
        self.aliases += other.aliases;
        self.alias_rescued_entities += other.alias_rescued_entities;
        for (key,value) in &other.entity_causes { *self.entity_causes.entry(*key).or_default() += *value; }
        for (key,value) in &other.alias_causes { *self.alias_causes.entry(*key).or_default() += *value; }
    }
}
#[derive(Debug, Serialize)]
struct ProposalGroups {
    all_source_known_native_entities: ProposalCounts,
    positive_gold_relevant_entities: ProposalCounts,
    full_trace_absent_both_streams: Option<ProposalCounts>,
    positive_gold_relevant_full_trace_absent_both_streams: Option<ProposalCounts>,
}
impl ProposalGroups {
    fn new(reference: bool) -> Self {
        Self {all_source_known_native_entities:ProposalCounts::default(),positive_gold_relevant_entities:ProposalCounts::default(),
            full_trace_absent_both_streams:reference.then(ProposalCounts::default),
            positive_gold_relevant_full_trace_absent_both_streams:reference.then(ProposalCounts::default)}
    }
    fn add(&mut self, evidence: ProposalEvidence, aliases: &[GoldProposalAlias], relevant: bool, absent: bool) {
        self.all_source_known_native_entities.add(evidence,aliases);
        if relevant { self.positive_gold_relevant_entities.add(evidence,aliases); }
        if absent {
            if let Some(counts) = &mut self.full_trace_absent_both_streams { counts.add(evidence,aliases); }
            if relevant {
                if let Some(counts) = &mut self.positive_gold_relevant_full_trace_absent_both_streams { counts.add(evidence,aliases); }
            }
        }
    }
    fn merge(&mut self, other: &Self) {
        self.all_source_known_native_entities.merge(&other.all_source_known_native_entities);
        self.positive_gold_relevant_entities.merge(&other.positive_gold_relevant_entities);
        if let (Some(total),Some(row)) = (&mut self.full_trace_absent_both_streams,&other.full_trace_absent_both_streams) { total.merge(row); }
        if let (Some(total),Some(row)) = (&mut self.positive_gold_relevant_full_trace_absent_both_streams,&other.positive_gold_relevant_full_trace_absent_both_streams) { total.merge(row); }
    }
}

struct ReferenceEntity {
    head: bool,
    absent_both: bool,
    aliases: BTreeMap<(usize,usize),bool>,
}
type RowKey = (usize,String,usize);
struct ModelProposalReference {
    config_sha256: String,
    tokenizer_model_sha256: String,
    cohort_fingerprint_sha256: String,
    rows: BTreeMap<RowKey,BTreeMap<usize,ReferenceEntity>>,
}
type ProposalReference = BTreeMap<String,ModelProposalReference>;
fn required_index(value: &Value, key: &str) -> Result<usize,String> {
    usize::try_from(value[key].as_u64().ok_or_else(|| format!("trace reference lacks integer {key}"))?)
        .map_err(|_| format!("trace reference {key} exceeds usize"))
}
fn read_proposal_reference(path: &Path) -> Result<ProposalReference,String> {
    let mut reference = ProposalReference::new();
    for (line_index,line) in BufReader::new(File::open(path).map_err(|error| error.to_string())?).lines().enumerate() {
        let line = line.map_err(|error| error.to_string())?;
        if line.trim().is_empty() { continue; }
        let row: Value = serde_json::from_str(&line).map_err(|error| format!("trace line {}: {error}",line_index+1))?;
        if row["kind"] != "gold_pair_trace_document" { continue; }
        let model = row["checkpoint"]["model_sha256"].as_str().ok_or("trace reference lacks model SHA256")?.to_owned();
        let config_sha256 = row["checkpoint"]["config_sha256"].as_str().ok_or("trace reference lacks config SHA256")?;
        let tokenizer_model_sha256 = row["checkpoint"]["tokenizer_model_sha256"].as_str().ok_or("trace reference lacks tokenizer model SHA256")?;
        let cohort_fingerprint_sha256 = row["cohort"]["fingerprint_sha256"].as_str().ok_or("trace reference lacks ordered native/input fingerprint")?;
        let identity = &row["identity"];
        let key = (required_index(identity,"native_row_index")?,identity["record_sha256"].as_str()
            .ok_or("trace reference lacks record SHA256")?.to_owned(),required_index(identity,"hash_occurrence")?);
        if row["trace"]["entity_funnel"]["proposal_stream_capture"] != "captured_union" {
            return Err("trace reference did not capture head/retained union streams".into());
        }
        let mut entities = BTreeMap::new();
        for entity in row["trace"]["entity_funnel"]["entities"].as_array().ok_or("trace reference lacks entity funnel")? {
            let index = required_index(entity,"entity_index")?;
            let head = entity["flags"]["any_exact_head"].as_bool().ok_or("trace reference lacks entity head flag")?;
            let mut aliases = BTreeMap::new();
            for alias in entity["aliases"].as_array().ok_or("trace reference lacks aliases")? {
                let span = alias["span"].as_array().filter(|span| span.len()==2).ok_or("trace reference has invalid alias span")?;
                let start = usize::try_from(span[0].as_u64().ok_or("invalid alias start")?).map_err(|error| error.to_string())?;
                let end = usize::try_from(span[1].as_u64().ok_or("invalid alias end")?).map_err(|error| error.to_string())?;
                let emitted = alias["flags"]["any_exact_head"].as_bool().ok_or("trace reference lacks alias head flag")?;
                if aliases.insert((start,end),emitted).is_some() { return Err("duplicate reference alias identity".into()); }
            }
            if aliases.values().any(|&emitted| emitted) != head { return Err("reference entity/alias head flags disagree".into()); }
            let inventory = entity["inventory_status"].as_str().ok_or("trace reference lacks inventory status")?;
            if entities.insert(index,ReferenceEntity {head,aliases,absent_both:inventory=="absent_from_both_captured_proposal_streams"}).is_some() {
                return Err("duplicate reference entity index".into());
            }
        }
        let model = reference.entry(model).or_insert_with(|| ModelProposalReference {
            config_sha256:config_sha256.to_owned(),tokenizer_model_sha256:tokenizer_model_sha256.to_owned(),
            cohort_fingerprint_sha256:cohort_fingerprint_sha256.to_owned(),rows:BTreeMap::new()});
        if model.config_sha256!=config_sha256 || model.tokenizer_model_sha256!=tokenizer_model_sha256
            || model.cohort_fingerprint_sha256!=cohort_fingerprint_sha256 {
            return Err("full trace changed config/tokenizer/ordered native input identity within one model".into());
        }
        if key.0 != model.rows.len() { return Err("full trace must contain original native rows in order starting at zero".into()); }
        if model.rows.insert(key,entities).is_some() { return Err("duplicate reference native row occurrence".into()); }
    }
    if reference.is_empty() { return Err("reference contains no completed gold_pair_trace_document records".into()); }
    Ok(reference)
}

fn proposal_checkpoint(role: &str, weights: &Path, expected_sha256: Option<&str>, loader: &LoaderConfig,
    per_shard: usize, source: &Value, cohort_reference: Option<&Value>, trace_reference: Option<&ProposalReference>,
    out: &mut File) -> Result<(Value,Value),String> {
    use crate::train::checkpoint_bundle::{CONFIG_FILE,MANIFEST_FILE,WEIGHTS_FILE,checksum};
    use crate::train::production_data::fixed_native_validation;
    use crate::train::production_recovery::document_identity;
    let started = Instant::now();
    let weights = std::fs::canonicalize(weights).map_err(|error| error.to_string())?;
    log(out,json!({"kind":"gold_mention_proposals_checkpoint_loading","role":role,"weights":weights}))?;
    let device = if std::env::var_os("DRE_DIAG_CPU").is_some() { Device::ndarray() } else { gpu_device() };
    device.seed(crate::eval::modes::COHORT_SEED);
    let bundle = load_bundle(&weights,&device).map_err(|error| error.to_string())?;
    if bundle.manifest.phase != 2 { return Err("proposal probe requires a phase-2 bundle".into()); }
    let model_sha256 = &bundle.manifest.files.iter().find(|entry| entry.file==WEIGHTS_FILE).ok_or("bundle lacks model checksum")?.sha256;
    if expected_sha256.is_some_and(|pin| pin != model_sha256.as_str()) { return Err(format!("{role} model differs from explicit SHA256 pin")); }
    let config = bundle.config;
    let saved = config.mention_head.as_ref().ok_or("bundle has no mention head")?;
    let model = bundle.model.valid();
    let head = model.mention_head.as_ref().ok_or("loaded model has no mention head")?;
    let checkpoint = json!({"role":role,"weights":weights,"model_sha256":model_sha256,"optimizer_steps":bundle.manifest.optimizer_steps,
        "model_checksum_scope":"actual weight bytes verified by load_bundle; no optimizer loaded",
        "manifest_sha256":checksum(&weights.join(MANIFEST_FILE)).map_err(|error| error.to_string())?,
        "config_sha256":checksum(&weights.join(CONFIG_FILE)).map_err(|error| error.to_string())?,
        "tokenizer_model_sha256":config.text.tokenizer_model_sha256,
        "posterior_policy_sha256":crate::eval::calibration::posterior_policy_sha256(&config)});
    let mut loader = loader.clone();
    loader.tokenizer_config = weights.join(TOKENIZER_CONFIG_FILE);
    if loader.max_tokens != config.encoder.max_tokens || per_shard==0 { return Err("actual native loader limit/per-shard input differs".into()); }
    let shards = gold_pair_trace_shards(&loader)?;
    let validation = fixed_native_validation(&loader,&config.ontology,per_shard)?;
    let examples = validation.examples;
    if examples.len()!=54 || examples.iter().any(|example| example.record.split!="validation") {
        return Err(format!("expected all 54 native validation rows, got {}; skipped {:?}",examples.len(),validation.skipped));
    }
    let hashes: Vec<_> = examples.iter().map(document_identity).collect();
    let rows = gold_pair_trace_row_identities(&hashes);
    let selected: Vec<_> = (0..examples.len()).collect();
    let fingerprint = gold_pair_trace_fingerprint(&rows,&selected,&config.text.tokenizer_model_sha256,&shards);
    if let Some(previous) = cohort_reference { gold_pair_trace_reconcile_fingerprint(previous,&fingerprint)?; }
    let reference_model = trace_reference.map(|reference| reference.get(model_sha256).ok_or("full trace lacks this model SHA256")).transpose()?;
    if let Some(reference) = reference_model {
        if Some(reference.config_sha256.as_str()) != checkpoint["config_sha256"].as_str()
            || reference.tokenizer_model_sha256 != config.text.tokenizer_model_sha256 {
            return Err("full trace config/tokenizer identity differs from this verified pinned bundle".into());
        }
        if reference.cohort_fingerprint_sha256 != gold_pair_trace_digest(&fingerprint)? {
            return Err("full trace ordered native rows/selected identities/shard bytes differ from this probe".into());
        }
    }
    let references = reference_model.map(|reference| &reference.rows);
    if let Some(reference) = references {
        if reference.len()!=rows.len() { return Err("full trace row-occurrence count differs from native54".into()); }
        for row in &rows {
            if !reference.contains_key(&(row.native_row_index,row.record_sha256.to_owned(),row.hash_occurrence)) {
                return Err(format!("full trace lacks native row {} hash {} occurrence {}",row.native_row_index,row.record_sha256,row.hash_occurrence));
            }
        }
    }
    log(out,json!({"kind":"gold_mention_proposals_checkpoint_begin","checkpoint":checkpoint,"cohort_source":source,
        "actual_loader_config":loader,"native_validation_shards":shards,"cohort_fingerprint":fingerprint,
        "saved_mention_head":saved,"native_documents":examples.len(),"unique_native_record_hashes":hashes.iter().collect::<HashSet<_>>().len(),
        "execution":"additional plain-device valid-mode encoder and H2 forward once per full source document; public head.decode; no denoiser/refinement/linker/fact passes",
        "gold_conditioning":false,"diagnostic_readouts":"three additional host reads selecting only gold-relevant interval rows from existing H2 logits/start/end byte log probabilities, after unconditioned forward/decode",
        "joint_score_arithmetic":"f32(interval_logit + start_lp), then f32(partial_score + end_lp), exactly decoder order",
        "byte_rank":"one-based within the same enumerated interval over every legal raw_start < raw_end UTF-8 byte pair; descending joint f32 score, then exact decoder raw/span/offset ties",
        "reference_validation_requested":references.is_some(),"device_seed":crate::eval::modes::COHORT_SEED,
        "device_execution":if std::env::var_os("DRE_DIAG_CPU").is_some(){"ndarray_cpu"}else{"cuda"},
        "cuda_memory_limit_bytes":std::env::var("DRE_CUDA_MEMORY_LIMIT_BYTES").ok(),"cuda_memory_reserve_bytes":std::env::var("DRE_CUDA_MEMORY_RESERVE_BYTES").ok()}))?;
    let mut total = ProposalGroups::new(references.is_some());
    let mut sources = BTreeMap::<String,ProposalGroups>::new();
    for (example,row) in examples.iter().zip(&rows) {
        let document_started = Instant::now();
        let identity = json!({"native_row_index":row.native_row_index,"record_sha256":row.record_sha256,"hash_occurrence":row.hash_occurrence,
            "id":example.record.id,"source":example.record.source,"language":example.record.language,"split":example.record.split,"tokens":example.tokenized.len()});
        log(out,json!({"kind":"gold_mention_proposals_document_begin","checkpoint":checkpoint,"identity":identity}))?;
        let tokens = example.tokenized.len();
        let ids = example.tokenized.ids();
        let input_ids = Tensor::<2,Int>::from_data(TensorData::new(ids.iter().map(|&id| id as i32).collect::<Vec<_>>(),[1,tokens]),&device);
        let layout = BatchLayout::new(DocumentLayout::one_document_per_row(&[tokens],tokens),&device);
        let encoded = model.encode(&input_ids,&layout);
        let plan = SlotPlan::queries(&layout.host,&[vec![config.denoiser.source_queries.count(tokens)]]).map_err(|error| error.to_string())?;
        let offsets: Vec<_> = example.tokenized.tokens().iter().map(|token| (token.raw.start(),token.raw.end())).collect();
        let documents = [SourcePointerDocument {row:0,document:0,first_token:0,text:&example.record.text,token_offsets:&offsets}];
        let context = SourcePointerContext::new(&plan,encoded.h_final.clone(),&documents,model.denoiser.pointer_head.none.val())?;
        let output = head.forward(encoded.h_final,&layout,&context);
        let decoded = head.decode(&output,&context,&layout).map_err(|error| error.to_string())?;
        let actual: BTreeSet<_> = decoded.iter().map(|mention| (mention.raw_start,mention.raw_end)).collect();
        let selected_intervals: BTreeSet<_> = example.record.entities.iter().flat_map(|entity| &entity.mentions)
            .flat_map(|alias| context.span_endpoints(0,0,alias.start,alias.end))
            .filter_map(|[first,last]| output.spans.binary_search(&MentionSpan {row:0,document:0,token_start:first.token,token_end:last.token+1}).ok()).collect();
        let readouts = MentionReadouts::read(&output,&context,&selected_intervals)?;
        let capacity = 32.max((saved.rho*tokens as f64).ceil() as usize);
        let minimum_selected_score = decoded.iter().map(|mention| mention.score).min_by(f32::total_cmp);
        let gold: BTreeSet<_> = example.gold.iter().filter(|gold| gold.label!=config.no_relation_label()).map(|gold| (gold.subject,gold.object,gold.label)).collect();
        let relevant: HashSet<_> = gold.iter().flat_map(|&(subject,object,_)| [subject,object]).collect();
        let reference_row = references.map(|reference| &reference[&(row.native_row_index,row.record_sha256.to_owned(),row.hash_occurrence)]);
        if reference_row.is_some_and(|reference| reference.len()!=example.record.entities.len()) { return Err("full trace entity count differs from this native row".into()); }
        let mut document_counts = ProposalGroups::new(references.is_some());
        let mut entities = Vec::with_capacity(example.record.entities.len());
        let mut mismatches = Vec::new();
        for (entity_index,entity) in example.record.entities.iter().enumerate() {
            let alias_spans: BTreeSet<_> = entity.mentions.iter().map(|alias| (alias.start,alias.end)).collect();
            let mut aliases = Vec::with_capacity(alias_spans.len());
            let mut evidence = ProposalEvidence::default();
            for &(start,end) in &alias_spans {
                let alias = probe_gold_alias(&context,&output.spans,&readouts,&actual,saved.byte_alternatives,saved.score_threshold,start,end)?;
                evidence.merge(alias.evidence);
                aliases.push(alias);
            }
            if evidence.cause()=="document_topk" && decoded.len()!=capacity {
                return Err("gold surviving above-cutoff head candidate was absent but actual top-K was not saturated".into());
            }
            let reference_entity = reference_row.map(|reference| reference.get(&entity_index).ok_or("full trace lacks native entity index")).transpose()?;
            if let Some(reference) = reference_entity {
                if reference.aliases.keys().copied().collect::<BTreeSet<_>>() != alias_spans {
                    return Err("full trace exact alias identities differ from the native record".into());
                }
                if reference.head != evidence.actual_head_proposal {
                    mismatches.push(json!({"entity_index":entity_index,"level":"entity","expected":reference.head,"actual":evidence.actual_head_proposal}));
                }
                for alias in &aliases {
                    let expected = reference.aliases[&(alias.span[0],alias.span[1])];
                    if expected != alias.evidence.actual_head_proposal {
                        mismatches.push(json!({"entity_index":entity_index,"level":"alias","span":alias.span,"expected":expected,"actual":alias.evidence.actual_head_proposal}));
                    }
                }
            }
            let absent = reference_entity.is_some_and(|reference| reference.absent_both);
            let positive = relevant.contains(&entity_index);
            document_counts.add(evidence,&aliases,positive,absent);
            let best_joint_score = aliases.iter().filter_map(|alias| alias.best_joint_score).max_by(f32::total_cmp);
            let best_surviving_joint_score = aliases.iter().filter_map(|alias| alias.best_surviving_joint_score).max_by(f32::total_cmp);
            let best_byte_alternative_rank = aliases.iter().filter_map(|alias| alias.best_byte_alternative_rank).min();
            entities.push(json!({"entity_index":entity_index,"source_entity_id":entity.id,"positive_gold_relevant":positive,
                "full_trace_absent_both_streams":reference_entity.map(|reference| reference.absent_both),"cause":evidence.cause(),"evidence":evidence,
                "best_joint_score":best_joint_score,"best_surviving_joint_score":best_surviving_joint_score,"best_byte_alternative_rank":best_byte_alternative_rank,"aliases":aliases}));
        }
        if !mismatches.is_empty() {
            for entity in &mut entities {
                entity["cause"] = Value::Null;
                for alias in entity["aliases"].as_array_mut().expect("probe alias array") { alias["cause"] = Value::Null; }
            }
        }
        log(out,json!({"kind":"gold_mention_proposals_document","checkpoint":checkpoint,"identity":identity,"entities":entities,
            "enumerated_intervals":output.spans.len(),"actual_decoded_proposals":decoded.len(),"saved_topk_capacity":capacity,
            "diagnostic_interval_readouts":selected_intervals.len(),
            "minimum_selected_score":minimum_selected_score,"saved_byte_alternatives":saved.byte_alternatives,"saved_score_threshold":saved.score_threshold,
            "reference_reconciliation":{"requested":references.is_some(),"replay_reconciled":references.map(|_| mismatches.is_empty()),"mismatches":mismatches},
            "document_seconds":document_started.elapsed().as_secs_f64()}))?;
        if !mismatches.is_empty() {
            log(out,json!({"kind":"gold_mention_proposals_checkpoint_summary","summary":{"checkpoint":checkpoint,
                "completed_rows":row.native_row_index+1,"counts":null,"prior_reconciled_row_counts":total,
                "reference_reconciliation":{"replay_reconciled":false,"mismatches":mismatches.len(),"failed_identity":identity},
                "attribution":"refused for mismatched row; its cause fields suppressed; diagnostic stopped before further rows/checkpoints"}}))?;
            return Err(format!("{role} head probe differs from full trace at native row {}; mismatch observations preserved, cause attribution stopped",row.native_row_index));
        }
        total.merge(&document_counts);
        sources.entry(format!("{}/{}",example.record.source,example.record.language))
            .or_insert_with(|| ProposalGroups::new(references.is_some())).merge(&document_counts);
    }
    let summary = json!({"checkpoint":checkpoint,"counts":total,"source_language_counts":sources,"native_documents":examples.len(),
        "reference_reconciliation":{"requested":references.is_some(),"replay_reconciled":references.map(|_| true),"mismatches":0},
        "counting":"native row exposure preserved including duplicate; each source-known entity once per row; exact aliases deduplicated within entity; positive relevance uses deduplicated positive gold triples",
        "cause_scope":"head-proposal decision only, not CODPULA/retained proposals, linker, final inventory or relation inference; alias/interval alternatives may rescue an entity",
        "score_cutoff_interpretation":"factual saved decoder stage on a learned joint score; not evidence of a manual bug or permission to lower the cutoff",
        "wall_seconds":started.elapsed().as_secs_f64()});
    log(out,json!({"kind":"gold_mention_proposals_checkpoint_summary","summary":summary}))?;
    Ok((fingerprint,summary))
}

#[test]
#[ignore = "additional pinned encoder/H2-only diagnostic; CUDA requires explicit approval, CPU fallback is opt-in"]
fn production_gold_mention_proposals() -> Result<(),String> {
    #[cfg(feature="cuda")]
    if std::env::var_os("DRE_DIAG_CPU").is_none() { require_gpu_test_enabled(); }
    #[cfg(not(feature="cuda"))]
    if std::env::var_os("DRE_DIAG_CPU").is_none() { return Err("select DRE_DIAG_CPU or approved CUDA invocation".into()); }
    #[allow(unreachable_code)]
    {
        let weights = PathBuf::from(std::env::var_os("DRE_DIAG_WEIGHTS").ok_or("DRE_DIAG_WEIGHTS is required")?);
        let baseline = std::env::var_os("DRE_DIAG_BASELINE_WEIGHTS").map(PathBuf::from);
        let report = PathBuf::from(std::env::var_os("DRE_DIAG_REPORT").ok_or("DRE_DIAG_REPORT is required")?);
        if !diagnosis_report_path_is_allowed(&report) || !report.starts_with("runs/exp") { return Err("proposal reports must be new relative runs/exp files".into()); }
        if std::env::var_os("DRE_DIAG_RECORD_HASHES").is_some() { return Err("proposal probe requires all 54 original native rows; unset DRE_DIAG_RECORD_HASHES".into()); }
        let expected = std::env::var("DRE_DIAG_WEIGHTS_SHA256").ok();
        let baseline_expected = std::env::var("DRE_DIAG_BASELINE_WEIGHTS_SHA256").ok();
        let reference_path = std::env::var_os("DRE_DIAG_PROPOSAL_TRACE_REFERENCE").map(PathBuf::from);
        let (loader,per_shard,source) = gold_pair_trace_cohort_input(baseline.as_deref().unwrap_or(weights.as_path()))?;
        std::fs::create_dir_all(report.parent().ok_or("report has no parent")?).map_err(|error| error.to_string())?;
        let mut out = OpenOptions::new().write(true).create_new(true).open(&report).map_err(|error| error.to_string())?;
        let started = Instant::now();
        log(&mut out,json!({"kind":"gold_mention_proposals_begin","report_schema_version":1,"weights":weights,"baseline_weights":baseline,
            "trace_reference":reference_path,"policy":"additional encoder + H2 observation only; no primary-flow changes, gold-conditioned model calls, threshold tuning or training-state writes"}))?;
        let result = (|| {
            let reference = reference_path.as_deref().map(read_proposal_reference).transpose()?;
            if let Some(path) = reference_path.as_deref() {
                log(&mut out,json!({"kind":"gold_mention_proposals_reference","path":path,
                    "sha256":crate::train::checkpoint_bundle::checksum(path).map_err(|error| error.to_string())?}))?;
            }
            let mut fingerprint = None;
            let mut summaries = Vec::with_capacity(if baseline.is_some(){2}else{1});
            if let Some(baseline) = baseline.as_deref() {
                let (identity,summary) = proposal_checkpoint("baseline",baseline,baseline_expected.as_deref(),&loader,per_shard,&source,None,reference.as_ref(),&mut out)?;
                fingerprint = Some(identity);
                summaries.push(summary);
            }
            let (_,summary) = proposal_checkpoint("current",&weights,expected.as_deref(),&loader,per_shard,&source,fingerprint.as_ref(),reference.as_ref(),&mut out)?;
            summaries.push(summary);
            log(&mut out,json!({"kind":"gold_mention_proposals_complete","checkpoints":summaries,"wall_seconds":started.elapsed().as_secs_f64()}))
        })();
        if let Err(error) = &result { log(&mut out,json!({"kind":"gold_mention_proposals_failed","error":error,"wall_seconds":started.elapsed().as_secs_f64()}))?; }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture(offsets: &[(usize,usize)], text: &str, width: usize) -> (SourcePointerContext,Vec<MentionSpan>,MentionReadouts) {
        let device = Device::ndarray();
        let layout = DocumentLayout::one_document_per_row(&[offsets.len()],offsets.len());
        let plan = SlotPlan::queries(&layout,&[vec![1]]).unwrap();
        let documents = [SourcePointerDocument {row:0,document:0,first_token:0,text,token_offsets:offsets}];
        let context = SourcePointerContext::new(&plan,Tensor::zeros([1,offsets.len(),1],&device),&documents,Tensor::zeros([1],&device)).unwrap();
        let spans = dre_relations::mention_head::enumerate_mention_spans(&layout,width);
        let classes = context.byte_classes;
        let readouts = MentionReadouts {logits:vec![0.0;spans.len()],starts:vec![0.0;spans.len()*classes],ends:vec![0.0;spans.len()*classes],classes,
            interval_rows:(0..spans.len()).map(|index| (index,index)).collect()};
        (context,spans,readouts)
    }
    #[test]
    fn proposal_probe_byte_ranks_use_decoder_ties_and_f32_joint_addition_cpu() {
        let (context,spans,mut scores) = fixture(&[(0,2)],"ab",1);
        let empty = BTreeSet::new();
        let first = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,0,1).unwrap();
        let second = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,0,2).unwrap();
        let third = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,1,2).unwrap();
        assert_eq!((first.best_byte_alternative_rank,second.best_byte_alternative_rank,third.best_byte_alternative_rank),(Some(1),Some(2),Some(3)));
        assert_eq!(first.cause,"document_topk");
        assert_eq!(second.cause,"byte_alternatives_pruned");
        scores.logits[0] = 100_000_000.0;
        scores.starts[0] = -2.0;
        scores.starts[1] = -1.0;
        let rounded = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,0,1).unwrap();
        assert_eq!(rounded.best_byte_alternative_rank,Some(1),"joint-score f32 rounding creates a decoder raw-offset tie, not a byte-only rank");
        let span = spans[0];
        let left = ScoredMention {span,raw_start:0,raw_end:2,start_byte:0,end_byte:2,score:0.0};
        let right = ScoredMention {span:MentionSpan {token_end:2,..span},..left.clone()};
        assert!(compare_probe_mentions(&left,&right).is_lt(),"same raw offsets tie by physical token representation");
    }
    #[test]
    fn proposal_probe_matches_decoder_at_joint_score_cutoff_cpu() {
        let (context,spans,mut scores)=fixture(&[(0,1)],"x",1);
        scores.logits[0]=2.0;
        scores.starts[0]=-1.5;
        scores.ends[1]=-0.50000006;
        let device=context.h_final.device();
        let output=MentionOutput {
            spans:spans.clone(),
            logits:Tensor::from_data(TensorData::new(scores.logits.clone(),[1]),&device),
            start_byte_log_probs:Tensor::from_data(TensorData::new(scores.starts.clone(),[1,scores.classes]),&device),
            end_byte_log_probs:Tensor::from_data(TensorData::new(scores.ends.clone(),[1,scores.classes]),&device),
        };
        let head=dre_relations::mention_head::MentionHeadConfig::new(1)
            .with_source_hidden(2).with_scorer_width(1).with_width_embedding(1)
            .with_heads(1).with_head_dim(2).with_feedforward_hidden(1)
            .with_byte_alternatives(1).with_score_threshold(0.0).init(&device);
        let layout=dre_core::BatchLayout::new(DocumentLayout::one_document_per_row(&[1],1),&device);
        assert!(head.decode(&output,&context,&layout).unwrap().is_empty());
        let observed=probe_gold_alias(&context,&spans,&scores,&BTreeSet::new(),1,0.0,0,1).unwrap();
        assert!(observed.best_joint_score.unwrap()<0.0);
        assert_eq!(observed.cause,"score_cutoff");
    }
    #[test]
    fn proposal_probe_separates_byte_pruning_score_cutoff_and_topk_cpu() {
        let (context,spans,mut scores) = fixture(&[(0,2)],"ab",1);
        let empty = BTreeSet::new();
        scores.logits[0] = 3.0;
        scores.starts = vec![0.0,-2.0,-3.0];
        scores.ends = vec![-3.0,-2.0,0.0];
        let pruned = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,1,2).unwrap();
        assert_eq!(pruned.best_joint_score,Some(1.0));
        assert_eq!(pruned.cause,"byte_alternatives_pruned","above-cutoff joint score cannot rescue a byte-pruned alternative");
        scores.logits[0] = -1.0;
        let below = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,0,2).unwrap();
        assert_eq!(below.cause,"score_cutoff");
        scores.logits[0] = 0.0;
        let equal = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,0,2).unwrap();
        assert_eq!(equal.cause,"document_topk","saved threshold is inclusive");
        let actual = BTreeSet::from([(0,2)]);
        let selected = probe_gold_alias(&context,&spans,&scores,&actual,1,0.0,0,2).unwrap();
        assert_eq!(selected.cause,"actual_head_proposal");
        let invalid = probe_gold_alias(&context,&spans,&scores,&empty,1,0.0,2,3).unwrap();
        assert_eq!(invalid.cause,"no_legal_geometry_within_saved_W");
    }
    #[test]
    fn proposal_probe_alias_rescue_and_duplicate_interval_representations_cpu() {
        let (context,spans,scores) = fixture(&[(0,2),(0,2)],"ab",1);
        let actual = BTreeSet::from([(0,1),(0,2)]);
        let emitted = probe_gold_alias(&context,&spans,&scores,&actual,2,0.0,0,2).unwrap();
        assert_eq!(emitted.representations.len(),2);
        assert_eq!(emitted.cause,"actual_head_proposal");
        let pruned = probe_gold_alias(&context,&spans,&scores,&actual,2,0.0,1,2).unwrap();
        assert_eq!(pruned.cause,"byte_alternatives_pruned");
        let mut entity = pruned.evidence;
        entity.merge(emitted.evidence);
        assert_eq!(entity.cause(),"actual_head_proposal");
        let mut counts = ProposalCounts::default();
        counts.add(entity,&[pruned,emitted]);
        assert_eq!(counts.entities,1);
        assert_eq!(counts.aliases,2);
        assert_eq!(counts.alias_rescued_entities,1);
        assert_eq!(counts.entity_causes["actual_head_proposal"],1);
        let candidates: Vec<_> = spans.iter().map(|&span| ScoredMention {span,raw_start:0,raw_end:2,start_byte:0,end_byte:2,score:0.0}).collect();
        let layout = DocumentLayout::one_document_per_row(&[2],2);
        let selected = dre_relations::mention_head::select_top_mentions(candidates,&layout,1.0,0.0);
        assert_eq!(selected.len(),1,"public decoder selection deduplicates identical raw aliases across token intervals");
        assert_eq!(selected[0].span,spans[0]);
    }
}
