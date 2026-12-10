use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use dre_text::ByteSpan;
use serde::{Deserialize, Serialize};
use crate::RelationExtractorConfig;
use crate::train::production_data::ProductionExample;
use super::head_targets::fact_target;

type Result<T, E = String> = std::result::Result<T, E>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckedTrainingNegativeInput {
    pub path: PathBuf,
    pub sha256: String,
}
impl CheckedTrainingNegativeInput {
    pub(crate) fn validate(&self) -> Result<()> {
        if !self.path.is_absolute() || !is_sha256(&self.sha256) {
            return Err("checked training negatives require an absolute path and SHA256".into());
        }
        Ok(())
    }
}
fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    version: u32,
    kind: String,
    source_model_sha256: String,
    input_records_sha256: String,
    selection_sha256: String,
    verdicts_sha256: String,
    documents: Vec<Document>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Document {
    source: String,
    language: String,
    id: String,
    record_sha256: String,
    split: String,
    negative_assertions: Vec<Assertion>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Assertion {
    candidate_id: String,
    subject_span_bytes: [usize; 2],
    predicate_id: String,
    object_span_bytes: [usize; 2],
    subject_text: String,
    object_text: String,
}
struct IndexedAssertion {
    assertion: Assertion,
    label: usize,
}
enum Tuples {
    Pending(Vec<IndexedAssertion>),
    Ready(Arc<[[usize; 5]]>),
}
struct CheckedDocument {
    record_sha256: String,
    tuples: Tuples,
}
pub(crate) struct CheckedTrainingNegatives {
    documents: BTreeMap<String, BTreeMap<String, BTreeMap<String, CheckedDocument>>>,
    pub(crate) assertions: usize,
}
impl CheckedTrainingNegatives {
    pub(crate) fn load(input: &CheckedTrainingNegativeInput, config: &RelationExtractorConfig) -> Result<Self> {
        input.validate()?;
        let bytes = std::fs::read(&input.path).map_err(|error| format!("{}: {error}", input.path.display()))?;
        if dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes)) != input.sha256 {
            return Err("checked training negative file SHA256 differs from the recorded input".into());
        }
        let input: Input = serde_json::from_slice(&bytes).map_err(|error| format!("checked training negatives: {error}"))?;
        if input.version != 1 || input.kind != "checked_training_negatives"
            || [&input.source_model_sha256, &input.input_records_sha256, &input.selection_sha256, &input.verdicts_sha256]
                .into_iter().any(|value| !is_sha256(value)) {
            return Err("invalid checked training negative format or provenance".into());
        }
        let labels = crate::schema_domain::native_label_indices(&config.ontology)?;
        let mut documents: BTreeMap<String, BTreeMap<String, BTreeMap<String, CheckedDocument>>> = BTreeMap::new();
        let mut ids = BTreeSet::new();
        let mut assertions = 0;
        for document in input.documents {
            if document.split != "train" || !matches!(document.source.as_str(), "redfm" | "sredfm")
                || document.language.is_empty() || document.id.is_empty() || !is_sha256(&document.record_sha256) {
                return Err("checked negatives require identified REDFM/SREDFM training records".into());
            }
            let mut seen = BTreeSet::new();
            let mut indexed = Vec::with_capacity(document.negative_assertions.len());
            for assertion in document.negative_assertions {
                let label = *labels.get(&assertion.predicate_id).ok_or_else(|| format!("unknown checked predicate {}", assertion.predicate_id))?;
                if label == config.no_relation_label() || !assertion.predicate_id.strip_prefix(document.source.as_str()).is_some_and(|rest|rest.starts_with(':'))
                    || !is_sha256(&assertion.candidate_id) || !ids.insert(assertion.candidate_id.clone()) {
                    return Err("invalid or repeated checked negative assertion".into());
                }
                if !seen.insert((assertion.subject_span_bytes, label, assertion.object_span_bytes)) {
                    return Err("duplicate exact checked negative assertion".into());
                }
                indexed.push(IndexedAssertion { assertion, label });
                assertions += 1;
            }
            let old = documents.entry(document.source).or_default().entry(document.language).or_default()
                .insert(document.id, CheckedDocument { record_sha256: document.record_sha256, tuples: Tuples::Pending(indexed) });
            if old.is_some() { return Err("duplicate checked training document".into()); }
        }
        if assertions == 0 { return Err("checked training negative input has no assertions".into()); }
        Ok(Self { documents, assertions })
    }

    pub(crate) fn attach(&mut self, example: &mut ProductionExample, config: &RelationExtractorConfig) -> Result<()> {
        example.checked_negatives = None;
        let Some(document) = self.documents.get_mut(example.record.source.as_str())
            .and_then(|languages| languages.get_mut(example.record.language.as_str()))
            .and_then(|records| records.get_mut(example.record.id.as_str())) else { return Ok(()); };
        if example.record.split != "train" || example.record.sha256() != document.record_sha256 {
            return Err(format!("checked negative record identity differs for {}", example.record.id));
        }
        if let Tuples::Pending(assertions) = &document.tuples {
            if assertions.is_empty() { return Ok(()); }
            let mut tuples = Vec::with_capacity(assertions.len());
            for indexed in assertions {
                let assertion = &indexed.assertion;
                let subject = checked_span(example, assertion.subject_span_bytes, &assertion.subject_text)?;
                let object = checked_span(example, assertion.object_span_bytes, &assertion.object_text)?;
                if fact_target(&example.record, config, &example.output_schema, indexed.label,
                    Some((subject.start(), subject.end())), Some((object.start(), object.end())), None).value.is_some() {
                    return Err("checked negative is not an unknown source assertion".into());
                }
                let positive = example.gold.iter().filter(|gold| gold.label == indexed.label).any(|gold| {
                    example.record.entities[gold.subject].mentions.iter().any(|mention| mention.start == subject.start() && mention.end == subject.end())
                        && example.record.entities[gold.object].mentions.iter().any(|mention| mention.start == object.start() && mention.end == object.end())
                });
                if positive { return Err("checked negative contradicts a source positive".into()); }
                tuples.push([subject.start(), subject.end(), object.start(), object.end(), indexed.label]);
            }
            document.tuples = Tuples::Ready(tuples.into());
        }
        if let Tuples::Ready(tuples) = &document.tuples {
            if let Some(facts)=&example.trusted_facts {
                for &[subject_start,subject_end,object_start,object_end,label] in tuples.iter() {
                    let conflicts=facts.iter().filter(|fact|fact[2]==label).any(|fact| {
                        example.record.entities[fact[0]].mentions.iter().any(|mention|mention.start==subject_start&&mention.end==subject_end)
                            &&example.record.entities[fact[1]].mentions.iter().any(|mention|mention.start==object_start&&mention.end==object_end)
                    });
                    if conflicts {return Err("checked negative contradicts the trusted native fact inventory".into());}
                }
            }
            example.checked_negatives = Some(Arc::clone(tuples));
        }
        Ok(())
    }
}
fn checked_span(example: &ProductionExample, [start, end]: [usize; 2], expected: &str) -> Result<ByteSpan> {
    let text = &example.record.text;
    if start >= end || text.get(start..end) != Some(expected) {
        return Err("checked negative source-byte span or surface differs from the training text".into());
    }
    ByteSpan::new(start, end).map_err(|error| error.to_string())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

    pub(crate) fn partial_example() -> (ProductionExample, RelationExtractorConfig) {
        let (original, mut config) = super::super::exp004_tests::example();
        config.ontology = crate::OntologyConfig::from_native_labels(
            ["NO_RELATION", "redfm:country", "redfm:instance of"].into_iter().map(str::to_owned).collect()).unwrap();
        (config.output_schemas, config.default_output_schema) = crate::schema_domain::schemas_for_ontology(&config.ontology).unwrap();
        let mut record = original.record;
        record.source = "redfm".into();
        record.relations[0].label = "redfm:country".into();
        let (_, tokenizer) = crate::TokenizerFiles::read(&crate::fixture_tokenizer_config()).unwrap();
        let labels = crate::schema_domain::native_label_indices(&config.ontology).unwrap();
        let example = crate::train::production_data::prepare_example(record, &tokenizer, &labels, 4096).unwrap().unwrap();
        (example, config)
    }
    pub(crate) struct FixtureFile(pub CheckedTrainingNegativeInput);
    impl Drop for FixtureFile {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0.path); }
    }
    pub(crate) fn body(example: &ProductionExample) -> Value {
        json!({"version":1,"kind":"checked_training_negatives",
            "source_model_sha256":"1".repeat(64),"input_records_sha256":"2".repeat(64),
            "selection_sha256":"3".repeat(64),"verdicts_sha256":"4".repeat(64),
            "documents":[{"source":example.record.source,"language":example.record.language,
                "id":example.record.id,"record_sha256":example.record.sha256(),"split":"train",
                "negative_assertions":[{"candidate_id":"5".repeat(64),
                    "subject_span_bytes":[1,4],"predicate_id":"redfm:instance of","object_span_bytes":[14,18],
                    "subject_text":"lic","object_text":"Acme"}]}]})
    }
    pub(crate) fn file(body: &Value) -> FixtureFile {
        let path = std::env::temp_dir().join(format!("dre-checked-negative-{}-{}.json",
            std::process::id(), NEXT_FILE.fetch_add(1, Ordering::Relaxed)));
        let bytes = serde_json::to_vec(body).unwrap();
        let sha256 = dre_text::source::sha256_hex(&dre_text::source::sha256(&bytes));
        std::fs::OpenOptions::new().write(true).create_new(true).open(&path)
            .and_then(|mut file| {use std::io::Write; file.write_all(&bytes)}).unwrap();
        FixtureFile(CheckedTrainingNegativeInput {path, sha256})
    }

    #[test]
    fn altered_annotation_bytes_cannot_resume_under_the_recorded_digest() {
        let (example, config) = partial_example();
        let fixture = file(&body(&example));
        assert!(CheckedTrainingNegatives::load(&fixture.0, &config).is_ok());
        let mut changed = body(&example);
        changed["documents"][0]["negative_assertions"][0]["predicate_id"] = json!("redfm:country");
        std::fs::write(&fixture.0.path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert!(CheckedTrainingNegatives::load(&fixture.0, &config).is_err());
    }

    #[test]
    fn heldout_records_and_repeated_assertions_are_rejected() {
        let (example, config) = partial_example();
        let mut heldout = body(&example);
        heldout["documents"][0]["split"] = json!("validation");
        assert!(CheckedTrainingNegatives::load(&file(&heldout).0, &config).is_err());
        let mut repeated = body(&example);
        let mut duplicate = repeated["documents"][0]["negative_assertions"][0].clone();
        duplicate["candidate_id"] = json!("6".repeat(64));
        repeated["documents"][0]["negative_assertions"].as_array_mut().unwrap().push(duplicate);
        assert!(CheckedTrainingNegatives::load(&file(&repeated).0, &config).is_err());
    }

    #[test]
    fn a_source_positive_never_becomes_a_checked_negative() {
        let (mut example, config) = partial_example();
        let original = example.record.clone();
        let mut positive = body(&example);
        positive["documents"][0]["negative_assertions"][0]["predicate_id"] = json!("redfm:country");
        let mut input = CheckedTrainingNegatives::load(&file(&positive).0, &config).unwrap();
        assert!(input.attach(&mut example, &config).is_err());
        assert!(example.checked_negatives.is_none());
        assert_eq!(example.record, original);
    }

    #[test]
    fn checked_labels_do_not_follow_an_identifier_to_changed_text() {
        let (mut example, config) = partial_example();
        let original = example.record.clone();
        let mut input = CheckedTrainingNegatives::load(&file(&body(&example)).0, &config).unwrap();
        input.attach(&mut example, &config).unwrap();
        assert_eq!(example.record, original);
        example.record.text.push('!');
        assert!(input.attach(&mut example, &config).is_err());
        assert!(example.checked_negatives.is_none());
    }

    #[test]
    fn a_surface_or_utf8_boundary_mismatch_is_not_repaired() {
        let (mut example, config) = partial_example();
        let mut wrong_surface = body(&example);
        wrong_surface["documents"][0]["negative_assertions"][0]["subject_text"] = json!("Alice");
        let mut input = CheckedTrainingNegatives::load(&file(&wrong_surface).0, &config).unwrap();
        assert!(input.attach(&mut example, &config).is_err());
        let emoji = example.record.text.len() + 1;
        example.record.text.push_str(" 🧪");
        let mut wrong_boundary = body(&example);
        wrong_boundary["documents"][0]["negative_assertions"][0]["subject_span_bytes"] = json!([emoji+1,emoji+2]);
        wrong_boundary["documents"][0]["negative_assertions"][0]["subject_text"] = json!("🧪");
        let mut input = CheckedTrainingNegatives::load(&file(&wrong_boundary).0, &config).unwrap();
        assert!(input.attach(&mut example, &config).is_err());
        assert!(example.checked_negatives.is_none());
    }

    #[test]
    fn trusted_audit_conflict_uses_exact_raw_aliases_including_cached_negatives() {
        let (mut example,config)=partial_example();
        let labels=crate::schema_domain::native_label_indices(&config.ontology).unwrap();
        let (subject,object)=(example.gold[0].subject,example.gold[0].object);
        let label=labels["redfm:instance of"];
        let mut partial=body(&example);
        let negative=&mut partial["documents"][0]["negative_assertions"][0];
        // The fixture's trusted mention is "lic" [1,4), not the whole token "Alice".
        negative["subject_span_bytes"]=json!([2,4]);
        negative["subject_text"]=json!("ic");
        let mut input=CheckedTrainingNegatives::load(&file(&partial).0,&config).unwrap();
        input.attach(&mut example,&config).unwrap();
        example.trusted_facts=Some(vec![[subject,object,label]]);
        input.attach(&mut example,&config).unwrap();
        assert!(example.checked_negatives.is_some(),"a false interior byte span is not the trusted whole-mention tuple");
        let (subject_span,object_span)=(&example.record.entities[subject].mentions[0],&example.record.entities[object].mentions[0]);
        let mut exact=partial;
        let assertion=&mut exact["documents"][0]["negative_assertions"][0];
        assertion["subject_span_bytes"]=json!([subject_span.start,subject_span.end]);assertion["subject_text"]=json!(subject_span.text);
        assertion["object_span_bytes"]=json!([object_span.start,object_span.end]);assertion["object_text"]=json!(object_span.text);
        let mut input=CheckedTrainingNegatives::load(&file(&exact).0,&config).unwrap();
        example.trusted_facts=None;input.attach(&mut example,&config).unwrap();
        example.trusted_facts=Some(vec![[subject,object,label]]);
        assert!(input.attach(&mut example,&config).unwrap_err().contains("trusted native fact inventory"));
        assert!(example.checked_negatives.is_none());
        let mut fresh=CheckedTrainingNegatives::load(&file(&exact).0,&config).unwrap();
        assert!(fresh.attach(&mut example,&config).is_err());
    }
}
