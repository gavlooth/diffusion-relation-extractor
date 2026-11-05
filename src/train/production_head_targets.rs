//! Source-rated labels for jointly trained output heads. Exact aliases are never normalized or guessed.
use crate::{RelationExtractorConfig,data::Record};
use std::collections::{BTreeMap,BTreeSet};

pub(super) type RawSpan=(usize,usize);

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) enum EntityIdentity {Missing,BoundaryError,Ambiguous,Known(usize)}
impl EntityIdentity {
    pub(super) fn known(self)->Option<usize> {match self {Self::Known(entity)=>Some(entity),Self::Missing|Self::BoundaryError|Self::Ambiguous=>None}}
}

pub(super) fn entity_identity(record:&Record,mentions:impl Clone+Iterator<Item=RawSpan>)->EntityIdentity {
    let matches=crate::eval::modes::exact_entity_matches(record,mentions.clone());
    match matches.as_slice() {
        [] if mentions.clone().any(|(start,end)|start<end&&boundary_error_mentions(record).any(|(a,b)|
            start<b&&end>a&&(start<a||end>b)))=>EntityIdentity::BoundaryError,
        []=>EntityIdentity::Missing,[entity]=>EntityIdentity::Known(*entity),_=>EntityIdentity::Ambiguous,
    }
}

/// Exact mentions of any entity take precedence over these partial-source overlap negatives.
pub(super) fn boundary_error_mentions(record:&Record)->impl Iterator<Item=RawSpan>+'_ {
    let partial=matches!(record.source.as_str(),"sredfm"|"redfm"|"klue"|"webred");
    record.entities.iter().enumerate().filter(move |(entity,_)|partial&&record.relations.iter().any(|relation|
        relation.label!="NO_RELATION"&&(relation.subject==*entity||relation.object==*entity)))
        .flat_map(|(_,entity)|entity.mentions.iter().map(|mention|(mention.start,mention.end)))
}

/// Linker equivalence is separate from relation annotation indices and rated pairs.
/// REDFM/SREDFM release one entity entry per mention, with Wikidata identity in `source_id`.
/// The other converters supply local clusters/roles and no canonical entity IDs.
pub(super) fn linker_identities(record:&Record)->Vec<usize>{
    let mut canonical=BTreeMap::new();
    record.entities.iter().enumerate().map(|(index,entity)|{
        let id=matches!(record.source.as_str(),"redfm"|"sredfm")
            .then(||entity.source_id.as_deref().and_then(wikidata_entity)).flatten();
        id.map_or(index,|id|*canonical.entry(id).or_insert(index))
    }).collect()
}

fn wikidata_entity(id:&str)->Option<&str>{
    let id=id.strip_prefix("http://www.wikidata.org/entity/")
        .or_else(||id.strip_prefix("https://www.wikidata.org/entity/")).unwrap_or(id);
    let number=id.strip_prefix('Q')?;
    (number.as_bytes().first().is_some_and(|digit|matches!(digit,b'1'..=b'9'))
        &&number.bytes().all(|digit|digit.is_ascii_digit())).then_some(id)
}

#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord)]
pub(super) struct GoldTriple {pub subject:usize,pub object:usize,pub label:usize}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(super) struct FactTarget {
    pub value:Option<bool>,pub gold:Option<GoldTriple>,
}

pub(super) fn fact_target(record:&Record,config:&RelationExtractorConfig,output_schema:&str,label:usize,
    subject:Option<RawSpan>,object:Option<RawSpan>,omitted:Option<&BTreeSet<GoldTriple>>)->FactTarget {
    fact_target_for_identities(record,config,output_schema,label,
        entity_identity(record,subject.into_iter()),entity_identity(record,object.into_iter()),omitted)
}

/// Supplied identity is training-side metadata; predicted identities still require exact unambiguous aliases.
pub(super) fn fact_target_for_identities(record:&Record,config:&RelationExtractorConfig,output_schema:&str,label:usize,
    subject:EntityIdentity,object:EntityIdentity,omitted:Option<&BTreeSet<GoldTriple>>)->FactTarget {
    if !crate::schema_domain::relation_target(config,output_schema,label)
        .expect("Fact supervision requires the example's declared output schema") {
        return FactTarget {value:None,gold:None};
    }
    let mut result=FactTarget {value:None,gold:None};
    if subject==EntityIdentity::BoundaryError||object==EntityIdentity::BoundaryError {
        return FactTarget {value:Some(false),gold:None};
    }
    if subject==EntityIdentity::Ambiguous||object==EntityIdentity::Ambiguous {return result;}
    if let (EntityIdentity::Known(subject),EntityIdentity::Known(object))=(subject,object) {
        let selected=GoldTriple {subject,object,label};
        if omitted.is_some_and(|targets|targets.contains(&selected)) {return result;}
        let omitted_pair=omitted.is_some_and(|targets|targets.iter().any(|target|target.subject==subject&&target.object==object));
        if omitted_pair&&!record.relations.iter().any(|relation|relation.subject==subject&&relation.object==object
            &&!omitted.is_some_and(|targets|targets.iter().any(|target|target.subject==subject&&target.object==object
                &&crate::schema_domain::native_label(config,output_schema,target.label)
                    .expect("validated native supervision mapping")==relation.label))) {return result;}
        let native=crate::schema_domain::native_label(config,output_schema,label)
            .expect("validated native supervision mapping");
        result.value=record.relation_judgement(subject,object,native);
        if result.value==Some(true) {result.gold=Some(selected);}
    } else if record.source=="redocred" {
        // Only an exhaustive source can establish that an unmatched decoded output is not a gold fact.
        result.value=Some(false);
    }
    result
}


#[cfg(test)]
mod tests {
    use super::*;
    fn duplicate(left:FactTarget,right:FactTarget)->Option<bool> {
        let identity=|target:FactTarget|target.gold.map(|gold|dre_relations::duplicate_fact::GoldTriple {
            document:0,subject:gold.subject,object:gold.object,relation:gold.label,
        });
        let targets=dre_relations::duplicate_fact::duplicate_targets(&[identity(left),identity(right)],&[(0,1)]);
        (targets.weights[0]>0.0).then_some(targets.labels[0]==1.0)
    }
    fn fixture()->(Record,RelationExtractorConfig) {
        let (example,mut config)=super::super::exp004_tests::example();
        config.ontology.labels.push("redocred:other".into());
        super::super::exp004_tests::refresh_schemas(&mut config);
        (example.record,config)
    }
    fn fact(record:&Record,config:&RelationExtractorConfig,label:usize)->FactTarget {
        fact_target(record,config,"redocred",label,Some((1,4)),Some((14,18)),None)
    }

    fn boundary_fixture(source:&str)->(Record,RelationExtractorConfig) {
        let (mut record,mut config)=fixture();record.source=source.into();
        config.ontology.labels[1]=format!("{source}:r");config.ontology.labels[2]=format!("{source}:other");
        record.relations[0].label=config.ontology.labels[1].clone();
        record.relations[0].metadata=serde_json::json!({"candidate_label":config.ontology.labels[1]});
        super::super::exp004_tests::refresh_schemas(&mut config);
        (record,config)
    }

    #[test]
    fn partial_sources_reject_containing_and_crossing_mentions_cpu() {
        for source in ["sredfm","redfm","klue","webred"] {
            let (record,config)=boundary_fixture(source);
            let omitted=BTreeSet::from([GoldTriple{subject:0,object:1,label:1}]);
            for span in [(0,5),(0,4),(1,5),(0,2),(3,5)] {for label in [1,2] {
                let expected=FactTarget{value:Some(false),gold:None};
                assert_eq!(entity_identity(&record,std::iter::once(span)),EntityIdentity::BoundaryError);
                assert_eq!(fact_target(&record,&config,source,label,Some(span),Some((14,18)),None),expected,"{source} {span:?}");
                assert_eq!(fact_target(&record,&config,source,label,Some((14,18)),Some(span),None),expected,"{source} object {span:?}");
                assert_eq!(fact_target(&record,&config,source,label,Some(span),Some((14,18)),Some(&omitted)),expected);
                assert_eq!(fact_target_for_identities(&record,&config,source,label,
                    entity_identity(&record,std::iter::once(span)),EntityIdentity::Known(1),None),expected);
            }}
            assert_eq!(EntityIdentity::BoundaryError.known(),None);
        }
    }

    #[test]
    fn partial_sources_keep_nested_disjoint_and_unrelated_mentions_unknown_cpu() {
        for source in ["sredfm","redfm","klue","webred"] {
            let (mut record,config)=boundary_fixture(source);
            for span in [(2,3),(1,3),(2,4),(0,1),(4,5),(19,24),(20,24),(0,0),(2,2)] {
                for label in [1,2] {
                    assert_eq!(fact_target(&record,&config,source,label,Some(span),Some((14,18)),None),
                        FactTarget{value:None,gold:None},"{source} {span:?}");
                }
            }
            record.relations[0].label="NO_RELATION".into();
            assert_eq!(fact_target(&record,&config,source,1,Some((0,5)),Some((14,18)),None).value,None,
                "negative-only annotations do not identify positive-relation mentions");
        }
    }

    #[test]
    fn partial_sources_preserve_exact_alias_ratings_and_ambiguity_cpu() {
        for source in ["sredfm","redfm","klue","webred"] {
            let (mut record,config)=boundary_fixture(source);
            assert_eq!(fact_target(&record,&config,source,1,Some((1,4)),Some((14,18)),None),
                FactTarget{value:Some(true),gold:Some(GoldTriple{subject:0,object:1,label:1})});
            assert_eq!(fact_target(&record,&config,source,2,Some((1,4)),Some((14,18)),None).value,
                (source=="klue").then_some(false));
            let mut alias=record.entities[2].mentions[0].clone();alias.start=0;alias.end=5;alias.text="Alice".into();
            record.entities[2].mentions.push(alias);
            assert_eq!(entity_identity(&record,std::iter::once((0,5))),EntityIdentity::Known(2));
            assert_eq!(fact_target(&record,&config,source,1,Some((0,5)),Some((14,18)),None).value,None,
                "an exact mention of an unrelated entity takes precedence over overlap");
            let mut duplicate=record.entities[2].clone();duplicate.id=record.entities.len();record.entities.push(duplicate);
            assert_eq!(fact_target(&record,&config,source,1,Some((0,5)),Some((14,18)),None).value,None,
                "ambiguous exact mentions remain unknown");
            let mut duplicate=record.entities[1].clone();duplicate.id=record.entities.len();record.entities.push(duplicate);
            assert_eq!(fact_target(&record,&config,source,1,Some((0,2)),Some((14,18)),None),
                FactTarget{value:Some(false),gold:None},"one wrong endpoint suffices even if the other is ambiguous");
        }
    }

    #[test]
    fn redocred_unmatched_mentions_keep_exhaustive_targets_cpu() {
        let (mut record,config)=fixture();
        for span in [Some((0,5)),Some((0,2)),Some((2,3)),Some((0,1)),Some((19,24)),None] {for label in [1,2] {
            assert_eq!(fact_target(&record,&config,"redocred",label,span,Some((14,18)),None),
                FactTarget{value:Some(false),gold:None});
        }}
        let mut duplicate=record.entities[1].clone();duplicate.id=record.entities.len();record.entities.push(duplicate);
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((0,5)),Some((14,18)),None).value,None,
            "exhaustive sources still keep an ambiguous endpoint unknown");
    }

    #[test]
    fn linker_canonical_ids_are_source_specific_and_do_not_change_annotation_identities_cpu(){
        let (mut record,_)=fixture();
        for source in ["redfm","sredfm","webred","klue","redocred"]{
            record.source=source.into();
            for language in ["ar","en","ja"]{
                record.language=language.into();
                record.entities[0].source_id=Some("Q37156".into());
                record.entities[1].source_id=Some("http://www.wikidata.org/entity/Q37156".into());
                record.entities[2].source_id=Some("https://www.wikidata.org/entity/Q37156".into());
                assert_eq!(linker_identities(&record),if matches!(source,"redfm"|"sredfm"){vec![0,0,0]}else{vec![0,1,2]});
                assert_eq!(entity_identity(&record,std::iter::once((1,4))),EntityIdentity::Known(0));
                assert_eq!(entity_identity(&record,std::iter::once((14,18))),EntityIdentity::Known(1));
            }
        }
        record.source="redfm".into();
        for id in [None,Some(""),Some("unknown"),Some("Q0"),Some("Q01"),Some("Q12x"),Some(" Q12"),
            Some("1981-08-12T00:00:00Z^^http://www.w3.org/2001/XMLSchema#dateTime")]{
            for entity in &mut record.entities{entity.source_id=id.map(str::to_owned);}
            assert_eq!(linker_identities(&record),vec![0,1,2],"{id:?} is not a canonical entity ID");
        }
        for entity in &mut record.entities{entity.source_id=Some("Q37156".into());}
        let mut alias=record.entities[0].clone();alias.id=3;record.entities.push(alias);
        assert_eq!(entity_identity(&record,std::iter::once((1,4))),EntityIdentity::Ambiguous,
            "canonical equivalence never resolves ambiguous relation endpoints");
    }

    fn webred_fixture(positive_votes:usize)->(Record,RelationExtractorConfig) {
        let (_,mut config)=fixture();
        config.ontology.labels=vec!["NO_RELATION".into(),"webred:P1".into(),"webred:P2".into()];
        super::super::exp004_tests::refresh_schemas(&mut config);
        let record=crate::data::convert(&serde_json::json!({
            "id":"tiny","sentence":"ASUBJ{lic}e founded OBJ{Acme}. Bob.","relation_id":"P1",
            "num_pos_raters":positive_votes,"num_raters":3,
        }),"webred","en","train",&Default::default()).unwrap();
        (record,config)
    }

    #[test]
    fn webred_fact_targets_judge_only_the_converted_candidate_cpu() {
        for votes in [0,1,2,3] {
            let (record,config)=webred_fixture(votes);
            let target=|label|fact_target(&record,&config,"webred",label,Some((1,4)),Some((14,18)),None);
            assert_eq!(record.relations[0].metadata["candidate_label"],"webred:P1");
            assert_eq!(target(1).value,Some(votes>=2));
            assert_eq!(target(1).gold.is_some(),votes>=2);
            assert_eq!(target(2).value,None,"another possibly true label was never rated");
            assert_eq!(target(2).gold,None);
            assert_eq!(fact_target(&record,&config,"webred",1,Some((14,18)),Some((1,4)),None).value,None);
        }
    }

    #[test]
    fn partial_source_colabels_stay_unknown_and_omitted_gold_never_creates_negatives_cpu() {
        for source in ["webred","redfm","sredfm","klue","redocred"] {
            let (mut record,mut config)=webred_fixture(3);
            record.source=source.into();
            config.ontology.labels[1]=format!("{source}:P1");
            config.ontology.labels[2]=format!("{source}:P2");
            super::super::exp004_tests::refresh_schemas(&mut config);
            record.relations[0].label=config.ontology.labels[1].clone();
            let target=|record:&Record,label,omitted:Option<&BTreeSet<GoldTriple>>|
                fact_target(record,&config,source,label,Some((1,4)),Some((14,18)),omitted);
            assert_eq!(target(&record,1,None).value,Some(true));
            assert_eq!(target(&record,2,None).value,
                matches!(source,"klue"|"redocred").then_some(false),"{source}");
            let omitted=BTreeSet::from([GoldTriple{subject:0,object:1,label:1}]);
            assert_eq!(target(&record,1,Some(&omitted)).value,None,"{source}");
            assert_eq!(target(&record,2,Some(&omitted)).value,None,"{source}");
            if matches!(source,"redfm"|"sredfm"|"redocred") {
                let mut other=record.relations[0].clone();other.label=config.ontology.labels[2].clone();
                record.relations.push(other);
                assert_eq!(target(&record,2,Some(&omitted)).value,Some(true),"{source}");
            }
        }
    }

    #[test]
    fn exp004_fact_targets_respect_exact_aliases_rated_pairs_and_exhaustive_absence_cpu() {
        let (mut record,config)=fixture();
        record.source="klue".into();
        assert_eq!(fact(&record,&config,1).value,Some(true));
        assert_eq!(fact(&record,&config,2).value,Some(false),"wrong relation on a rated pair is known");
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((14,18)),Some((1,4)),None).value,None,"unrated reverse is unknown");
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((0,5)),Some((14,18)),None).value,Some(false),"wrong mention edges are known false on partial sources");
        assert_eq!(fact_target(&record,&config,"redocred",1,None,Some((14,18)),None).value,None);
        let mut explicit=record.relations[0].clone();explicit.subject=1;explicit.object=0;explicit.label="NO_RELATION".into();
        record.relations.push(explicit);
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((14,18)),Some((1,4)),None).value,Some(false));
        record.source="redocred".into();
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((20,23)),Some((14,18)),None).value,Some(false));
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((0,5)),Some((14,18)),None).value,Some(false));
        assert_eq!(fact_target(&record,&config,"redocred",1,None,Some((14,18)),None).value,Some(false));
    }

    #[test]
    fn exp004_ambiguous_entity_aliases_never_create_fact_or_entity_negatives_cpu() {
        let (mut record,config)=fixture();
        let mut alias=record.entities[0].clone();alias.id=3;record.entities.push(alias);
        assert_eq!(entity_identity(&record,std::iter::once((1,4))),EntityIdentity::Ambiguous);
        assert_eq!(fact(&record,&config,1).value,None,"even an exhaustive source cannot disambiguate a shared mention");
        assert_eq!(fact(&record,&config,2).value,None);
        assert_eq!(EntityIdentity::Ambiguous.known(),None);
        assert_eq!(EntityIdentity::Missing.known(),None);
    }

    #[test]
    fn exp004_duplicate_targets_require_two_matched_gold_triples_and_entity_clusters_are_exact_cpu() {
        let (mut record,config)=fixture();
        let first=fact(&record,&config,1);assert_eq!(duplicate(first,first),Some(true));
        let mut other=record.relations[0].clone();other.object=2;record.relations.push(other);
        let different=fact_target(&record,&config,"redocred",1,Some((1,4)),Some((20,23)),None);
        assert_eq!(different.value,Some(true));assert_eq!(duplicate(first,different),Some(false));
        assert_eq!(duplicate(first,fact(&record,&config,2)),None,"known incorrect facts are not gold identities");
        let mut alias=record.entities[0].mentions[0].clone();alias.start=0;alias.end=5;alias.text="Alice".into();
        record.entities[0].mentions.push(alias);
        let lic=entity_identity(&record,std::iter::once((1,4)));
        let alice=entity_identity(&record,std::iter::once((0,5)));
        let acme=entity_identity(&record,std::iter::once((14,18)));
        use dre_relations::same_entity::{LinkBatch,LinkMention,LinkTarget,link_targets};
        let mentions=vec![
            LinkMention {row:0,document:0,token_start:0,token_end:1,byte_start:1,byte_end:4,text:"lic".into()},
            LinkMention {row:0,document:0,token_start:0,token_end:1,byte_start:0,byte_end:5,text:"Alice".into()},
            LinkMention {row:0,document:0,token_start:3,token_end:4,byte_start:14,byte_end:18,text:"Acme".into()},
        ];
        let batch=LinkBatch::with_pairs(mentions,vec![(0,1),(0,2)]).unwrap();
        assert_eq!(link_targets(&batch,&[lic.known(),alice.known(),acme.known()]),vec![LinkTarget::Same,LinkTarget::Different]);
    }

    #[test]
    fn exp004_identical_surface_at_distinct_annotated_offsets_keeps_distinct_cluster_identity_cpu() {
        let (mut record,config)=fixture();record.text="Bob met Bob.".into();record.entities.truncate(2);
        for (entity,start) in record.entities.iter_mut().zip([0,8]) {
            entity.mentions.truncate(1);entity.mentions[0].start=start;entity.mentions[0].end=start+3;entity.mentions[0].text="Bob".into();
        }
        assert_eq!(entity_identity(&record,std::iter::once((0,3))),EntityIdentity::Known(0));
        assert_eq!(entity_identity(&record,std::iter::once((8,11))),EntityIdentity::Known(1));
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((0,3)),Some((8,11)),None).value,Some(true));
    }

    #[test]
    fn exp004_overflow_gold_is_unknown_for_fact_and_duplicate_not_an_exhaustive_negative_cpu() {
        let (mut record,mut config)=fixture();
        let omitted=BTreeSet::from([GoldTriple {subject:0,object:1,label:1}]);
        let selected=fact_target(&record,&config,"redocred",1,Some((1,4)),Some((14,18)),Some(&omitted));
        assert_eq!(selected.value,None);assert_eq!(selected.gold,None);
        assert_eq!(duplicate(selected,fact(&record,&config,1)),None);
        assert_eq!(fact_target(&record,&config,"redocred",2,Some((1,4)),Some((14,18)),Some(&omitted)).value,None,
            "a rating belonging only to overflow gold cannot create a wrong-relation negative");
        let mut retained=record.relations[0].clone();retained.label=config.ontology.labels[2].clone();record.relations.push(retained);
        assert_eq!(fact_target(&record,&config,"redocred",2,Some((1,4)),Some((14,18)),Some(&omitted)).value,Some(true));
        config.ontology.labels.push("redocred:third".into());
        super::super::exp004_tests::refresh_schemas(&mut config);
        assert_eq!(fact_target(&record,&config,"redocred",3,Some((1,4)),Some((14,18)),Some(&omitted)).value,Some(false),
            "a separately retained rating still establishes a known wrong relation");
        assert_eq!(entity_identity(&record,std::iter::once((1,4))).known(),Some(0),"entity identity is independent of fact overflow");
    }

    #[test]
    fn wrong_schema_fact_candidates_are_not_negative_supervision() {
        let (mut record,mut config)=fixture();record.source="klue".into();
        config.ontology.labels.push("sredfm:other".into());
        super::super::exp004_tests::refresh_schemas(&mut config);
        let foreign=config.ontology.labels.len()-1;
        assert_eq!(fact_target(&record,&config,"redocred",foreign,Some((1,4)),Some((14,18)),None).value,None);
        assert_eq!(fact_target(&record,&config,"redocred",foreign,Some((0,5)),Some((14,18)),None).value,None);
        assert_eq!(fact_target(&record,&config,"redocred",1,Some((1,4)),Some((14,18)),None).value,Some(true));
    }
}
