use diffusion_relation_extractor::data::{Record, convert, source_identity, tfrecord};
use serde_json::Value;
use std::collections::BTreeMap;

fn fixture()->Value {serde_json::from_str(include_str!("fixtures/relation_native.json")).unwrap()}
#[test]
fn real_native_records_round_trip_and_slice_exactly() {
    let fixture=fixture();let names:BTreeMap<String,String>=serde_json::from_value(fixture["relations"].clone()).unwrap();
    for item in fixture["records"].as_array().unwrap() {
        let record=convert(&item["native"],item["source"].as_str().unwrap(),item["language"].as_str().unwrap(),item["split"].as_str().unwrap(),&names).unwrap();
        let identity=source_identity(&item["native"],&record.source,&record.language,&record.split).unwrap();
        assert_eq!(identity["text"].as_str().unwrap(),record.text);
        record.validate().unwrap();
        if record.id=="Scimitar oryx" {assert!(record.relations.is_empty());} else {assert!(!record.relations.is_empty());}
        for entity in &record.entities {for mention in &entity.mentions {assert_eq!(record.text.get(mention.start..mention.end),Some(mention.text.as_str()));}}
        for relation in &record.relations {for evidence in &relation.evidence {assert_eq!(record.text.get(evidence.start..evidence.end),Some(evidence.text.as_str()));}}
        let restored:Record=serde_json::from_str(&serde_json::to_string(&record).unwrap()).unwrap();assert_eq!(record,restored);
        if record.source=="redfm" || record.source=="sredfm" {assert_eq!(record.text,item["native"]["text"].as_str().unwrap());}
        if record.source=="klue" {assert_eq!(record.text,item["native"]["sentence"].as_str().unwrap());assert_eq!(record.entities[0].mentions[0].text,"A");assert_eq!(record.entities[1].mentions[0].text,"30");}
        if record.source=="webred" {assert_eq!(record.entities[1].mentions.len(),2);}
        if record.id=="Song of Freedom" {
            assert!(record.entities.iter().flat_map(|e|&e.mentions).any(|m|m.annotation_surfaceform.as_deref()==Some("Convention People's Party")));
        }
    }
}
#[test]
fn offsets_are_rejected_not_relocated() {
    let fixture=fixture();let item=&fixture["records"][0];let mut native=item["native"].clone();native["entities"][0]["boundaries"][0]=Value::from(1);
    assert!(convert(&native,"redfm","ar","validation",&BTreeMap::new()).is_err());
    let mut record=convert(&item["native"],"redfm","ar","validation",&BTreeMap::new()).unwrap();record.entities[0].mentions[0].start+=1;assert!(record.validate().is_err());
}
#[test]
fn real_webred_frames_and_marker_removal() {
    let bytes=include_bytes!("fixtures/webred_frames.tfrecord");let mut reader=&bytes[..];let mut buffer=Vec::new();let mut count=0;
    while tfrecord::read_frame(&mut reader,&mut buffer).unwrap() {
        let native=tfrecord::decode_example(&buffer,count).unwrap();let record=convert(&native,"webred","en","test",&BTreeMap::new()).unwrap();record.validate().unwrap();
        assert_eq!(source_identity(&native,"webred","en","test").unwrap()["text"].as_str().unwrap(),record.text);
        assert_eq!(record.entities.len(),2);assert!(!record.text.contains("SUBJ{"));assert!(!record.text.contains("OBJ{"));
        assert_eq!(record.id,format!("test:{count}"));
        assert_ne!(record.id,convert(&native,"webred","en","train",&BTreeMap::new()).unwrap().id);
        let marked=native["sentence"].as_str().unwrap();let mut cursor=0;let mut cleaned=String::new();
        for removed in record.relations[0].metadata["removed_annotation_byte_spans"].as_array().unwrap() {
            let start=removed[0].as_u64().unwrap() as usize;let end=removed[1].as_u64().unwrap() as usize;
            cleaned.push_str(&marked[cursor..start]);cursor=end;
        }
        cleaned.push_str(&marked[cursor..]);assert_eq!(cleaned,record.text);
        let restored:Record=serde_json::from_slice(&serde_json::to_vec(&record).unwrap()).unwrap();assert_eq!(record,restored);count+=1;
    }assert_eq!(count,3);
    let mut damaged=bytes.to_vec();damaged[12]^=1;assert!(tfrecord::read_frame(&mut &damaged[..],&mut buffer).is_err());
}

#[test]
fn training_excludes_exact_nfc_family_and_near_duplicate_heldouts() {
    use diffusion_relation_extractor::data::decontamination::HeldoutIndex;
    let fixture=fixture();let item=&fixture["records"][0];
    let mut record=convert(&item["native"],"redfm","ar","validation",&BTreeMap::new()).unwrap();
    let heldout=source_identity(&item["native"],"redfm","ar","validation").unwrap();
    let line=serde_json::to_string(&heldout).unwrap()+"\n";
    let mut index=HeldoutIndex::from_reader(line.as_bytes()).unwrap();
    assert_eq!(index.exclusion(&record),Some("exact_nfc_text"));
    record.text.push_str(" Additional detail.");
    assert_eq!(index.exclusion(&record),Some("source_family_identity"));
    record.id="different-page".into();record.source_id=None;record.source_title=None;
    assert_eq!(index.exclusion(&record),Some("minhash_13gram_jaccard_ge_0_8"));
    let mut unicode_heldout=heldout.clone();unicode_heldout["text"]=Value::String(format!("{} Café",heldout["text"].as_str().unwrap()));
    let line=serde_json::to_string(&unicode_heldout).unwrap()+"\n";
    let mut index=HeldoutIndex::from_reader(line.as_bytes()).unwrap();
    record.text=format!("{} Cafe\u{301}",heldout["text"].as_str().unwrap());
    assert_eq!(index.exclusion(&record),Some("exact_nfc_text"));
}

#[test]
fn cached_page_qids_exclude_translated_source_families() {
    use diffusion_relation_extractor::data::decontamination::HeldoutIndex;
    let fixture=fixture();let item=&fixture["records"][1];
    let names:BTreeMap<String,String>=serde_json::from_value(fixture["relations"].clone()).unwrap();
    let mut record=convert(&item["native"],"sredfm","ar","train",&names).unwrap();
    let family=serde_json::json!({"source_id":record.source_id,"source_url":null,"urls":[]});
    let mut index=HeldoutIndex::from_reader(&b""[..]).unwrap();
    index.add_family_links((serde_json::to_string(&family).unwrap()+"\n").as_bytes()).unwrap();
    record.language="fr".into();record.id="different-native-page-id".into();record.source_title=None;
    assert_eq!(index.exclusion(&record),Some("source_family_identity"));
}

#[test]
fn webred_majority_preserves_ties_and_large_valid_vote_counts() {
    for (positive,total,expected) in [(0,2,false),(1,2,false),(2,3,true),
        (usize::MAX/2,usize::MAX,false),(usize::MAX/2+1,usize::MAX,true),(usize::MAX,usize::MAX,true)] {
        let native=serde_json::json!({"id":"votes","sentence":"SUBJ{Ada} met OBJ{Bob}.","relation_id":"R",
            "num_pos_raters":positive,"num_raters":total});
        let record=convert(&native,"webred","en","test",&BTreeMap::new()).unwrap();
        assert_eq!(record.relations[0].label,if expected {"webred:R"} else {"NO_RELATION"});
    }
    let negative=serde_json::json!({"id":"votes","sentence":"SUBJ{Ada} met OBJ{Bob}.","relation_id":"R",
        "num_pos_raters":-1,"num_raters":1});
    assert!(convert(&negative,"webred","en","test",&BTreeMap::new()).is_err());
}
