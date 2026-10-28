//! Full native model fixtures for optimizer, checkpoint and CLI acceptance tests.

use diffusion_relation_extractor::{OntologyConfig, RelationExtractorConfig, TextConfig, fixture_tokenizer_config};
use diffusion_relation_extractor::train::checkpoint_bundle::TokenizerFiles;
use dre_text::SentencePieceTokenizer;

pub fn fixture() -> (RelationExtractorConfig, TokenizerFiles, SentencePieceTokenizer) {
    let (files, tokenizer) = TokenizerFiles::read(&fixture_tokenizer_config()).expect("fixture tokenizer");
    let text = TextConfig::new(files.model_file_name(), tokenizer.model_sha256_hex(), tokenizer.vocab_size());
    let mut config = RelationExtractorConfig::for_tokenizer(text, OntologyConfig::synthetic());
    config.guidance.energy_enabled = false;
    config.validate().expect("current native configuration");
    (config, files, tokenizer)
}

/// Two tokenized sources share one physical row; source-relative byte offsets stay separate.
pub fn source_batch(tokenizer: &SentencePieceTokenizer, device: &burn::prelude::Device)
    -> (diffusion_relation_extractor::train::batch::BatchInputs, Vec<diffusion_relation_extractor::text::TokenizedSource>) {
    use diffusion_relation_extractor::text::TokenizedSource;
    use diffusion_relation_extractor::train::batch::{BatchInputs, DocumentInput};
    use dre_text::SourceText;
    let sources = ["Alice founded Acme.", "B 王晓明在星河科技工作。"].into_iter()
        .map(|text|TokenizedSource::new(tokenizer,SourceText::new(text)).unwrap()).collect::<Vec<_>>();
    let entities = Vec::new();
    let rows = vec![sources.iter().map(|source|DocumentInput {ids:source.ids(),entities:&entities}).collect()];
    let tokens = sources.iter().map(|source|source.len()).sum();
    (BatchInputs::new(&rows,tokens,tokenizer.special_id("<pad>").expect("fixture pad ID"),device).unwrap(),sources)
}

/// Native source/mention objective with only explicitly known fixture mentions supervised.
pub fn mention_objective(model: &diffusion_relation_extractor::RelationExtractor,
    inputs: &diffusion_relation_extractor::train::batch::BatchInputs,
    sources: &[diffusion_relation_extractor::text::TokenizedSource]) -> dre_relations::mention_head::MentionLoss {
    use dre_relations::{SlotPlan, SourcePointerContext};
    use dre_relations::pointer::SourcePointerDocument;
    use dre_relations::mention_head::{MentionGoldDocument, mention_loss};
    let encoded = model.encode(&inputs.input_ids,&inputs.layout);
    let offsets = sources.iter().map(|source|source.tokens().iter()
        .map(|token|(token.raw.start(),token.raw.end())).collect::<Vec<_>>()).collect::<Vec<_>>();
    let mut first = 0;
    let documents = sources.iter().enumerate().map(|(document,source)| {
        let value = SourcePointerDocument {row:0,document,first_token:first,text:source.source.as_str(),token_offsets:&offsets[document]};
        first += source.len();
        value
    }).collect::<Vec<_>>();
    let plan = SlotPlan::queries(&inputs.layout.host,&[vec![1;sources.len()]]).unwrap();
    let context = SourcePointerContext::new(&plan,encoded.h_final.clone(),&documents,
        model.denoiser.pointer_head.none.val()).unwrap();
    let head = model.mention_head.as_ref().expect("native mention head");
    let output = head.forward(encoded.h_final,&inputs.layout,&context);
    let gold = offsets.iter().map(|offsets|vec![*offsets.iter().find(|&&(start,end)|start<end).unwrap()]).collect::<Vec<_>>();
    let documents = gold.iter().enumerate().map(|(document,spans)|MentionGoldDocument {
        row:0,document,source:"synthetic",gold_spans:spans,weight:1.0,
    }).collect::<Vec<_>>();
    let targets = head.build_targets_seeded(&output,&context,&documents,&vec![17;sources.len()]).unwrap();
    assert_eq!(targets.unavailable_mentions,0,"all explicit source mentions must be reachable");
    assert!(targets.positive_intervals >= sources.len());
    mention_loss(&output,&targets)
}
