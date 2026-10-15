//! Synthetic multilingual regression documents; production training uses prepared released relation records.
//!
//! Each document is a few template sentences in one of six scripts (Latin, Greek, Arabic, Devanagari, Han,
//! Cyrillic) about invented people, organizations and places. Relation sentences carry a gold label
//! (`FOUNDED`, `BORN_IN`, `WORKS_FOR`, `LOCATED_IN`) and an evidence span (the trigger words). Distractor
//! sentences ("visited", "read about") mention entity pairs without a relation, so those pairs are hard
//! `NO_RELATION` negatives; every other ordered pair of the document's entities is a `NO_RELATION` candidate too.
//!
//! Entities and evidence are raw UTF-8 byte spans of the document; they are mapped to token spans through the
//! tokenizer's raw offsets ([`crate::text::raw_to_tokens`]). Generation is deterministic for a seed.

use std::fmt;

use dre_relations::{GoldRelation, TokenSpan};
use dre_text::{ByteSpan, SentencePieceTokenizer, SourceText, TokenizerError};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::Serialize;

use crate::config::OntologyConfig;
use crate::data::{Entity as RecordEntity, Record, Relation as RecordRelation, Span};
use crate::text::{TokenizedSource, raw_to_tokens};
use crate::train::production_data::ProductionExample;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum Language {
    English,
    Greek,
    Arabic,
    Hindi,
    Chinese,
    Russian,
}

impl Language {
    pub const ALL: [Language; 6] =
        [Language::English, Language::Greek, Language::Arabic, Language::Hindi, Language::Chinese, Language::Russian];

    pub fn code(self) -> &'static str {
        match self {
            Language::English => "en",
            Language::Greek => "el",
            Language::Arabic => "ar",
            Language::Hindi => "hi",
            Language::Chinese => "zh",
            Language::Russian => "ru",
        }
    }

    pub fn script(self) -> &'static str {
        match self {
            Language::English => "Latin",
            Language::Greek => "Greek",
            Language::Arabic => "Arabic",
            Language::Hindi => "Devanagari",
            Language::Chinese => "Han",
            Language::Russian => "Cyrillic",
        }
    }

    /// Share of the synthetic corpus before temperature balancing (deliberately unequal).
    pub fn corpus_share(self) -> f64 {
        match self {
            Language::English => 0.40,
            Language::Chinese => 0.18,
            Language::Russian => 0.14,
            Language::Greek => 0.12,
            Language::Arabic => 0.10,
            Language::Hindi => 0.06,
        }
    }

    fn lexicon(self) -> &'static Lexicon {
        match self {
            Language::English => &ENGLISH,
            Language::Greek => &GREEK,
            Language::Arabic => &ARABIC,
            Language::Hindi => &HINDI,
            Language::Chinese => &CHINESE,
            Language::Russian => &RUSSIAN,
        }
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntityKind {
    Person,
    Organization,
    Place,
}

/// What a template sentence says about its `{S}`, `{O}` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Statement {
    Founded,
    BornIn,
    WorksFor,
    LocatedIn,
    /// Distractor: person visited place (no relation).
    Visited,
    /// Distractor: person read/wrote about organization (no relation).
    ReadAbout,
}

impl Statement {
    fn label(self) -> Option<&'static str> {
        match self {
            Statement::Founded => Some("FOUNDED"),
            Statement::BornIn => Some("BORN_IN"),
            Statement::WorksFor => Some("WORKS_FOR"),
            Statement::LocatedIn => Some("LOCATED_IN"),
            Statement::Visited | Statement::ReadAbout => None,
        }
    }
}

/// A sentence with `{S}` and `{O}` placeholders; `trigger` occurs in its literal text and is the evidence.
struct Template {
    statement: Statement,
    text: &'static str,
    trigger: &'static str,
}

struct Lexicon {
    persons: &'static [&'static str],
    organizations: &'static [&'static str],
    places: &'static [&'static str],
    templates: &'static [Template],
    fillers: &'static [&'static str],
    separator: &'static str,
}

const fn t(statement: Statement, text: &'static str, trigger: &'static str) -> Template {
    Template { statement, text, trigger }
}

use Statement::{BornIn, Founded, LocatedIn, ReadAbout, Visited, WorksFor};

static ENGLISH: Lexicon = Lexicon {
    persons: &[
        "Alice Mercer", "Daniel Okafor", "Maria Lindqvist", "Tom Hartley", "Priya Natarajan", "Owen Blackwood",
        "Lena Fischer", "Samuel Reyes",
    ],
    organizations: &["Acme Robotics", "Bluefin Labs", "Northwind Analytics", "Cobalt Systems", "Silverleaf Foods", "Orion Freight"],
    places: &["Brightwater", "Eldmoor", "Kingsford", "Ravenport", "Ashby Falls", "Millbrook"],
    templates: &[
        t(Founded, "{S} founded {O} after leaving university.", "founded"),
        t(Founded, "{S} started the company {O} with two friends.", "started the company"),
        t(BornIn, "{S} was born in {O}.", "born in"),
        t(BornIn, "{S} was born and raised in {O}.", "born and raised in"),
        t(WorksFor, "{S} works for {O}.", "works for"),
        t(WorksFor, "{S} is employed by {O} as an engineer.", "employed by"),
        t(LocatedIn, "{S} is located in {O}.", "located in"),
        t(LocatedIn, "{S} has its headquarters in {O}.", "headquarters in"),
        t(Visited, "{S} visited {O} last spring.", "visited"),
        t(ReadAbout, "{S} wrote a long review of {O}.", "wrote a long review of"),
    ],
    fillers: &["The weather was cold that week.", "Several reports were published later."],
    separator: " ",
};

static GREEK: Lexicon = Lexicon {
    persons: &["Νίκος Παππάς", "Γιώργος Αλεξίου", "Δημήτρης Κωστόπουλος", "Αντώνης Μαρκάκης", "Σπύρος Λαμπρόπουλος", "Κώστας Δημητρίου"],
    organizations: &["Αλφανέτ", "Ποσειδών Λογισμικό", "Ήλιος Ενέργεια", "Κυανός Ορίζοντας", "Δελφίνι Τρόφιμα"],
    places: &["Λευκόπολη", "Ανθούσα", "Μυρτόπολη", "Πετρόκαστρο", "Ασπρόβαλτα Νέα"],
    templates: &[
        t(Founded, "Ο {S} ίδρυσε την εταιρεία {O}.", "ίδρυσε"),
        t(BornIn, "Ο {S} γεννήθηκε στην πόλη {O}.", "γεννήθηκε"),
        t(WorksFor, "Ο {S} εργάζεται στην εταιρεία {O}.", "εργάζεται"),
        t(LocatedIn, "Η εταιρεία {S} βρίσκεται στην πόλη {O}.", "βρίσκεται"),
        t(Visited, "Ο {S} επισκέφθηκε την πόλη {O}.", "επισκέφθηκε"),
        t(ReadAbout, "Ο {S} διάβασε ένα άρθρο για την εταιρεία {O}.", "διάβασε ένα άρθρο"),
    ],
    fillers: &["Ο καιρός ήταν κρύος εκείνη την εβδομάδα."],
    separator: " ",
};

static ARABIC: Lexicon = Lexicon {
    persons: &["سامي الحداد", "خالد منصور", "يوسف العطار", "عمر الشامي", "طارق النجار", "مازن القاسم"],
    organizations: &["النور للبرمجيات", "الواحة للأغذية", "الأفق للطاقة", "النخلة للنقل", "السراج للتقنية"],
    places: &["الزهراء الجديدة", "وادي الريحان", "تل السنابل", "مرسى القمر", "عين الورد"],
    templates: &[
        t(Founded, "أسس {S} شركة {O}.", "أسس"),
        t(BornIn, "وُلد {S} في مدينة {O}.", "وُلد"),
        t(WorksFor, "يعمل {S} في شركة {O}.", "يعمل"),
        t(LocatedIn, "تقع شركة {S} في مدينة {O}.", "تقع"),
        t(Visited, "زار {S} مدينة {O} في الربيع.", "زار"),
        t(ReadAbout, "قرأ {S} مقالاً عن شركة {O}.", "قرأ"),
    ],
    fillers: &["كان الطقس باردًا في ذلك الأسبوع."],
    separator: " ",
};

static HINDI: Lexicon = Lexicon {
    persons: &["राहुल वर्मा", "अमित शर्मा", "विकास मेहता", "सुरेश पाटिल", "अर्जुन नायर", "करण मल्होत्रा"],
    organizations: &["सूर्या टेक", "गंगा फूड्स", "नीलकमल ऊर्जा", "हिमालय लॉजिस्टिक्स", "चंद्रा सॉफ़्टवेयर"],
    places: &["रामगढ़", "सोनपुर", "नीलगिरि नगर", "चंदनपुर", "माधवपुर"],
    templates: &[
        t(Founded, "{S} ने {O} की स्थापना की।", "स्थापना"),
        t(BornIn, "{S} का जन्म {O} शहर में हुआ।", "जन्म"),
        t(WorksFor, "{S} {O} में काम करते हैं।", "काम करते हैं"),
        t(LocatedIn, "{S} कंपनी {O} शहर में स्थित है।", "स्थित"),
        t(Visited, "{S} ने {O} शहर की यात्रा की।", "यात्रा"),
        t(ReadAbout, "{S} ने {O} के बारे में एक लेख पढ़ा।", "लेख पढ़ा"),
    ],
    fillers: &["उस सप्ताह मौसम ठंडा था।"],
    separator: " ",
};

static CHINESE: Lexicon = Lexicon {
    persons: &["王晓明", "李建国", "陈思远", "张伟", "刘海涛", "赵立新"],
    organizations: &["星河科技", "青松食品", "华光能源", "远航物流", "云帆软件"],
    places: &["临川", "青石镇", "白鹭市", "南溪", "云岭"],
    templates: &[
        t(Founded, "{S}创立了{O}。", "创立"),
        t(BornIn, "{S}出生于{O}。", "出生于"),
        t(WorksFor, "{S}在{O}工作。", "工作"),
        t(LocatedIn, "{S}位于{O}。", "位于"),
        t(Visited, "{S}去年访问了{O}。", "访问"),
        t(ReadAbout, "{S}读了一篇关于{O}的文章。", "文章"),
    ],
    fillers: &["那一周天气很冷。"],
    separator: "",
};

static RUSSIAN: Lexicon = Lexicon {
    persons: &["Иван Петров", "Алексей Смирнов", "Дмитрий Волков", "Сергей Орлов", "Михаил Лебедев", "Николай Зайцев"],
    organizations: &["Северный Свет", "Кедр Софт", "Волна Логистик", "Янтарь Пищепром", "Гранит Энерго"],
    places: &["Березань", "Новоречье", "Кедровск", "Ясногорье", "Солнцедар"],
    templates: &[
        t(Founded, "{S} основал компанию «{O}».", "основал"),
        t(BornIn, "{S} родился в городе {O}.", "родился"),
        t(WorksFor, "{S} работает в компании «{O}».", "работает"),
        t(LocatedIn, "Компания «{S}» находится в городе {O}.", "находится"),
        t(Visited, "{S} посетил город {O}.", "посетил"),
        t(ReadAbout, "{S} написал статью о компании «{O}».", "написал статью"),
    ],
    fillers: &["На той неделе было холодно."],
    separator: " ",
};

/// One entity of a document: raw byte spans of its mentions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticEntity {
    pub kind: EntityKind,
    pub mentions: Vec<ByteSpan>,
}

/// A gold relation between two entities of the document (indices into its entity list).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyntheticRelation {
    pub subject: usize,
    pub object: usize,
    pub label: String,
    /// The trigger words in raw bytes.
    pub evidence: ByteSpan,
}

#[derive(Debug, Clone)]
pub struct SyntheticDocument {
    pub id: String,
    pub language: Language,
    pub text: String,
    pub entities: Vec<SyntheticEntity>,
    pub relations: Vec<SyntheticRelation>,
}

/// A gold relation in token coordinates (document-relative, half-open).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenRelation {
    pub subject: usize,
    pub object: usize,
    pub label: usize,
    pub evidence: TokenSpan,
}

/// A tokenized synthetic document ready for batching.
#[derive(Debug, Clone)]
pub struct Example {
    pub document: SyntheticDocument,
    pub tokenized: TokenizedSource,
    /// Token spans of each entity's mentions.
    pub entities: Vec<Vec<TokenSpan>>,
    pub relations: Vec<TokenRelation>,
}

impl Example {
    pub fn tokens(&self) -> usize {
        self.tokenized.len()
    }

    pub fn language(&self) -> Language {
        self.document.language
    }

    /// Directed candidate pairs: every ordered pair of distinct entities.
    pub fn candidate_count(&self) -> usize {
        let n = self.entities.len();
        n * n.saturating_sub(1)
    }

    /// The document as a production training example for the shared phase-2 objective.
    ///
    /// The generator knows the true label of every ordered pair of distinct entities, so every pair is rated
    /// exactly once, both in `record.relations` and in `gold`, in `candidate_pairs` order: annotated pairs carry
    /// their label and trigger evidence, every other pair is an explicit `NO_RELATION` rating without evidence.
    /// The record keeps its own source name `synthetic`; it never takes on another corpus's annotation rules (no
    /// unlisted pair is assumed negative — all are listed).
    ///
    /// This is an internal, non-native record view for the shared objective: it never passes through the native
    /// record loader or `Record::validate`, and it keeps the generator's existing ontology label strings
    /// (`FOUNDED`, …) rather than source-namespaced native labels. Every `NO_RELATION` rating is derived 1:1 from
    /// the generator's own `gold` inventory; none is invented.
    pub fn production_example(&self, split: &str, ontology: &OntologyConfig) -> ProductionExample {
        let no_relation_label = ontology.no_relation_index().expect("ontology with NO_RELATION");
        let document = &self.document;
        let span = |span: &ByteSpan| Span {
            start: span.start(),
            end: span.end(),
            text: document.text[span.start()..span.end()].to_string(),
            annotation_surfaceform: None,
        };
        let entities = document
            .entities
            .iter()
            .enumerate()
            .map(|(id, entity)| RecordEntity {
                id,
                mentions: entity.mentions.iter().map(span).collect(),
                entity_type: entity.kind.name().to_string(),
                source_id: None,
            })
            .collect();
        let n = self.entities.len();
        let candidate_pairs: Vec<(usize, usize)> =
            (0..n).flat_map(|s| (0..n).filter(move |&o| o != s).map(move |o| (s, o))).collect();
        let annotated = |subject: usize, object: usize| {
            let index = document.relations.iter().position(|r| r.subject == subject && r.object == object)?;
            Some((&document.relations[index], &self.relations[index]))
        };
        let mut relations = Vec::with_capacity(candidate_pairs.len());
        let mut gold = Vec::with_capacity(candidate_pairs.len());
        for &(subject, object) in &candidate_pairs {
            match annotated(subject, object) {
                Some((raw, tokens)) => {
                    relations.push(RecordRelation {
                        subject,
                        object,
                        label: raw.label.clone(),
                        evidence: vec![span(&raw.evidence)],
                        evidence_granularity: Some("trigger_words".to_string()),
                        metadata: serde_json::Value::Null,
                    });
                    gold.push(GoldRelation {
                        row: 0,
                        document: 0,
                        subject,
                        object,
                        label: tokens.label,
                        evidence: Some(tokens.evidence),
                    });
                }
                None => {
                    relations.push(RecordRelation {
                        subject,
                        object,
                        label: ontology.no_relation.clone(),
                        evidence: Vec::new(),
                        evidence_granularity: None,
                        metadata: serde_json::Value::Null,
                    });
                    gold.push(GoldRelation { row: 0, document: 0, subject, object, label: no_relation_label, evidence: None });
                }
            }
        }
        let record = Record {
            id: document.id.clone(),
            text: document.text.clone(),
            entities,
            relations,
            language: document.language.code().to_string(),
            source: SYNTHETIC_SOURCE.to_string(),
            split: split.to_string(),
            licence: "generated by this repository".to_string(),
            annotation_quality: "exhaustive_template".to_string(),
            text_origin: "synthetic_template".to_string(),
            source_id: None,
            source_title: None,
            converter_version: SYNTHETIC_CONVERTER_VERSION.to_string(),
        };
        ProductionExample { record, tokenized: self.tokenized.clone(), entities: self.entities.clone(), gold, candidate_pairs }
    }
}

/// `Record::source` of converted synthetic documents.
pub const SYNTHETIC_SOURCE: &str = "synthetic";
/// `Record::converter_version` of converted synthetic documents.
pub const SYNTHETIC_CONVERTER_VERSION: &str = "dre-synthetic-1";

impl EntityKind {
    pub fn name(self) -> &'static str {
        match self {
            EntityKind::Person => "person",
            EntityKind::Organization => "organization",
            EntityKind::Place => "place",
        }
    }
}

#[derive(Debug)]
pub enum SyntheticError {
    Tokenizer(TokenizerError),
    UnknownLabel(String),
    /// A span did not map to any token (cannot happen for non-empty spans of valid UTF-8).
    Unmapped { document: String, span: ByteSpan },
    /// No document of at least two entities fits the token limit.
    TooShortLimit(usize),
}

impl fmt::Display for SyntheticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tokenizer(error) => write!(f, "tokenizer: {error:?}"),
            Self::UnknownLabel(label) => write!(f, "label {label} is not in the ontology"),
            Self::Unmapped { document, span } => write!(f, "{document}: span {span} maps to no token"),
            Self::TooShortLimit(limit) => write!(f, "no synthetic document fits in {limit} tokens"),
        }
    }
}

impl std::error::Error for SyntheticError {}

/// A rendered sentence: text, mentions `(entity, span)` and the trigger span, relative to the sentence start.
struct Sentence {
    text: String,
    mentions: Vec<(usize, usize, usize)>,
    fact: Option<(Statement, usize, usize, (usize, usize))>,
}

fn render(template: &Template, subject: (usize, &str), object: (usize, &str)) -> Sentence {
    let mut text = String::new();
    let mut mentions = Vec::new();
    let mut trigger = None;
    let mut rest = template.text;
    while !rest.is_empty() {
        let next = [rest.find("{S}"), rest.find("{O}")].into_iter().flatten().min();
        let literal_end = next.unwrap_or(rest.len());
        let literal = &rest[..literal_end];
        if trigger.is_none()
            && let Some(at) = literal.find(template.trigger)
        {
            let start = text.len() + at;
            trigger = Some((start, start + template.trigger.len()));
        }
        text.push_str(literal);
        rest = &rest[literal_end..];
        if next.is_some() {
            let (entity, name) = if rest.starts_with("{S}") { subject } else { object };
            mentions.push((entity, text.len(), text.len() + name.len()));
            text.push_str(name);
            rest = &rest[3..];
        }
    }
    let trigger = trigger.unwrap_or_else(|| panic!("trigger {:?} not in template {:?}", template.trigger, template.text));
    Sentence { text, mentions, fact: Some((template.statement, subject.0, object.0, trigger)) }
}

fn pick_distinct<'a>(pool: &'a [&'a str], count: usize, rng: &mut StdRng) -> Vec<&'a str> {
    let mut names: Vec<&str> = pool.to_vec();
    names.shuffle(rng);
    names.truncate(count);
    names
}

fn template<'a>(lexicon: &'a Lexicon, statement: Statement, rng: &mut StdRng) -> &'a Template {
    let choices: Vec<&Template> = lexicon.templates.iter().filter(|t| t.statement == statement).collect();
    choices[rng.random_range(0..choices.len())]
}

/// Sentences of one document before length fitting.
fn draft(language: Language, rng: &mut StdRng) -> (Vec<(EntityKind, &'static str)>, Vec<Sentence>) {
    let lexicon = language.lexicon();
    let mut entities: Vec<(EntityKind, &'static str)> = Vec::new();
    for (kind, pool) in [
        (EntityKind::Person, lexicon.persons),
        (EntityKind::Organization, lexicon.organizations),
        (EntityKind::Place, lexicon.places),
    ] {
        let count = rng.random_range(1..=2);
        entities.extend(pick_distinct(pool, count, rng).into_iter().map(|name| (kind, name)));
    }
    let of = |kind: EntityKind| -> Vec<usize> {
        entities.iter().enumerate().filter(|(_, e)| e.0 == kind).map(|(index, _)| index).collect()
    };
    let (persons, organizations, places) = (of(EntityKind::Person), of(EntityKind::Organization), of(EntityKind::Place));

    let mut statements: Vec<(Statement, usize, usize)> = Vec::new();
    for &person in &persons {
        for &organization in &organizations {
            let draw: f64 = rng.random();
            if draw < 0.25 {
                statements.push((Founded, person, organization));
            } else if draw < 0.5 {
                statements.push((WorksFor, person, organization));
            } else if draw < 0.7 {
                statements.push((ReadAbout, person, organization));
            }
        }
        let mut born = false;
        for &place in &places {
            let draw: f64 = rng.random();
            if !born && draw < 0.45 {
                statements.push((BornIn, person, place));
                born = true;
            } else if draw < 0.7 {
                statements.push((Visited, person, place));
            }
        }
    }
    for &organization in &organizations {
        let mut located = false;
        for &place in &places {
            if !located && rng.random_bool(0.5) {
                statements.push((LocatedIn, organization, place));
                located = true;
            }
        }
    }

    let mut sentences: Vec<Sentence> = statements
        .into_iter()
        .map(|(statement, subject, object)| {
            render(template(lexicon, statement, rng), (subject, entities[subject].1), (object, entities[object].1))
        })
        .collect();
    for _ in 0..rng.random_range(0..=1) {
        let filler = lexicon.fillers[rng.random_range(0..lexicon.fillers.len())];
        sentences.push(Sentence { text: filler.to_string(), mentions: Vec::new(), fact: None });
    }
    sentences.shuffle(rng);
    (entities, sentences)
}

/// Joins sentences into one document; entities without a mention are dropped and the rest renumbered.
fn assemble(
    id: String,
    language: Language,
    entity_kinds: &[(EntityKind, &str)],
    sentences: &[Sentence],
) -> SyntheticDocument {
    let separator = language.lexicon().separator;
    let mut text = String::new();
    let mut mentions: Vec<Vec<ByteSpan>> = vec![Vec::new(); entity_kinds.len()];
    let mut facts = Vec::new();
    for (index, sentence) in sentences.iter().enumerate() {
        if index > 0 {
            text.push_str(separator);
        }
        let base = text.len();
        text.push_str(&sentence.text);
        for &(entity, start, end) in &sentence.mentions {
            mentions[entity].push(ByteSpan::new(base + start, base + end).expect("ordered span"));
        }
        if let Some((statement, subject, object, (start, end))) = sentence.fact
            && let Some(label) = statement.label()
        {
            facts.push((subject, object, label, ByteSpan::new(base + start, base + end).expect("ordered span")));
        }
    }
    let mut renumber = vec![usize::MAX; entity_kinds.len()];
    let mut entities = Vec::new();
    for (index, spans) in mentions.into_iter().enumerate() {
        if !spans.is_empty() {
            renumber[index] = entities.len();
            entities.push(SyntheticEntity { kind: entity_kinds[index].0, mentions: spans });
        }
    }
    let relations = facts
        .into_iter()
        .map(|(subject, object, label, evidence)| SyntheticRelation {
            subject: renumber[subject],
            object: renumber[object],
            label: label.to_string(),
            evidence,
        })
        .collect();
    SyntheticDocument { id, language, text, entities, relations }
}

fn draw_language(rng: &mut StdRng) -> Language {
    let mut draw: f64 = rng.random();
    for language in Language::ALL {
        draw -= language.corpus_share();
        if draw < 0.0 {
            return language;
        }
    }
    Language::ALL[Language::ALL.len() - 1]
}

/// Tokenizes a document and maps its spans to tokens.
pub fn tokenize_document(
    document: SyntheticDocument,
    tokenizer: &SentencePieceTokenizer,
    ontology: &OntologyConfig,
) -> Result<Example, SyntheticError> {
    let tokenized = TokenizedSource::new(tokenizer, SourceText::new(&document.text)).map_err(SyntheticError::Tokenizer)?;
    let map = |span: ByteSpan| {
        raw_to_tokens(tokenized.tokens(), span).ok_or_else(|| SyntheticError::Unmapped { document: document.id.clone(), span })
    };
    let entities = document
        .entities
        .iter()
        .map(|entity| entity.mentions.iter().map(|&span| map(span)).collect::<Result<Vec<_>, _>>())
        .collect::<Result<Vec<_>, _>>()?;
    let relations = document
        .relations
        .iter()
        .map(|relation| {
            let label = ontology
                .labels
                .iter()
                .position(|label| *label == relation.label)
                .ok_or_else(|| SyntheticError::UnknownLabel(relation.label.clone()))?;
            Ok(TokenRelation { subject: relation.subject, object: relation.object, label, evidence: map(relation.evidence)? })
        })
        .collect::<Result<Vec<_>, SyntheticError>>()?;
    Ok(Example { document, tokenized, entities, relations })
}

/// `count` documents of the split `name`, deterministic for `seed`, each at most `max_tokens` tokens with at
/// least two entities. Languages follow [`Language::corpus_share`] (the true prior of the synthetic task).
pub fn generate_corpus(
    name: &str,
    seed: u64,
    count: usize,
    max_tokens: usize,
    tokenizer: &SentencePieceTokenizer,
    ontology: &OntologyConfig,
) -> Result<Vec<Example>, SyntheticError> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut examples = Vec::with_capacity(count);
    let mut attempts = 0usize;
    while examples.len() < count {
        let language = draw_language(&mut rng);
        let id = format!("{name}-{:06}-{}", examples.len(), language.code());
        let (entities, mut sentences) = draft(language, &mut rng);
        loop {
            attempts += 1;
            if attempts > 100 * count.max(1) + 1000 {
                return Err(SyntheticError::TooShortLimit(max_tokens));
            }
            let document = assemble(id.clone(), language, &entities, &sentences);
            if document.entities.len() < 2 {
                break;
            }
            let example = tokenize_document(document, tokenizer, ontology)?;
            if example.tokens() <= max_tokens {
                examples.push(example);
                break;
            }
            sentences.pop();
        }
    }
    Ok(examples)
}
