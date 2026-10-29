//! `nfc_alignment`: segment-pair map, widening flag, raw-endpoint slicing (spec §1.1, PLAN M1).

use unicode_normalization::{UnicodeNormalization, is_nfc};

use super::{Rng, span};
use crate::annotation::{AnnotationOverlay, Ontology, SlotFields};
use crate::normalization_offsets::{MappedSpan, NormalizedText, normalize_nfc};
use crate::source::SourceText;

/// Positions that exist in both coordinate systems: segment limits plus every character boundary inside an
/// unchanged run. Returned as (raw, normalized) pairs.
fn shared_positions(n: &NormalizedText) -> Vec<(usize, usize)> {
    let raw = n.source().as_str();
    let mut positions = vec![(0, 0)];
    for segment in n.segments() {
        if segment.unchanged {
            for (offset, _) in raw[segment.raw.start()..segment.raw.end()].char_indices().skip(1) {
                positions.push((segment.raw.start() + offset, segment.normalized.start() + offset));
            }
        }
        positions.push((segment.raw.end(), segment.normalized.end()));
    }
    positions
}

fn exact(start: usize, end: usize) -> MappedSpan {
    MappedSpan { span: span(start, end), widened: false }
}

/// Checks every structural property of the map for one text.
fn check_text(raw: &str, rng: &mut Rng) {
    let source = SourceText::new(raw);
    let n = normalize_nfc(&source);
    let whole: String = raw.nfc().collect();
    assert_eq!(n.as_str(), whole, "piecewise NFC differs from whole-text NFC for {raw:?}");
    assert!(is_nfc(n.as_str()));

    // Contiguous, monotone, non-empty, and each segment is the NFC of its own raw bytes.
    let (mut raw_pos, mut norm_pos) = (0, 0);
    for segment in n.segments() {
        assert_eq!((segment.raw.start(), segment.normalized.start()), (raw_pos, norm_pos));
        assert!(!segment.raw.is_empty() && !segment.normalized.is_empty());
        let raw_bytes = &raw[segment.raw.start()..segment.raw.end()];
        let norm_bytes = &n.as_str()[segment.normalized.start()..segment.normalized.end()];
        assert_eq!(raw_bytes.nfc().collect::<String>(), norm_bytes);
        assert_eq!(segment.unchanged, raw_bytes == norm_bytes);
        (raw_pos, norm_pos) = (segment.raw.end(), segment.normalized.end());
    }
    assert_eq!((raw_pos, norm_pos), (raw.len(), n.as_str().len()));

    // raw -> normalized -> raw is the identity at every shared position.
    let positions = shared_positions(&n);
    for &(r, m) in &positions {
        assert_eq!(n.to_normalized(span(r, r)).unwrap(), exact(m, m));
        assert_eq!(n.to_raw(span(m, m)).unwrap(), exact(r, r));
    }
    for _ in 0..8 {
        let a = positions[rng.below(positions.len())];
        let b = positions[rng.below(positions.len())];
        let (lo, hi) = if a.0 <= b.0 { (a, b) } else { (b, a) };
        assert_eq!(n.to_normalized(span(lo.0, hi.0)).unwrap(), exact(lo.1, hi.1));
        assert_eq!(n.to_raw(span(lo.1, hi.1)).unwrap(), exact(lo.0, hi.0));
    }

    // Arbitrary raw spans on character boundaries: widened outward to shared positions, never shrunk.
    let boundaries: Vec<usize> = raw.char_indices().map(|(i, _)| i).chain([raw.len()]).collect();
    for _ in 0..8 {
        let a = boundaries[rng.below(boundaries.len())];
        let b = boundaries[rng.below(boundaries.len())];
        let raw_span = span(a.min(b), a.max(b));
        let to_norm = n.to_normalized(raw_span).unwrap();
        let back = n.to_raw(to_norm.span).unwrap();
        assert!(!back.widened, "normalized endpoints of a mapped span are shared positions");
        assert!(back.span.start() <= raw_span.start() && back.span.end() >= raw_span.end());
        assert_eq!(to_norm.widened, back.span != raw_span);
        assert!(positions.iter().any(|p| p.0 == back.span.start()) && positions.iter().any(|p| p.0 == back.span.end()));

        // Output slices the original bytes from the retained raw endpoints, never from mapped ones.
        if !raw_span.is_empty() {
            let mut overlay =
                AnnotationOverlay::new(source.clone(), Ontology::new(vec!["R".to_owned()], None).unwrap());
            let e = overlay.add_entity("e1", &[raw_span]).unwrap();
            let r = overlay.ontology().find("R").unwrap();
            overlay
                .add_slot(SlotFields { subject: Some(e), predicate: Some(r), object: Some(e), evidence: Some(vec![]) })
                .unwrap();
            let output = overlay.to_output("random", raw.as_bytes()).unwrap();
            assert!(output.source_text_unchanged);
            assert_eq!(output.entities[0].span, raw_span);
            assert_eq!(source.slice(output.entities[0].span).unwrap(), &raw[raw_span.start()..raw_span.end()]);
        }
    }
}

/// Character pools that exercise composition, reordering, singletons, joiners and right-to-left scripts.
const POOLS: &[(u32, u32)] = &[
    (0x20, 0x7E),     // ASCII
    (0xC0, 0xFF),     // Latin-1 letters (precomposed)
    (0x300, 0x36F),   // combining diacritics
    (0x1100, 0x1112), // Hangul leading jamo
    (0x1161, 0x1175), // Hangul vowel jamo
    (0x11A8, 0x11C2), // Hangul trailing jamo
    (0xAC00, 0xAC40), // Hangul syllables
    (0x621, 0x64A),   // Arabic letters
    (0x64B, 0x655),   // Arabic harakat and hamza marks
    (0x5D0, 0x5EA),   // Hebrew letters
    (0x5B0, 0x5C2),   // Hebrew points
    (0xFB1D, 0xFB4F), // Hebrew presentation forms (NFC singletons / exclusions)
    (0x200C, 0x200D), // ZWNJ, ZWJ
    (0x1F466, 0x1F469), // people emoji
    (0x1F3FB, 0x1F3FF), // skin tone modifiers
    (0xFE0E, 0xFE0F), // variation selectors
    (0x1EA0, 0x1EF9), // Vietnamese precomposed
    (0x915, 0x939),   // Devanagari consonants
    (0x93C, 0x94D),   // Devanagari nukta, vowel signs, virama
    (0x2126, 0x212B), // Ohm, Kelvin, Angstrom signs
    (0xF900, 0xF90F), // CJK compatibility ideographs (singletons)
    (0x0F71, 0x0F81), // Tibetan vowel signs (decomposing, non-zero combining classes)
];

fn random_text(rng: &mut Rng) -> String {
    let len = rng.below(40);
    let mut text = String::new();
    while text.chars().count() < len {
        let c = if rng.below(10) == 0 {
            // Any scalar value.
            let v = rng.below(0x11_0000) as u32;
            char::from_u32(v)
        } else {
            let (lo, hi) = POOLS[rng.below(POOLS.len())];
            char::from_u32(lo + rng.below((hi - lo + 1) as usize) as u32)
        };
        if let Some(c) = c {
            text.push(c);
        }
    }
    text
}

#[test]
fn nfc_alignment() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);

    // Composed and decomposed forms map to the same normalized segment.
    let decomposed = normalize_nfc(&SourceText::new("Rene\u{301} visited Zu\u{308}rich."));
    let composed = normalize_nfc(&SourceText::new("René visited Zürich."));
    assert_eq!(decomposed.as_str(), composed.as_str());
    assert_eq!(decomposed.to_normalized(span(0, 6)).unwrap(), exact(0, 5));
    assert_eq!(composed.to_normalized(span(0, 5)).unwrap(), exact(0, 5));
    assert_eq!(decomposed.to_raw(span(0, 5)).unwrap(), exact(0, 6));
    // "Rene" ends inside the composed é: the end moves out to the segment end and is flagged.
    assert_eq!(decomposed.to_normalized(span(0, 4)).unwrap(), MappedSpan { span: span(0, 5), widened: true });
    // Many-to-one segment: raw `e◌́` (3 bytes) -> normalized `é` (2 bytes).
    let e_acute = decomposed.segments().iter().find(|s| !s.unchanged).unwrap();
    assert_eq!((e_acute.raw, e_acute.normalized), (span(3, 6), span(3, 5)));

    // Fixtures: Hangul jamo composition, Arabic madda, Hebrew presentation form (one-to-many), mark reordering,
    // Angstrom singleton, ZWJ emoji sequence (unchanged), Devanagari nukta (exclusion, unchanged).
    let fixtures: &[(&str, &str, bool)] = &[
        ("\u{1100}\u{1161}\u{11A8}", "\u{AC01}", false),
        ("\u{AC00}\u{11A8}", "\u{AC01}", false),
        ("\u{627}\u{653}", "\u{622}", false),
        ("\u{FB2A}", "\u{5E9}\u{5C1}", false),
        ("a\u{302}\u{323}", "\u{1EAD}", false),
        ("a\u{323}\u{302}", "\u{1EAD}", false),
        ("\u{212B}", "\u{C5}", false),
        ("👨\u{200D}👩\u{200D}👧", "👨\u{200D}👩\u{200D}👧", true),
        ("\u{915}\u{93C}", "\u{915}\u{93C}", true),
        ("x\u{301}", "x\u{301}", true),
    ];
    for &(raw, nfc, unchanged) in fixtures {
        let n = normalize_nfc(&SourceText::new(raw));
        assert_eq!(n.as_str(), nfc, "{raw:?}");
        assert_eq!(n.segments().len(), 1, "{raw:?} is one segment");
        assert_eq!(n.segments()[0].unchanged, unchanged, "{raw:?}");
        assert_eq!(n.to_normalized(span(0, raw.len())).unwrap(), exact(0, nfc.len()));
        assert_eq!(n.to_raw(span(0, nfc.len())).unwrap(), exact(0, raw.len()));
        check_text(raw, &mut rng);
    }

    // Right-to-left text: offsets are logical byte order, mapping is exact in unchanged runs.
    let rtl = "שלום עולם and مرحبا بالعالم";
    let n = normalize_nfc(&SourceText::new(rtl));
    let word = rtl.find("עולם").unwrap();
    let mapped = n.to_normalized(span(word, word + "עולם".len())).unwrap();
    assert!(!mapped.widened);
    assert_eq!(&n.as_str()[mapped.span.start()..mapped.span.end()], "עולם");
    // Hebrew with points that NFC reorders (dagesh class 21 before qamats class 18 is not canonical).
    check_text("שַׁבָּת בְּשָׁלוֹם \u{5D1}\u{5BC}\u{5B8}", &mut rng);
    check_text("", &mut rng);

    for _ in 0..3000 {
        let text = random_text(&mut rng);
        check_text(&text, &mut rng);
    }

    // Mapping refuses offsets inside a character or past the end.
    let n = normalize_nfc(&SourceText::new("é"));
    assert!(n.to_normalized(span(1, 2)).is_err());
    assert!(n.to_raw(span(0, 3)).is_err());
}
