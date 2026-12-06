use super::*;

/// The earlier polynomial integral evaluated by a Gauss–Legendre rule of exact order.
fn link_f1_quadrature(probabilities: &[f64]) -> Vec<f64> {
    let rule = gauss_legendre(probabilities.len().max(1));
    let empty = probabilities.iter().map(|&p| 1.0 - p).product();
    let scores = (1..=probabilities.len()).map(|size| {
        rule.iter().map(|&(x, weight)| {
            let factor = |p: f64| 1.0 - p + p * x;
            let mass: f64 = probabilities.iter().copied().map(factor).product();
            let included: f64 = probabilities[..size].iter().map(|&p| p / factor(p)).sum();
            weight * 2.0 * x.powi(size as i32) * mass * included
        }).sum()
    });
    std::iter::once(empty).chain(scores).collect()
}

#[test]
fn wave5b_link_f1_poisson_binomial_matches_exact_quadrature_cpu() {
    let cases: &[&[f64]] = &[
        &[], &[0.0], &[1.0], &[0.5], &[1.0, 0.5], &[0.0, 0.0, 0.0],
        &[1.0, 1.0, 1.0], &[1.0, 0.7, 0.5, 0.1, 0.0],
        &[0.999_999_9, 0.52, 0.5, 0.48, 0.000_000_1],
    ];
    for probabilities in cases {
        let actual = link_f1_by_size(probabilities);
        let expected = link_f1_quadrature(probabilities);
        for (size, (a, e)) in actual.into_iter().zip(expected).enumerate() {
            assert!((a - e).abs() < 3e-14, "{probabilities:?} size {size}: {a} != {e}");
        }
    }
    assert_eq!(decided_links(&[]), 0);
    assert_eq!(decided_links(&[0.0]), 0);
    assert_eq!(decided_links(&[1.0]), 1);
    assert_eq!(decided_links(&[0.5]), 0, "empty wins its exact tie");
    assert_eq!(decided_links(&[1.0, 0.5]), 1, "the smaller nonempty decision wins its exact tie");
}

fn mention(text: &str, tokens: (usize, usize), bytes: (usize, usize)) -> LinkMention {
    LinkMention {row:0,document:0,token_start:tokens.0,token_end:tokens.1,
        byte_start:bytes.0,byte_end:bytes.1,text:text.into()}
}

#[test]
fn wave5b_link_overlap_and_lexical_features_match_the_scalar_oracle_cpu() {
    let device = Device::cpu();
    let mentions = [
        mention("Straße Bank", (0, 2), (0, 12)),
        mention("STRASSE-BANK", (3, 5), (15, 27)),
        mention("Bank", (1, 2), (8, 12)),
        mention("ank", (1, 2), (9, 12)),
    ];
    let pairs = [(0, 1), (0, 2), (2, 3)];
    let prepared = text_features::PreparedText::new(mentions.iter(), &device);
    let left = crate::plan::int(pairs.iter().map(|&(a,_)|a as i32).collect(), [pairs.len()], &device);
    let right = crate::plan::int(pairs.iter().map(|&(_,b)|b as i32).collect(), [pairs.len()], &device);
    let features = prepared.features(left.clone(),right.clone());
    assert_eq!(features.dims(),[pairs.len(),24]);
    let values = features.to_data().try_to_vec_as::<f32>().unwrap();
    let swapped = prepared.features(right,left).to_data().try_to_vec_as::<f32>().unwrap();
    assert_eq!(values,swapped);
    let expected_new = [
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.5, 1.0 / 3.0, 0.0, 0.0, 0.5, 0.5],
        [1.0, 0.75, 1.0, 0.0, 0.0, 0.75],
    ];
    for ((pair, row), new_values) in pairs.into_iter().zip(values.chunks_exact(LINK_HOST_FEATURES)).zip(expected_new) {
        let expected = text_features::oracle(&mentions[pair.0],&mentions[pair.1]);
        assert_eq!(row,expected);
        assert_eq!(row[LEGACY_LINK_FEATURES..],new_values);
        assert_eq!(row[GAP..LEGACY_LINK_FEATURES].iter().sum::<f32>(),1.0);
    }
    let emoji = mention("🙂", (0, 1), (0, 4));
    let punctuation = mention("-", (1, 2), (4, 5));
    let empty_sets = text_features::oracle(&emoji,&punctuation);
    assert_eq!(empty_sets[COMPACT_MATCH..], [0.0; 3]);
}
