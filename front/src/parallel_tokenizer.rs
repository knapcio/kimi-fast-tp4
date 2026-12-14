// Exact splitting for the K3.1 tokenizer only. No additional cross-request prompt storage.
use std::sync::atomic::{AtomicBool, Ordering};
use tokenizers::{PostProcessorWrapper, Tokenizer, models::ModelWrapper};
const MIN: usize = 32768;
const WORKERS: usize = 5;
static BUSY: AtomicBool = AtomicBool::new(false);
struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::Release);
    }
}

pub(super) fn enabled(t: &Tokenizer, bytes: &[u8]) -> bool {
    if !supported(t) || !super::consistent_added_tokens(bytes) {
        return false;
    }
    // Confirm that raw configuration and the effective added vocabulary
    // agree. Some input formats can present duplicate ids or spellings.
    #[derive(serde::Deserialize)]
    struct Entry {
        id: u32,
        #[serde(flatten)]
        token: tokenizers::AddedToken,
    }
    #[derive(serde::Deserialize)]
    struct Manifest {
        added_tokens: Vec<Entry>,
    }
    let Ok(cfg) = serde_json::from_slice::<Manifest>(bytes) else {
        return false;
    };
    let added = t.get_added_tokens_decoder();
    let mut seen = std::collections::HashSet::new();
    cfg.added_tokens.len() == added.len()
        && cfg.added_tokens.iter().all(|e| {
            seen.insert(e.id)
                && added.get(&e.id) == Some(&e.token)
                && t.token_to_id(&e.token.content) == Some(e.id)
        })
}

fn supported(t: &Tokenizer) -> bool {
    if t.get_normalizer().is_some()
        || t.get_padding().is_some()
        || t.get_truncation().is_some()
        || t.get_encode_special_tokens()
        || !matches!(
            t.get_post_processor(),
            None | Some(PostProcessorWrapper::ByteLevel(_))
        )
        || !matches!(t.get_model(), ModelWrapper::BPE(m) if m.dropout.is_none())
    {
        return false;
    }
    let Some(pre) = t.get_pre_tokenizer() else {
        return false;
    };
    let Ok(value) = serde_json::to_value(pre) else {
        return false;
    };
    let Ok(expected) = serde_json::from_str::<serde_json::Value>(
        r#"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"[\\p{Han}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}&&[^\\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}"#,
    ) else {
        return false;
    };
    value == expected
        && t.get_added_tokens_decoder().values().all(|a| {
            !a.single_word
                && !a.lstrip
                && !a.rstrip
                && !a.normalized
                && !a.content.contains([' ', '\n'])
        })
}

// Only the pinned isolated split and byte-level stage (no prefix space)
// are eligible. No literal can span a space or LF. After a newline before
// an ASCII letter the previous regex match has ended. In 'a b', the space
// belongs to the right word or is isolated before an added token.
fn cuts(text: &str, workers: usize) -> Vec<&str> {
    let v = text.as_bytes();
    let mut a = 0;
    let mut pieces = Vec::with_capacity(workers);
    for j in 1..workers {
        let from = (v.len() / workers * j).max(a + 2);
        let stop = (from + 1024).min(v.len().saturating_sub(1));
        if let Some(b) = (from..stop).find(|&i| {
            (v[i - 1] == b'\n' && v[i].is_ascii_alphabetic())
                || (v[i - 1].is_ascii_alphabetic()
                    && v[i] == b' '
                    && v[i + 1].is_ascii_alphabetic())
        }) {
            pieces.push(&text[a..b]);
            a = b;
        }
    }
    pieces.push(&text[a..]);
    pieces
}

fn chunk(t: &Tokenizer, s: &str) -> Option<Vec<u32>> {
    let enc = t.encode_fast(s, false).ok()?;
    Some(enc.get_ids().to_vec())
}

pub(super) fn encode(t: &Tokenizer, s: &str) -> Option<Vec<u32>> {
    if s.len() < MIN {
        return None;
    }
    if BUSY
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        return chunk(t, s);
    }
    let _release = Guard;
    let parts = cuts(s, WORKERS.min((s.len() / 16384).max(1)));
    let (first, rest) = parts.split_first()?;
    std::thread::scope(|scope| {
        let mut tasks = Vec::new();
        for &v in rest {
            match std::thread::Builder::new().spawn_scoped(scope, move || chunk(t, v)) {
                Ok(h) => tasks.push(h),
                Err(_) => return None,
            }
        }
        let mut result = chunk(t, first);
        for h in tasks {
            match (result.as_mut(), h.join()) {
                (Some(a), Ok(Some(b))) => a.extend(b),
                _ => result = None,
            }
        }
        result
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parallel_exact() {
        // The isolated Linux test mounts the fixture at /bench.json.
        let local = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../build/tokenizer.json");
        let Some(name) = [local, "/bench.json".into()].into_iter().find(|p| p.is_file()) else {
            return;
        };
        let t = Tokenizer::from_file(&name).unwrap();
        let raw = std::fs::read(name).unwrap();
        assert!(enabled(&t, &raw));
        let mut cfg = serde_json::from_slice::<serde_json::Value>(&raw).unwrap();
        cfg["added_tokens"][0]["id"] = cfg["added_tokens"][1]["id"].clone();
        assert!(!enabled(&t, &serde_json::to_vec(&cfg).unwrap()));
        assert!(supported(&t));
        let mut pieces: Vec<String> = vec![
            "Zażółć gęślą jaźń. A letter. ".into(),
            "漢字☀️ Łąka, noel. \nNew. ".into(),
            "  \r\n\nA BCdef can't let’s HE'D\nz ".into(),
            "u\u{0310}\u{0390}ó A\tb 1234567. ".into(),
            "---\t .\r\n\nAda\nBar'd".into(),
            "a A\nb c".into(),
            "… àß🐈‍⬛\nB".into(),
        ];
        let mut added = t.get_added_tokens_decoder().into_iter().collect::<Vec<_>>();
        added.sort_by_key(|e| e.0);
        for (_, a) in added {
            pieces.push(format!("a {} End\nHelp{} x ", a.content, a.content));
        }
        let mut seed = 139871944u64;
        let mut seen = 0usize;
        for k in 0..72 {
            let mut s = String::new();
            let n = 32768 + (k * 971) % 166253;
            while s.len() < n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                s.push_str(&pieces[((seed >> 32) as usize) % pieces.len()]);
            }
            let gold = t.encode(s.as_str(), false).unwrap();
            assert_eq!(gold.get_ids(), encode(&t, &s).unwrap());
            seen += gold.len();
        }
        let text = "Chapter A. The boat won't be here in time.\nWróci żuraw. ".repeat(2250);
        let gold = t.encode(text.as_str(), false).unwrap();
        assert_eq!(gold.get_ids(), encode(&t, &text).unwrap());
        let mut micros = [Vec::new(), Vec::new(), Vec::new()];
        for k in 0..24 {
            for j in 0..3 {
                let i = if k % 2 == 0 { j } else { 2 - j };
                let start = std::time::Instant::now();
                let ids = match i {
                    0 => t.encode(text.as_str(), false).unwrap().get_ids().to_vec(),
                    1 => chunk(&t, &text).unwrap(),
                    _ => encode(&t, &text).unwrap(),
                };
                micros[i].push(start.elapsed().as_micros());
                assert_eq!(ids, gold.get_ids());
            }
        }
        for q in &mut micros {
            q.sort_unstable();
        }
        eprintln!(
            "parallel_exact cases=72 tokens={} reference={} workers={} us full={} fast={} parallel={}",
            seen,
            gold.len(),
            cuts(&text, WORKERS).len(),
            micros[0][12],
            micros[1][12],
            micros[2][12]
        );
        // No cut available and mixed boundaries including chunk-spanning
        // escapes, contractions, whitespace and 3-digit groups.
        let mut tested = 0;
        for sample in [
            "有漢字と한글ら\r\n👍",
            "c'd c’d\r\nTest αβ a\tb test 😊 new word ",
            " a B\nZ é x0 a 1\né タ\tq ",
            "Miłosz świeci, 🐕. A dog met Kai\nMay 10\n",
            "a </s> b x α\n<|open|>body<|sep|> foo\n A",
        ] {
            let s = sample.repeat(MIN / sample.len() + 320);
            let gold = t.encode(s.as_str(), false).unwrap();
            for workers in 2..=11 {
                let ids: Vec<u32> = cuts(&s, workers)
                    .into_iter()
                    .flat_map(|x| chunk(&t, x).unwrap())
                    .collect();
                assert_eq!(ids, gold.get_ids());
                tested += 1;
            }
        }
        assert_eq!(tested, 50);
        let expect = gold.get_ids();
        std::thread::scope(|ctx| {
            for _ in 0..4 {
                ctx.spawn(|| {
                    assert_eq!(encode(&t, &text).unwrap(), expect);
                });
            }
        });
        assert!(encode(&t, "a b").is_none());
        let mut other = t.clone();
        other.set_encode_special_tokens(true);
        assert!(!supported(&other));
        // Proof conditions are mandatory and fail closed for altered pre-tokenization.
        let mut other = t.clone();
        other.with_pre_tokenizer(None::<tokenizers::PreTokenizerWrapper>);
        assert!(!supported(&other));
    }
}
