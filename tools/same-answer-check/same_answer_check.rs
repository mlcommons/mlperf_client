// Same-answer speed checker.
// A pair is comparable only when family, prompt set, output bytes (by
// sha256), context, output token count, decoding label, and machine all
// match exactly. Elapsed time is reported as recorded; no quality claim,
// no pooled score, and no comparison across differing answers.
// Input: TSV with the exact header below. Usage: same_answer_check FILE
use std::collections::HashSet;
use std::process::ExitCode;

const HEADER: &str = "run_id\tfamily_id\tprompt_set_sha256\toutput_sha256\tcontext_tokens\toutput_tokens\tdecoding\tmachine\tengine\tengine_version\telapsed_ms";

#[derive(Debug, Clone, PartialEq)]
struct Run {
    run_id: String,
    family_id: String,
    prompt_set_sha256: String,
    output_sha256: String,
    context_tokens: u64,
    output_tokens: u64,
    decoding: String,
    machine: String,
    engine: String,
    engine_version: String,
    elapsed_ms: u64,
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn positive(s: &str, field: &str) -> Result<u64, String> {
    // Canonical decimal only: no sign, spaces, or leading zeros.
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || (s.len() > 1 && s.starts_with('0')) {
        return Err(format!("{field} is not a canonical positive integer: {s:?}"));
    }
    let v: u64 = s.parse().map_err(|_| format!("{field} out of range: {s:?}"))?;
    if v == 0 { return Err(format!("{field} must be positive")); }
    Ok(v)
}

fn label(s: &str, field: &str) -> Result<String, String> {
    if s.is_empty() || s.trim() != s || s.chars().any(|c| c.is_control()) {
        return Err(format!("{field} is empty or carries stray space or controls: {s:?}"));
    }
    Ok(s.to_string())
}

fn parse(input: &str) -> Result<Vec<Run>, String> {
    let mut lines = input.lines();
    match lines.next() {
        Some(h) if h == HEADER => {}
        _ => return Err("header does not match the exact expected header".into()),
    }
    let mut runs = Vec::new();
    let mut seen = HashSet::new();
    for (i, line) in lines.enumerate() {
        if line.is_empty() { return Err(format!("blank row at line {}", i + 2)); }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 11 {
            return Err(format!("line {} has {} fields, expected 11", i + 2, f.len()));
        }
        if !is_sha256(f[2]) { return Err(format!("line {} prompt_set_sha256 is not lowercase sha256", i + 2)); }
        if !is_sha256(f[3]) { return Err(format!("line {} output_sha256 is not lowercase sha256", i + 2)); }
        let run = Run {
            run_id: label(f[0], "run_id")?,
            family_id: label(f[1], "family_id")?,
            prompt_set_sha256: f[2].into(),
            output_sha256: f[3].into(),
            context_tokens: positive(f[4], "context_tokens")?,
            output_tokens: positive(f[5], "output_tokens")?,
            decoding: label(f[6], "decoding")?,
            machine: label(f[7], "machine")?,
            engine: label(f[8], "engine")?,
            engine_version: label(f[9], "engine_version")?,
            elapsed_ms: positive(f[10], "elapsed_ms")?,
        };
        if !seen.insert(run.run_id.clone()) {
            return Err(format!("duplicate run_id {:?}", run.run_id));
        }
        runs.push(run);
    }
    if runs.is_empty() { return Err("no data rows".into()); }
    Ok(runs)
}

fn comparable(a: &Run, b: &Run) -> bool {
    a.family_id == b.family_id
        && a.prompt_set_sha256 == b.prompt_set_sha256
        && a.output_sha256 == b.output_sha256
        && a.context_tokens == b.context_tokens
        && a.output_tokens == b.output_tokens
        && a.decoding == b.decoding
        && a.machine == b.machine
}

fn report(runs: &[Run]) -> Vec<String> {
    let mut out = Vec::new();
    for i in 0..runs.len() {
        for j in (i + 1)..runs.len() {
            let (a, b) = (&runs[i], &runs[j]);
            if comparable(a, b) {
                let verdict = match a.elapsed_ms.cmp(&b.elapsed_ms) {
                    std::cmp::Ordering::Less => format!("{} lower elapsed", a.run_id),
                    std::cmp::Ordering::Greater => format!("{} lower elapsed", b.run_id),
                    std::cmp::Ordering::Equal => "tie".to_string(),
                };
                out.push(format!(
                    "comparable\t{}\t{}\telapsed_ms {} vs {}\t{}\tengines {} {} / {} {}",
                    a.run_id, b.run_id, a.elapsed_ms, b.elapsed_ms, verdict,
                    a.engine, a.engine_version, b.engine, b.engine_version
                ));
            }
        }
    }
    out
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: same_answer_check FILE");
        return ExitCode::from(2);
    }
    let input = match std::fs::read_to_string(&args[1]) {
        Ok(s) => s,
        Err(e) => { eprintln!("refused: cannot read {}: {e}", args[1]); return ExitCode::from(1); }
    };
    match parse(&input) {
        Ok(runs) => {
            let rows = report(&runs);
            println!("runs {}\tcomparable_pairs {}", runs.len(), rows.len());
            for r in rows { println!("{r}"); }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("refused: {e}"); ExitCode::from(1) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const H1: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const H2: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const H3: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";
    fn row(id: &str, out: &str, machine: &str, ms: &str) -> String {
        format!("{id}\tfam\t{H1}\t{out}\t8192\t128\tgreedy\t{machine}\teng\t1.0\t{ms}")
    }
    fn doc(rows: &[String]) -> String { format!("{HEADER}\n{}\n", rows.join("\n")) }

    #[test] fn identical_answers_compare() {
        let r = parse(&doc(&[row("a", H2, "box", "1000"), row("b", H2, "box", "800")])).unwrap();
        let out = report(&r);
        assert_eq!(out.len(), 1);
        assert!(out[0].contains("b lower elapsed"));
    }
    #[test] fn differing_answers_never_compare() {
        let r = parse(&doc(&[row("a", H2, "box", "1000"), row("b", H3, "box", "10")])).unwrap();
        assert!(report(&r).is_empty());
    }
    #[test] fn differing_machine_never_compares() {
        let r = parse(&doc(&[row("a", H2, "box", "1000"), row("b", H2, "other", "10")])).unwrap();
        assert!(report(&r).is_empty());
    }
    #[test] fn tie_is_a_tie() {
        let r = parse(&doc(&[row("a", H2, "box", "500"), row("b", H2, "box", "500")])).unwrap();
        assert!(report(&r)[0].contains("\ttie\t"));
    }
    #[test] fn duplicate_run_refused() {
        assert!(parse(&doc(&[row("a", H2, "box", "1"), row("a", H2, "box", "2")])).is_err());
    }
    #[test] fn bad_hash_refused() {
        assert!(parse(&doc(&[row("a", "XYZ", "box", "1")])).is_err());
        assert!(parse(&doc(&[row("a", &H2.to_uppercase(), "box", "1")])).is_err());
    }
    #[test] fn zero_and_uncanonical_numbers_refused() {
        assert!(parse(&doc(&[row("a", H2, "box", "0")])).is_err());
        assert!(parse(&doc(&[row("a", H2, "box", "007")])).is_err());
        assert!(parse(&doc(&[row("a", H2, "box", "-5")])).is_err());
        assert!(parse(&doc(&[row("a", H2, "box", "1.5")])).is_err());
    }
    #[test] fn wrong_header_and_extra_field_refused() {
        assert!(parse("run_id\n").is_err());
        let extra = format!("{}\textra", row("a", H2, "box", "1"));
        assert!(parse(&doc(&[extra])).is_err());
    }
    #[test] fn empty_and_blank_refused() {
        assert!(parse(&format!("{HEADER}\n")).is_err());
        assert!(parse(&format!("{HEADER}\n\n")).is_err());
    }
    #[test] fn stray_space_label_refused() {
        assert!(parse(&doc(&[row("a", H2, " box", "1")])).is_err());
    }
}
