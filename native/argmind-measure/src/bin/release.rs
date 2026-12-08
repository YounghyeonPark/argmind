//! **Before a release: does it still build and pass, and does it still do what it did.**
//!
//! The owner, 2026-12-08: *배포전에 문제없는지와 성능을 테스트할수 있으면 좋겠음.* Two halves,
//! run in this order because the second is worth nothing if the first fails:
//!
//! 1. **문제없는지** — what the pre-commit hook and CI run (the suite, the application with no
//!    environment, the Linux compile, the page compiled from its source), then the release build
//!    of the application and of every harness.
//! 2. **성능** — the harnesses behind the numbers in `CLAUDE.md`, run on the shipped models, each
//!    read off its `RESULT` line and held to `measure/release-bars.json`, which was written before
//!    this ran once. `--quick` runs the conversation's (about a quarter of an hour, estimated);
//!    the default adds the work model's, which take about an hour more (estimated from 148 s a
//!    complex task and 71 s a document).
//!
//! **What it will not do**: stop the argmind the person is running (it refuses and says so —
//! the release build would collide with it, and the models would share the card with it), run the
//! tests marked `#[ignore]` (they make WSL distros and open windows), or tag anything. A harness
//! whose `RESULT` line is missing is a failed check, never a skipped one: a check that cannot
//! read its number must not read green. Its records go to the report's folder through
//! `ARGMIND_RESULTS_INTO`, so the committed ones in `measure/` are neither overwritten nor in
//! the way.
//!
//! Everything goes to `measure/releases/<version>-<commit>-<date>/`: `report.md`, one log per
//! step, and every record a harness wrote. The exit code is 0 only when every step and every bar
//! passed.
//!
//!     cargo run --release -p argmind-measure --bin release              # everything
//!     cargo run --release -p argmind-measure --bin release -- --quick   # without the work model
//!     ... -- --no-build      # the harnesses only, on what is already built
//!     ... -- --no-models     # the first half only

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use serde_json::{Map, Value};

/// Every harness this check runs, by executable name.
const HARNESSES: [&str; 8] = ["choose", "talk", "saying-run", "routing", "tongues", "complex", "documents", "programs"];

struct Step {
    name: String,
    /// `None` is skipped, and a skip always carries its reason.
    ok: Option<bool>,
    note: String,
    seconds: f64,
}

struct Bar {
    harness: String,
    field: String,
    got: Option<f64>,
    want: String,
    ok: bool,
    why: String,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has = |f: &str| args.iter().any(|a| a == f);
    let (quick, build, models) = (has("--quick"), !has("--no-build"), !has("--no-models"));

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf();
    let native = root.join("native");
    let release = native.join("target").join("release");

    let version = std::fs::read_to_string(native.join("argmind-serve").join("Cargo.toml")).ok()
        .and_then(|t| t.lines().find(|l| l.starts_with("version")).map(|l| l.split('"').nth(1).unwrap_or("?").to_string()))
        .unwrap_or_else(|| "?".into());
    let sha = said(&root, "git", &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "?".into());
    //: Earlier reports are this check's own output, not a change to what would ship.
    let dirty: String = said(&root, "git", &["status", "--porcelain"]).unwrap_or_default().lines()
        .filter(|l| !l.contains("measure/releases/")).map(|l| format!("{l}\n")).collect();
    let day = today();
    let out = root.join("measure").join("releases").join(format!("{version}-{sha}-{day}{}",
        if quick { "-quick" } else { "" }));
    std::fs::create_dir_all(out.join("logs")).unwrap();
    let records = out.join("records");

    println!("\n  배포 전 검사 — argmind {version}, {sha}, {day}{}", if quick { " (빠르게)" } else { "" });
    println!("  기록: {}\n", out.display());

    let mut steps: Vec<Step> = Vec::new();
    let mut bars: Vec<Bar> = Vec::new();

    //: **Refused rather than worked around.** The person's argmind holds `target/release/argmind-app.exe`
    //: open, so the release build fails on it with *Access is denied*, and its models would share the
    //: card with the harnesses' and slow every number. Stopping it is the person's to do.
    if running("argmind-app.exe") {
        println!("  ** argmind 가 실행 중입니다. 끄고 다시 돌려 주세요 — 이 검사는 그것을 끄지 않습니다.");
        std::process::exit(2);
    }
    steps.push(Step {
        name: "깨끗한 작업 트리".into(),
        ok: Some(dirty.trim().is_empty()),
        note: if dirty.trim().is_empty() { "커밋되지 않은 변경 없음".into() } else {
            format!("커밋되지 않은 변경 {}개 — 배포될 것과 검사한 것이 다를 수 있음", dirty.lines().count())
        },
        seconds: 0.0,
    });

    if build {
        let cargo = |what: &[&str]| -> Vec<String> {
            let mut v = vec!["--manifest-path".to_string(), native.join("Cargo.toml").display().to_string()];
            v.splice(0..0, what.iter().map(|s| s.to_string()));
            v
        };
        steps.push(run_step(&out, "테스트 전체", &root, "cargo", &cargo(&["test"]), &[]));
        steps.push(run_step(&out, "환경 없이 빌드", &root, "cargo",
                            &cargo(&["test", "-p", "argmind-serve", "--features", "headless"]), &[]));
        let linux = said(&root, "rustup", &["target", "list", "--installed"])
            .is_some_and(|t| t.lines().any(|l| l.trim() == "x86_64-unknown-linux-gnu"));
        if linux {
            steps.push(run_step(&out, "리눅스용 컴파일", &root, "cargo",
                                &cargo(&["check", "--target", "x86_64-unknown-linux-gnu", "-p", "argmind-serve",
                                         "--no-default-features"]), &[]));
        } else {
            steps.push(skip("리눅스용 컴파일", "rustup target add x86_64-unknown-linux-gnu 가 없음"));
        }
        //: The page is `include_str!`d, so a TypeScript change that was not compiled ships the old
        //: page. CI checks this on a fresh clone; here it is the local `typescript`, never a fetch.
        let tsc = root.join("ui").join("node_modules").join("typescript").join("bin").join("tsc");
        if tsc.is_file() {
            let mut s = run_step(&out, "화면 코드가 원본과 같음", &root, "node",
                                 &[tsc.display().to_string(), "-p".into(), "ui".into()], &[]);
            if s.ok == Some(true) {
                let stale = said(&root, "git", &["status", "--porcelain", "--", "ui/dist"]).unwrap_or_default();
                if !stale.trim().is_empty() {
                    s.ok = Some(false);
                    s.note = format!("ui/dist 가 원본과 다름 — tsc 결과를 커밋해야 함: {}", stale.trim());
                }
            }
            steps.push(s);
        } else {
            steps.push(skip("화면 코드가 원본과 같음", "ui/node_modules 에 typescript 가 없음 (CI 가 검사함)"));
        }
        //: **The harnesses by name, never `--bins`.** This executable is one of argmind-measure's
        //: bins and is running; anything that relinks it — the page compiled a moment ago touches
        //: `ui/dist`, which `argmind-serve` includes — fails with *Access is denied*, which the first
        //: run of this check did.
        steps.push(run_step(&out, "배포용 빌드: 앱", &root, "cargo",
                            &cargo(&["build", "--release", "-p", "argmind-serve", "--bins"]), &[]));
        let mut named = vec!["build", "--release", "-p", "argmind-measure"];
        for exe in HARNESSES {
            named.extend(["--bin", exe]);
        }
        steps.push(run_step(&out, "배포용 빌드: 측정 도구", &root, "cargo", &cargo(&named), &[]));
        for exe in ["argmind-app.exe", "argmind.exe"] {
            if !release.join(exe).is_file() {
                steps.push(Step { name: format!("{exe} 있음"), ok: Some(false), note: "빌드 뒤에 없음".into(), seconds: 0.0 });
            }
        }
    }
    let built = steps.iter().all(|s| s.ok != Some(false) || s.name == "깨끗한 작업 트리");

    if models && !built {
        steps.push(skip("모델 측정", "빌드나 테스트가 실패해서 돌리지 않음"));
    } else if models {
        let host = argmind_env_ollama::OLLAMA;
        let mut ready = true;
        if !argmind_env_ollama::manage::awake(host) {
            steps.push(Step { name: "Ollama".into(), ok: Some(false), note: "응답하지 않음".into(), seconds: 0.0 });
            ready = false;
        } else {
            for m in if quick { vec!["qwen3:8b"] } else { vec!["qwen3:8b", "qwen3:14b"] } {
                if !argmind_env_ollama::manage::has(host, m) {
                    steps.push(Step { name: format!("모델 {m}"), ok: Some(false), note: "설치되지 않음".into(), seconds: 0.0 });
                    ready = false;
                }
            }
        }
        if ready {
            let written = std::fs::read_to_string(root.join("measure").join("release-bars.json"))
                .expect("measure/release-bars.json");
            let written: Value = serde_json::from_str(&written).expect("release-bars.json 를 읽지 못함");
            let mut harnesses: Vec<(&str, &str, Vec<&str>, Vec<(&str, &str)>)> = vec![
                ("choose", "choose", vec!["3"], vec![]),
                ("talk", "talk", vec!["2"], vec![]),
                ("saying", "saying-run", vec!["3"], vec![]),
                ("routing", "routing", vec!["--model"], vec![]),
                ("tongues", "tongues", vec!["--model"], vec![]),
            ];
            if !quick {
                //: As the application runs work: qwen3:14b with reasoning on (`complex work`).
                harnesses.push(("complex", "complex", vec!["qwen3:14b"], vec![("COMPLEX_THINK", "1")]));
                harnesses.push(("documents", "documents", vec!["qwen3:14b"], vec![]));
                harnesses.push(("programs", "programs", vec![], vec![]));
            }
            let sandbox = argmind_env_windows::workspace::sandbox_here(argmind_env_windows::workspace::SANDBOX);
            let programs = argmind_env_windows::programs::kicad_cli().is_some()
                && argmind_env_windows::programs::blender().is_some();
            for (name, exe, a, env) in harnesses {
                if (name == "complex" || name == "documents") && !sandbox {
                    steps.push(Step { name: format!("측정: {name}"), ok: Some(false),
                                      note: "작업 샌드박스(argmind-sandbox)가 없음".into(), seconds: 0.0 });
                    continue;
                }
                if name == "programs" && !programs {
                    steps.push(skip(&format!("측정: {name}"), "Blender 와 KiCad 가 둘 다 설치되어 있지 않음"));
                    continue;
                }
                let mut env: Vec<(String, String)> = env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
                env.push(("ARGMIND_RESULTS_INTO".into(), records.display().to_string()));
                let a: Vec<String> = a.iter().map(|s| s.to_string()).collect();
                let step = run_step(&out, &format!("측정: {name}"), &root,
                                    &release.join(format!("{exe}.exe")).display().to_string(), &a, &env);
                let log = std::fs::read_to_string(out.join("logs").join(log_name(&step.name))).unwrap_or_default();
                let found = result_in(&log, name);
                let mut step = step;
                if found.is_none() && step.ok == Some(true) {
                    step.ok = Some(false);
                    step.note = "RESULT 줄이 없음 — 숫자를 읽지 못한 검사는 통과가 아님".into();
                }
                for b in written["bars"].as_array().unwrap() {
                    if b["harness"] != name || (quick && b["full"] == true) {
                        continue;
                    }
                    bars.push(judge(b, found.as_ref()));
                }
                steps.push(step);
            }
        }
    } else {
        steps.push(skip("모델 측정", "--no-models"));
    }

    let failed_steps = steps.iter().filter(|s| s.ok == Some(false)).count();
    let failed_bars = bars.iter().filter(|b| !b.ok).count();
    let report = write_report(&version, &sha, &day, quick, &steps, &bars);
    std::fs::write(out.join("report.md"), &report).unwrap();
    println!("\n{report}");
    println!("  → {}", out.join("report.md").display());
    std::process::exit(if failed_steps + failed_bars == 0 { 0 } else { 1 });
}

/// A bar against what a harness found. A field that is missing fails, with *읽지 못함* as the number.
fn judge(b: &Value, found: Option<&Map<String, Value>>) -> Bar {
    let field = b["field"].as_str().unwrap().to_string();
    let num = |k: &str| found.and_then(|f| f.get(k)).and_then(Value::as_f64);
    let got = num(&field);
    let of = b["of"].as_str().and_then(num).map(|n| format!(" / {n}")).unwrap_or_default();
    let (want, ok) = if let Some(n) = b["at_least"].as_f64() {
        (format!("≥ {n}{of}"), got.is_some_and(|g| g >= n))
    } else if let Some(n) = b["at_most"].as_f64() {
        (format!("≤ {n}{of}"), got.is_some_and(|g| g <= n))
    } else if let Some(k) = b["at_least_all_of"].as_str() {
        let all = num(k);
        (format!("= 전부 ({})", all.map(|a| a.to_string()).unwrap_or("?".into())),
         got.is_some() && all.is_some() && got >= all)
    } else {
        ("기준을 읽지 못함".into(), false)
    };
    Bar { harness: b["harness"].as_str().unwrap().into(), field, got, want, ok,
          why: b["why"].as_str().unwrap_or("").into() }
}

/// The harness's `RESULT <name> {json}` line, with `[{code, ...}]` lists flattened to `code.field`.
fn result_in(log: &str, name: &str) -> Option<Map<String, Value>> {
    let prefix = format!("RESULT {name} ");
    let line = log.lines().rev().find(|l| l.starts_with(&prefix))?;
    let v: Value = serde_json::from_str(&line[prefix.len()..]).ok()?;
    let mut flat = Map::new();
    for (k, v) in v.as_object()? {
        match v {
            Value::Array(items) if items.iter().all(|i| i.get("code").is_some()) => {
                for i in items {
                    let code = i["code"].as_str().unwrap_or("?");
                    for (f, x) in i.as_object().unwrap() {
                        if f != "code" {
                            flat.insert(format!("{code}.{f}"), x.clone());
                        }
                    }
                }
            }
            Value::Bool(b) => { flat.insert(k.clone(), Value::from(*b as u8)); }
            _ => { flat.insert(k.clone(), v.clone()); }
        }
    }
    Some(flat)
}

fn skip(name: &str, why: &str) -> Step {
    Step { name: name.into(), ok: None, note: why.into(), seconds: 0.0 }
}

fn log_name(step: &str) -> String {
    let s: String = step.chars().map(|c| if c.is_alphanumeric() { c } else { '-' }).collect();
    format!("{}.txt", s.trim_matches('-'))
}

/// Runs a command, showing its output as it comes and keeping all of it in the step's log.
fn run_step(out: &Path, name: &str, dir: &Path, program: &str, args: &[String], env: &[(String, String)]) -> Step {
    println!("  ── {name}");
    let began = Instant::now();
    let log = Arc::new(Mutex::new(std::fs::File::create(out.join("logs").join(log_name(name))).unwrap()));
    let mut c = Command::new(program);
    c.args(args).current_dir(dir).stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in env {
        c.env(k, v);
    }
    let mut child = match c.spawn() {
        Ok(ch) => ch,
        Err(e) => return Step { name: name.into(), ok: Some(false), note: format!("{program} 를 시작하지 못함: {e}"),
                                seconds: 0.0 },
    };
    let pipe = |r: Box<dyn std::io::Read + Send>, log: Arc<Mutex<std::fs::File>>, loud: bool| {
        std::thread::spawn(move || {
            for line in BufReader::new(r).lines().map_while(Result::ok) {
                if loud {
                    println!("     {line}");
                }
                let _ = writeln!(log.lock().unwrap(), "{line}");
            }
        })
    };
    //: cargo writes its progress to stderr, a harness its findings to stdout: show the harness,
    //: keep both. A failure prints the log's tail either way.
    let shows = !program.ends_with("cargo") && program != "node";
    let a = pipe(Box::new(child.stdout.take().unwrap()), log.clone(), shows);
    let b = pipe(Box::new(child.stderr.take().unwrap()), log.clone(), false);
    let status = child.wait();
    let _ = (a.join(), b.join());
    let seconds = began.elapsed().as_secs_f64();
    let ok = status.as_ref().is_ok_and(|s| s.success());
    let note = match &status {
        Ok(s) if s.success() => "통과".to_string(),
        Ok(s) => format!("실패 (종료 코드 {}) — logs/{}", s.code().map(|c| c.to_string()).unwrap_or("?".into()), log_name(name)),
        Err(e) => format!("기다리지 못함: {e}"),
    };
    if !ok {
        let text = std::fs::read_to_string(out.join("logs").join(log_name(name))).unwrap_or_default();
        let tail: Vec<&str> = text.lines().rev().take(25).collect();
        for l in tail.iter().rev() {
            println!("     {l}");
        }
    }
    println!("     {} {:.0}초", if ok { "통과" } else { "실패" }, seconds);
    Step { name: name.into(), ok: Some(ok), note, seconds }
}

fn write_report(version: &str, sha: &str, day: &str, quick: bool, steps: &[Step], bars: &[Bar]) -> String {
    let mut r = String::new();
    let failed = steps.iter().filter(|s| s.ok == Some(false)).count() + bars.iter().filter(|b| !b.ok).count();
    r.push_str(&format!("# 배포 전 검사 — argmind {version} ({sha}), {day}{}\n\n",
                        if quick { ", 빠르게 (작업 모델 측정 없음)" } else { "" }));
    r.push_str(&format!("**{}**\n\n", if failed == 0 { "모두 통과".to_string() } else { format!("실패 {failed}개") }));
    r.push_str("## 문제없는지\n\n| 단계 | 결과 | 시간 | 내용 |\n|---|---|---|---|\n");
    for s in steps {
        r.push_str(&format!("| {} | {} | {:.0}초 | {} |\n", s.name,
                            match s.ok { Some(true) => "통과", Some(false) => "**실패**", None => "건너뜀" },
                            s.seconds, s.note.replace('|', "/")));
    }
    if !bars.is_empty() {
        r.push_str("\n## 성능 — 돌리기 전에 적어 둔 기준 (`measure/release-bars.json`)\n\n");
        r.push_str("모두 측정값이고, 각 측정 도구를 한 번 돌린 것입니다(반복이 있는 도구는 반복 중 가장 나쁜 값).\n\n");
        r.push_str("| 측정 | 항목 | 나온 값 | 기준 | 결과 | 기준의 근거 |\n|---|---|---|---|---|---|\n");
        for b in bars {
            r.push_str(&format!("| {} | {} | {} | {} | {} | {} |\n", b.harness, b.field,
                                b.got.map(|g| if g.fract() == 0.0 { format!("{g}") } else { format!("{g:.2}") })
                                    .unwrap_or_else(|| "읽지 못함".into()),
                                b.want, if b.ok { "통과" } else { "**실패**" }, b.why.replace('|', "/")));
        }
    }
    r.push_str("\n하지 않은 것: `#[ignore]` 테스트(WSL 배포판을 만들거나 창을 엶), 실행 중인 앱 안에서의 확인, \
                음성·카메라. 기준을 바꿀 때는 그 이유와 함께 따로 커밋합니다.\n");
    r
}

/// The first line a command printed, or `None` if it could not run or failed.
fn said(dir: &Path, program: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(program).args(args).current_dir(dir).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn running(image: &str) -> bool {
    said(Path::new("."), "tasklist", &["/FI", &format!("IMAGENAME eq {image}"), "/NH"])
        .is_some_and(|t| t.to_ascii_lowercase().contains(&image.to_ascii_lowercase()))
}

/// Today as `YYYY-MM-DD`, from the clock and no dependency (Howard Hinnant's civil-from-days).
fn today() -> String {
    let days = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64
                + 9 * 3600) / 86_400; // the owner's day, KST
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    format!("{y:04}-{m:02}-{d:02}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_number_that_is_not_there_fails_its_bar() {
        let bar = json!({"harness": "choose", "field": "right", "at_least": 19, "why": ""});
        assert!(!judge(&bar, None).ok, "no RESULT line read as a pass");
        let found = result_in("RESULT choose {\"declined\": 7}", "choose").unwrap();
        assert!(!judge(&bar, Some(&found)).ok, "a missing field read as a pass");
        let found = result_in("noise\nRESULT choose {\"right\": 19}\n", "choose").unwrap();
        assert!(judge(&bar, Some(&found)).ok);
        assert!(result_in("RESULT talk {\"right\": 30}", "choose").is_none(), "another harness's line was read");
    }

    #[test]
    fn bars_hold_in_both_directions() {
        let found = result_in("RESULT saying {\"leaked\": 8, \"kept\": 5, \"control\": 6}", "saying").unwrap();
        let most = json!({"harness": "saying", "field": "leaked", "at_most": 7, "why": ""});
        let all = json!({"harness": "saying", "field": "kept", "at_least_all_of": "control", "why": ""});
        assert!(!judge(&most, Some(&found)).ok);
        assert!(!judge(&all, Some(&found)).ok);
        let found = result_in("RESULT saying {\"leaked\": 7, \"kept\": 6, \"control\": 6}", "saying").unwrap();
        assert!(judge(&most, Some(&found)).ok && judge(&all, Some(&found)).ok);
    }

    #[test]
    fn a_language_list_is_read_by_its_code() {
        let found = result_in(r#"RESULT tongues {"of": 69, "languages": [{"code": "en", "right": 62}, {"code": "ja", "right": 68}]}"#,
                              "tongues").unwrap();
        let en = json!({"harness": "tongues", "field": "en.right", "at_least": 63, "why": ""});
        let ja = json!({"harness": "tongues", "field": "ja.right", "at_least": 63, "why": ""});
        assert!(!judge(&en, Some(&found)).ok);
        assert!(judge(&ja, Some(&found)).ok);
    }

    #[test]
    fn every_bar_written_names_a_harness_this_check_runs() {
        let written: Value = serde_json::from_str(include_str!("../../../../measure/release-bars.json")).unwrap();
        for b in written["bars"].as_array().unwrap() {
            let h = b["harness"].as_str().unwrap();
            let exe = if h == "saying" { "saying-run" } else { h };
            assert!(HARNESSES.contains(&exe), "{h} has a bar and is never run");
            assert!(b["at_least"].is_number() || b["at_most"].is_number() || b["at_least_all_of"].is_string(), "{b}");
        }
    }
}
