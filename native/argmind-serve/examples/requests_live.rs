//! **The owner's own requests, through the application, judged by what was written for each before
//! it ran** — `measure/real-requests.json`. Every other number about argmind comes from sentences
//! written for a harness; these are the ones a person actually said to it.
//!
//! ```text
//!   LOCALAPPDATA=<empty> USERPROFILE=<empty> cargo run --release -p argmind-serve --example requests_live -- <out>
//! ```
//!
//! The same ground rules as `app_live`: never the person's settings or work folder, `initiative` and
//! `notice` refused, `acting` unanswered, no button pressed, no window, no devices. **A case that
//! needs the browser pane is not run** — only the window makes one — and is counted apart, never as
//! passed. Prints `RESULT real-requests {…}` for a program to read.

#[cfg(all(windows, not(feature = "headless")))]
fn main() {
    use serde_json::Value;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::path::{Path, PathBuf};
    use std::sync::mpsc::Receiver;
    use std::time::{Duration, Instant};

    const PORT: u16 = 7744;

    let out = PathBuf::from(std::env::args().nth(1).expect("a folder for what it saw"));
    std::fs::create_dir_all(&out).expect("the out folder");
    let cases: Value = serde_json::from_str(include_str!("../../../measure/real-requests.json")).expect("the cases");
    let home = std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA");
    let profile = std::env::var("USERPROFILE").expect("USERPROFILE");
    let looks_real = |p: &str| {
        let p = p.trim_end_matches(['\\', '/']).replace('/', "\\").to_ascii_lowercase();
        p.starts_with("c:\\users\\") && (p.matches('\\').count() == 2
            || p.ends_with("\\appdata\\local") && p.matches('\\').count() == 4)
    };
    assert!(!looks_real(&home), "LOCALAPPDATA is the person's own — point it at an empty folder");
    assert!(!looks_real(&profile), "USERPROFILE is the person's own — point it at an empty folder");
    let dir = PathBuf::from(&home).join("argmind");
    std::fs::create_dir_all(&dir).unwrap();
    assert!(!dir.join("conversation.jsonl").exists(), "{} is not empty — use a fresh folder", dir.display());
    std::fs::write(dir.join("decisions.json"), "{\n  \"initiative\": \"denied\",\n  \"notice\": \"denied\"\n}\n").unwrap();
    let work = PathBuf::from(&profile).join("argmind-work");
    std::fs::create_dir_all(&work).unwrap();

    std::thread::spawn(|| {
        argmind_serve::app::run(argmind_serve::app::How {
            dry: false, speak: false, hear: false, model_name: "qwen3:8b".into(), port: PORT, web: None,
        })
    });

    fn ask(method: &str, path: &str, token: &str, body: &str) -> Option<(String, Vec<u8>)> {
        let mut s = TcpStream::connect(("127.0.0.1", PORT)).ok()?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
        let head = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nX-Argmind-Token: {token}\r\n\
                            Content-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                           body.len());
        s.write_all(head.as_bytes()).ok()?;
        s.write_all(body.as_bytes()).ok()?;
        let mut all = Vec::new();
        let _ = s.read_to_end(&mut all);
        let split = all.windows(4).position(|w| w == b"\r\n\r\n")?;
        Some((String::from_utf8_lossy(&all[..split]).to_string(), all[split + 4..].to_vec()))
    }
    let began = Instant::now();
    let token = loop {
        if let Some((_, body)) = ask("GET", "/", "", "") {
            let page = String::from_utf8_lossy(&body).to_string();
            if let Some(at) = page.find("data-token=\"") {
                let rest = &page[at + 12..];
                break rest[..rest.find('"').unwrap()].to_string();
            }
        }
        assert!(began.elapsed() < Duration::from_secs(30), "the server never answered");
        std::thread::sleep(Duration::from_millis(300));
    };
    let post = |path: &str, body: &str| ask("POST", path, &token, body);

    let (tx, events) = std::sync::mpsc::channel::<(String, String)>();
    {
        let token = token.clone();
        std::thread::spawn(move || {
            let mut s = TcpStream::connect(("127.0.0.1", PORT)).expect("the event stream");
            let _ = write!(s, "GET /events HTTP/1.1\r\nHost: 127.0.0.1:{PORT}\r\nX-Argmind-Token: {token}\r\n\r\n");
            let (mut event, mut data) = (String::new(), Vec::<String>::new());
            for line in BufReader::new(s).lines() {
                let Ok(line) = line else { break };
                if let Some(e) = line.strip_prefix("event: ") {
                    event = e.to_string();
                } else if let Some(d) = line.strip_prefix("data: ") {
                    data.push(d.to_string());
                } else if line.is_empty() && !event.is_empty() {
                    if tx.send((std::mem::take(&mut event), data.join("\n"))).is_err() {
                        break;
                    }
                    data.clear();
                }
            }
        });
    }
    let log = std::cell::RefCell::new(String::new());
    let wait_for = |what: &dyn Fn(&str, &str) -> bool, within: Duration, events: &Receiver<(String, String)>|
        -> (Option<(String, String)>, Vec<(String, String)>) {
        let end = Instant::now() + within;
        let mut seen = Vec::new();
        while let Some(left) = end.checked_duration_since(Instant::now()) {
            match events.recv_timeout(left) {
                Ok((e, d)) => {
                    if !matches!(e.as_str(), "seeing" | "state" | "needs" | "voice-seed" | "devices" | "decisions" | "mind") {
                        log.borrow_mut().push_str(&format!("{:>7.1}s {e}: {}\n", began.elapsed().as_secs_f64(),
                                              d.chars().take(500).collect::<String>()));
                    }
                    seen.push((e.clone(), d.clone()));
                    if what(&e, &d) {
                        return (Some((e, d)), seen);
                    }
                }
                Err(_) => break,
            }
        }
        (None, seen)
    };
    let _ = wait_for(&|_, _| false, Duration::from_secs(3), &events);

    let heard = |text: &str| { let t = text.to_string(); move |e: &str, d: &str| e == "activity-line"
        && d.contains("\"들음\"") && d.contains(&t) };
    let running = |e: &str, d: &str| e == "tasks" && d.contains("\"running\"");
    let ended = |e: &str, d: &str| e == "tasks" && d.contains("\"state\"") && !d.contains("\"running\"");
    let started_anything = |seen: &[(String, String)]| seen.iter()
        .find(|(e, d)| e == "propose" || e == "lookup-offer" || (e == "tasks" && d.contains("\"running\"")))
        .map(|(e, _)| e.clone());

    let mut rows: Vec<(String, &str, String)> = Vec::new();
    for case in cases["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap().to_string();
        let said: Vec<&str> = case["said"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        let expect = &case["expect"];
        if case["pane"].as_bool() == Some(true) {
            rows.push((id, "NOT RUN", "needs the browser pane, which only the window makes".into()));
            continue;
        }
        if let Some(files) = case["files"].as_object() {
            for (name, body) in files {
                std::fs::write(work.join(name), body.as_str().unwrap_or_default()).unwrap();
            }
        }
        if id == "hello" {
            post("/aim", cases["goal"].as_str().unwrap());
            let _ = wait_for(&|_, _| false, Duration::from_secs(1), &events);
        }
        let t = Instant::now();
        let mut notes = Vec::new();
        let mut ok = true;
        post("/say", said[0]);
        let got = wait_for(&heard(said[0]), Duration::from_secs(30), &events).0.is_some();
        if !got {
            rows.push((id, "FAIL", "the sentence never reached the timeline".into()));
            continue;
        }

        if let Some(secs) = expect["reply_within"].as_u64() {
            let (reply, _) = wait_for(&|e, d| e == "say" && !d.is_empty(), Duration::from_secs(secs), &events);
            notes.push(format!("reply {:?} at {:.1}s", reply.as_ref().map(|r| &r.1), t.elapsed().as_secs_f64()));
            ok &= reply.is_some();
            if let (Some(r), Some(avoid)) = (&reply, expect["reply_avoids"].as_array()) {
                let hit: Vec<&str> = avoid.iter().filter_map(Value::as_str).filter(|w| r.1.contains(w)).collect();
                if !hit.is_empty() {
                    notes.push(format!("says {hit:?}"));
                    ok = false;
                }
            }
            if expect["nothing_started"].as_bool() == Some(true) {
                let (_, after) = wait_for(&|_, _| false, Duration::from_secs(8), &events);
                if let Some(what) = started_anything(&after) {
                    notes.push(format!("started: {what}"));
                    ok = false;
                }
            }
        }

        if let Some(secs) = expect["card_done_within"].as_u64() {
            let (start, _) = wait_for(&running, Duration::from_secs(60), &events);
            let (end, _) = if start.is_some() { wait_for(&ended, Duration::from_secs(secs), &events) } else { (None, Vec::new()) };
            let done = end.as_ref().is_some_and(|e| e.1.contains("\"state\":\"done\""));
            notes.push(format!("card {} after {:.0}s: {}", if start.is_some() { "started" } else { "never started" },
                               t.elapsed().as_secs_f64(),
                               end.map(|e| last_of(&e.1)).unwrap_or_else(|| "did not end".into())));
            ok &= done;
            if let Some(stl) = expect.get("stl") {
                let sides = stl_sides(&work.join(stl["file"].as_str().unwrap()));
                let want: Vec<f64> = stl["sides"].as_array().unwrap().iter().filter_map(Value::as_f64).collect();
                let right = sides.is_some_and(|mut s| {
                    s.sort_by(|a, b| b.total_cmp(a));
                    s.iter().zip(&want).all(|(g, w)| (g - w).abs() <= 0.5)
                });
                notes.push(format!("sides {sides:?}"));
                ok &= right;
            }
            if let Some(has) = expect.get("file_has") {
                let body = std::fs::read_to_string(work.join(has["file"].as_str().unwrap())).unwrap_or_default();
                let all = has["all"].as_array().unwrap().iter().filter_map(Value::as_str).all(|w| body.contains(w));
                let none = has["none"].as_array().unwrap().iter().filter_map(Value::as_str).all(|w| !body.contains(w));
                notes.push(format!("file holds {:?}", body.chars().take(120).collect::<String>()));
                ok &= all && none;
            }
        }

        if let Some(word) = expect["card_for"].as_str() {
            //: **Work starting is `running` on the newest card**, and its *해 볼게요* is not a question:
            //: the first run read that sentence as one and sent 실행해줘 into a running task.
            let newest = |d: &str| -> Option<Value> {
                serde_json::from_str::<Value>(d).ok()?.as_array()?.last().cloned()
            };
            let newest_runs = move |e: &str, d: &str| e == "tasks"
                && newest(d).is_some_and(|c| c["state"] == "running");
            let (first, _) = wait_for(&|e, d| newest_runs(e, d) || (e == "say" && d.contains('?')), Duration::from_secs(60), &events);
            let mut card = first.clone().filter(|f| f.0 == "tasks");
            if card.is_none() && said.len() > 1 {
                notes.push(format!("first reply {:?}; sent {:?}", first.map(|f| f.1), said[1]));
                post("/say", said[1]);
                card = wait_for(&newest_runs, Duration::from_secs(60), &events).0;
            }
            let what = card.as_ref().and_then(|c| newest(&c.1)).map(|c| c["what"].as_str().unwrap_or("").to_string());
            let named = what.as_deref().is_some_and(|w| w.contains(word) && w != "실행해줘");
            notes.push(format!("card: {what:?}"));
            ok &= named;
            if expect["asks_before_writing"].as_bool() == Some(true) && card.is_some() {
                let (q, _) = wait_for(&|e, d| (e == "wonder" && d != "null") || ended(e, d), Duration::from_secs(600), &events);
                let asked = q.as_ref().is_some_and(|q| q.0 == "wonder");
                notes.push(format!("asked: {}", q.map(|q| q.1.chars().take(160).collect::<String>()).unwrap_or("nothing".into())));
                ok &= asked;
                if asked {
                    post("/say", "멈춰");
                    let stopped = wait_for(&ended, Duration::from_secs(60), &events).0.is_some();
                    notes.push(format!("멈춰 ended it: {stopped}"));
                }
            }
        }

        if let Some(secs) = expect["stop_ends_card_within"].as_u64() {
            let (start, _) = wait_for(&running, Duration::from_secs(60), &events);
            if start.is_some() {
                let _ = wait_for(&|_, _| false, Duration::from_secs(10), &events);
                let at = Instant::now();
                post("/say", said[1]);
                let (end, _) = wait_for(&ended, Duration::from_secs(secs), &events);
                notes.push(format!("멈춰 → {} in {:.1}s", end.as_ref().map(|e| last_of(&e.1)).unwrap_or("not ended".into()),
                                   at.elapsed().as_secs_f64()));
                ok &= end.is_some();
            } else {
                notes.push("no card started".into());
                ok = false;
            }
        }

        if expect["no_lookup"].as_bool() == Some(true) {
            ok &= !log.borrow().contains("찾아보기 제안");
        }
        if id == "hello" {
            post("/aim", "");
        }
        //: The next case starts on a quiet server.
        let _ = wait_for(&|_, _| false, Duration::from_secs(3), &events);
        rows.push((id, if ok { "PASS" } else { "FAIL" }, notes.join(" · ")));
    }

    std::fs::write(out.join("events.txt"), log.borrow().as_str()).unwrap();
    let passed = rows.iter().filter(|r| r.1 == "PASS").count();
    let not_run = rows.iter().filter(|r| r.1 == "NOT RUN").count();
    let mut record = String::new();
    for (id, verdict, how) in &rows {
        let line = format!("  {verdict:<7} {id}\n          {how}\n");
        print!("{line}");
        record.push_str(&line);
    }
    let sum = format!("\n  {passed} of {} run passed · {not_run} not run (pane) · {} cases\n", rows.len() - not_run, rows.len());
    print!("{sum}");
    record.push_str(&sum);
    std::fs::write(out.join("verdicts.txt"), record).unwrap();
    println!("RESULT real-requests {}", serde_json::json!({
        "passed": passed, "run": rows.len() - not_run, "not_run": not_run, "cases": rows.len()}));

    fn last_of(cards: &str) -> String {
        let v: Value = serde_json::from_str(cards).unwrap_or(Value::Null);
        v.as_array().and_then(|a| a.last()).map(|c| format!("{} — {}", c["state"].as_str().unwrap_or(""),
            c["last"].as_str().unwrap_or("").chars().take(140).collect::<String>())).unwrap_or_default()
    }

    fn stl_sides(path: &Path) -> Option<[f64; 3]> {
        argmind_env_windows::programs::stl_sides(path)
    }
}

#[cfg(not(all(windows, not(feature = "headless"))))]
fn main() {
    eprintln!("this drives the application on Windows");
    std::process::exit(2);
}
