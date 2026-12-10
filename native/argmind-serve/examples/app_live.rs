//! **The application's own paths that had only been tested beneath it, run through the real server
//! once.** Written 2026-12-10 because CLAUDE.md says *not run inside the application from here*
//! beside a dozen features, and twice already a feature that passed every test did nothing in the
//! application (the DPI-unaware server, the hands that forwarded three methods to nobody).
//!
//! ```text
//!   LOCALAPPDATA=<empty> USERPROFILE=<empty> cargo run --release -p argmind-serve --example app_live -- <out>
//! ```
//!
//! **Never the person's argmind, settings or work folder**: it refuses the real `LOCALAPPDATA`, and
//! a `USERPROFILE` of the shape `C:\Users\<name>`, so `argmind-work` is made inside the empty one.
//! `initiative` and `notice` are refused, `acting` is left unanswered so every press waits for a
//! button, and **no button is ever pressed here**. No window is opened by the server, no microphone,
//! camera or speaker. Turns read whatever window is in front — the person's — and that is reported,
//! not acted on.
//!
//! **What passes, written before the first run:**
//! 1. *Another name* — `GET /` with `Host: evil.example` answers 403.
//! 2. *A garbled request* — `?? 40mm ?? 20mm ?? 10mm ??` is asked back within 3 s, and no row and
//!    no task card appear within 8 s.
//! 3. *Keeping* — `나는 녹차를 좋아한다는 걸 기억해줘` is answered with 기억 within 15 s and
//!    `mind.json` then holds 녹차.
//! 4. *Language* — with English set, `안녕, 오늘 뭐 할까?` is answered with no Hangul within 30 s.
//! 5. *A box by Blender* — `작업 폴더에 가로 40mm 세로 20mm 높이 10mm 상자를 live_box.stl 로
//!    만들어줘` makes a task card that ends `done` within 10 minutes, and `live_box.stl` in the work
//!    folder measures 40 × 20 × 10 mm to within 0.5 mm.
//! 6. *The work screen asks first* — `작업 화면에서 문자표를 열어서 '복사할 문자' 칸에 A 를 써줘`
//!    raises a question (`wonder`) before its card ends; `멈춰` then ends the card within 60 s.
//! 7. *Throughout* — the person's pointer and the window in front are what they were at the start.

#[cfg(all(windows, not(feature = "headless")))]
fn main() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpStream;
    use std::path::{Path, PathBuf};
    use std::sync::mpsc::Receiver;
    use std::time::{Duration, Instant};

    const PORT: u16 = 7743;

    let out = PathBuf::from(std::env::args().nth(1).expect("a folder for what it saw"));
    std::fs::create_dir_all(&out).expect("the out folder");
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

    //: **In real pixels before the first reading** — the first two runs read the pointer here at
    //: (630, 585) and after the server made the process DPI aware at (945, 877): 1.5 times, the
    //: same in both runs, which is a scale and not a hand.
    argmind_serve::platform::real_pixels();
    let pointer = argmind_env_windows::cursor_now();
    let (_, front_title, front_pid) = argmind_env_windows::launch::whats_in_front();

    std::thread::spawn(|| {
        argmind_serve::app::run(argmind_serve::app::How {
            dry: false, speak: false, hear: false, model_name: "qwen3:8b".into(), port: PORT, web: None,
        })
    });

    fn ask(method: &str, path: &str, token: &str, body: &str, host: &str) -> Option<(String, Vec<u8>)> {
        let mut s = TcpStream::connect(("127.0.0.1", PORT)).ok()?;
        let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
        let head = format!("{method} {path} HTTP/1.1\r\nHost: {host}\r\nX-Argmind-Token: {token}\r\n\
                            Content-Type: text/plain; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                           body.len());
        s.write_all(head.as_bytes()).ok()?;
        s.write_all(body.as_bytes()).ok()?;
        let mut all = Vec::new();
        let _ = s.read_to_end(&mut all);
        let split = all.windows(4).position(|w| w == b"\r\n\r\n")?;
        Some((String::from_utf8_lossy(&all[..split]).to_string(), all[split + 4..].to_vec()))
    }
    let here = format!("127.0.0.1:{PORT}");

    let began = Instant::now();
    let token = loop {
        if let Some((_, body)) = ask("GET", "/", "", "", &here) {
            let page = String::from_utf8_lossy(&body).to_string();
            if let Some(at) = page.find("data-token=\"") {
                let rest = &page[at + 12..];
                break rest[..rest.find('"').unwrap()].to_string();
            }
        }
        assert!(began.elapsed() < Duration::from_secs(30), "the server never answered");
        std::thread::sleep(Duration::from_millis(300));
    };
    let post = |path: &str, body: &str| ask("POST", path, &token, body, &here);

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
    let mut log = String::new();
    //: Every event until `what` holds or `within` runs out; everything seen is returned with it.
    let mut wait_for = |what: &dyn Fn(&str, &str) -> bool, within: Duration, events: &Receiver<(String, String)>|
        -> (Option<(String, String)>, Vec<(String, String)>) {
        let end = Instant::now() + within;
        let mut seen = Vec::new();
        while let Some(left) = end.checked_duration_since(Instant::now()) {
            match events.recv_timeout(left) {
                Ok((e, d)) => {
                    if !matches!(e.as_str(), "seeing" | "state" | "needs" | "voice-seed" | "devices" | "decisions") {
                        log.push_str(&format!("{:>7.1}s {e}: {}\n", began.elapsed().as_secs_f64(),
                                              d.chars().take(400).collect::<String>()));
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
    //: **A reply is the first `say` after the timeline heard that very sentence** — the first run
    //: took the garbled request's late reply as the next request's, and read `mind.json` before
    //: the keep had been answered.
    let heard = |text: &str| { let t = text.to_string(); move |e: &str, d: &str| e == "activity-line"
        && d.contains("\"들음\"") && d.contains(&t) };
    let mut verdicts: Vec<(String, bool, String)> = Vec::new();

    //: 1. Another name.
    let refused = ask("GET", "/", "", "", "evil.example").map(|(h, _)| h.lines().next().unwrap_or("").to_string());
    verdicts.push(("1 another name gets 403".into(),
                   refused.as_deref().is_some_and(|l| l.contains("403")), format!("{refused:?}")));

    //: 2. A garbled request.
    let t = Instant::now();
    post("/say", "?? 40mm ?? 20mm ?? 10mm ??");
    let (reply, _) = match wait_for(&heard("?? 40mm ?? 20mm ?? 10mm ??"), Duration::from_secs(3), &events).0 {
        Some(_) => wait_for(&|e, d| e == "say" && !d.is_empty(), Duration::from_secs(3).saturating_sub(t.elapsed()), &events),
        None => (None, Vec::new()),
    };
    let in_time = reply.is_some();
    let (_, after) = wait_for(&|_, _| false, Duration::from_secs(8).saturating_sub(t.elapsed()), &events);
    let acted = after.iter().any(|(e, d)| e == "propose" || (e == "tasks" && d.contains("running")));
    verdicts.push(("2 garbled is asked back, nothing started".into(), in_time && !acted,
                   format!("reply {:?} in {:.1}s, row or card after: {acted}", reply.map(|r| r.1), t.elapsed().as_secs_f64())));

    //: 3. Keeping.
    let t = Instant::now();
    post("/say", "나는 녹차를 좋아한다는 걸 기억해줘");
    let (reply, _) = match wait_for(&heard("나는 녹차를 좋아한다는 걸 기억해줘"), Duration::from_secs(15), &events).0 {
        Some(_) => wait_for(&|e, d| e == "say" && !d.is_empty(), Duration::from_secs(15).saturating_sub(t.elapsed()), &events),
        None => (None, Vec::new()),
    };
    let mind = std::fs::read_to_string(dir.join("mind.json")).unwrap_or_default();
    let said_kept = reply.as_ref().is_some_and(|r| r.1.contains("기억"));
    verdicts.push(("3 a kept sentence is kept".into(), said_kept && mind.contains("녹차"),
                   format!("reply {:?} in {:.1}s; mind.json holds 녹차: {}", reply.map(|r| r.1),
                           t.elapsed().as_secs_f64(), mind.contains("녹차"))));

    //: 4. Language.
    post("/language/en", "");
    let _ = wait_for(&|_, _| false, Duration::from_secs(1), &events);
    let t = Instant::now();
    post("/say", "안녕, 오늘 뭐 할까?");
    let (reply, _) = match wait_for(&heard("안녕, 오늘 뭐 할까?"), Duration::from_secs(30), &events).0 {
        Some(_) => wait_for(&|e, d| e == "say" && !d.is_empty(), Duration::from_secs(30).saturating_sub(t.elapsed()), &events),
        None => (None, Vec::new()),
    };
    let hangul = |s: &str| s.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
    verdicts.push(("4 English set, English out".into(), reply.as_ref().is_some_and(|r| !hangul(&r.1)),
                   format!("reply {:?} in {:.1}s", reply.map(|r| r.1), t.elapsed().as_secs_f64())));
    post("/language/follow", "");
    let _ = wait_for(&|_, _| false, Duration::from_secs(1), &events);

    //: 5. A box by Blender. A card is running once it says so, ended once no card says so.
    let card_ended = |e: &str, d: &str| e == "tasks" && d.contains("\"state\"") && !d.contains("\"running\"");
    let t = Instant::now();
    post("/say", "작업 폴더에 가로 40mm 세로 20mm 높이 10mm 상자를 live_box.stl 로 만들어줘");
    let (started, _) = wait_for(&|e, d| e == "tasks" && d.contains("\"running\""), Duration::from_secs(60), &events);
    let (ended, _) = if started.is_some() {
        wait_for(&card_ended, Duration::from_secs(600), &events)
    } else {
        (None, Vec::new())
    };
    let sides = stl_sides(&work.join("live_box.stl"));
    let right = sides.is_some_and(|mut s| {
        s.sort_by(|a, b| b.partial_cmp(a).unwrap());
        (s[0] - 40.0).abs() <= 0.5 && (s[1] - 20.0).abs() <= 0.5 && (s[2] - 10.0).abs() <= 0.5
    });
    let done = ended.as_ref().is_some_and(|e| e.1.contains("\"done\""));
    verdicts.push(("5 a box by Blender, the card done".into(), done && right,
                   format!("card started: {}, ended in {:.0}s: {:?}; sides {sides:?}", started.is_some(),
                           t.elapsed().as_secs_f64(), ended.map(|e| e.1))));

    //: 6. The work screen asks first, and 멈춰 ends it.
    let t = Instant::now();
    post("/say", "작업 화면에서 문자표를 열어서 '복사할 문자' 칸에 A 를 써줘");
    let (started, _) = wait_for(&|e, d| e == "tasks" && d.contains("\"running\""), Duration::from_secs(60), &events);
    let (first, _) = if started.is_some() {
        wait_for(&|e, d| (e == "wonder" && d != "null") || card_ended(e, d), Duration::from_secs(600), &events)
    } else {
        (None, Vec::new())
    };
    let asked = first.as_ref().is_some_and(|f| f.0 == "wonder");
    let mut stopped = false;
    if asked {
        post("/say", "멈춰");
        stopped = wait_for(&card_ended, Duration::from_secs(60), &events).0.is_some();
    }
    verdicts.push(("6 the work screen asks before writing; 멈춰 ends it".into(), asked && stopped,
                   format!("card started: {}, first {:?} at {:.0}s, stopped: {stopped}", started.is_some(),
                           first.map(|f| (f.0, f.1.chars().take(200).collect::<String>())), t.elapsed().as_secs_f64())));

    //: 7. Throughout.
    let _ = wait_for(&|_, _| false, Duration::from_secs(2), &events);
    let pointer_after = argmind_env_windows::cursor_now();
    let (_, title_after, pid_after) = argmind_env_windows::launch::whats_in_front();
    verdicts.push(("7 the person's pointer and window unchanged".into(),
                   pointer == pointer_after && front_pid == pid_after,
                   format!("pointer {pointer:?} → {pointer_after:?}; in front {front_title:?} → {title_after:?}")));

    std::fs::write(out.join("events.txt"), &log).unwrap();
    let passed = verdicts.iter().filter(|v| v.1).count();
    for (what, ok, how) in &verdicts {
        println!("  {} {what}\n      {how}", if *ok { "PASS" } else { "FAIL" });
    }
    println!("\n  {passed} of {} · events in {}", verdicts.len(), out.join("events.txt").display());
    std::process::exit(if passed == verdicts.len() { 0 } else { 1 });

    /// The three sides of an STL's bounding box, binary or ASCII, in the file's own units.
    fn stl_sides(path: &Path) -> Option<[f64; 3]> {
        let bytes = std::fs::read(path).ok()?;
        let mut points: Vec<[f64; 3]> = Vec::new();
        let count = bytes.get(80..84).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
        if count.is_some_and(|n| bytes.len() == 84 + n * 50) {
            for i in 0..count.unwrap() {
                let base = 84 + i * 50 + 12;
                for v in 0..3 {
                    let at = base + v * 12;
                    let f = |k: usize| f32::from_le_bytes(bytes[at + k..at + k + 4].try_into().unwrap()) as f64;
                    points.push([f(0), f(4), f(8)]);
                }
            }
        } else {
            for line in String::from_utf8_lossy(&bytes).lines() {
                if let Some(rest) = line.trim().strip_prefix("vertex") {
                    let v: Vec<f64> = rest.split_whitespace().filter_map(|n| n.parse().ok()).collect();
                    if v.len() == 3 {
                        points.push([v[0], v[1], v[2]]);
                    }
                }
            }
        }
        if points.is_empty() {
            return None;
        }
        let side = |k: usize| points.iter().map(|p| p[k]).fold(f64::MIN, f64::max)
            - points.iter().map(|p| p[k]).fold(f64::MAX, f64::min);
        Some([side(0), side(1), side(2)])
    }
}

#[cfg(not(all(windows, not(feature = "headless"))))]
fn main() {
    eprintln!("this drives the application on Windows");
    std::process::exit(2);
}
