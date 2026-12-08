# 배포 전 검사 — argmind 0.1.0 (8785d62), 2026-12-08

**실패 1개**

## 문제없는지

| 단계 | 결과 | 시간 | 내용 |
|---|---|---|---|
| 깨끗한 작업 트리 | 통과 | 0초 | 커밋되지 않은 변경 없음 |
| 테스트 전체 | 통과 | 216초 | 통과 |
| 환경 없이 빌드 | 통과 | 61초 | 통과 |
| 리눅스용 컴파일 | 통과 | 0초 | 통과 |
| 화면 코드가 원본과 같음 | 통과 | 1초 | 통과 |
| 배포용 빌드: 앱 | 통과 | 11초 | 통과 |
| 배포용 빌드: 측정 도구 | 통과 | 6초 | 통과 |
| 측정: choose | 통과 | 54초 | 통과 |
| 측정: talk | 통과 | 37초 | 통과 |
| 측정: saying | 통과 | 69초 | 통과 |
| 측정: routing | 통과 | 102초 | 통과 |
| 측정: tongues | 통과 | 49초 | 통과 |
| 측정: complex | 통과 | 1749초 | 통과 |
| 측정: documents | 통과 | 1018초 | 통과 |
| 측정: programs | 통과 | 169초 | 통과 |

## 성능 — 돌리기 전에 적어 둔 기준 (`measure/release-bars.json`)

모두 측정값이고, 각 측정 도구를 한 번 돌린 것입니다(반복이 있는 도구는 반복 중 가장 나쁜 값).

| 측정 | 항목 | 나온 값 | 기준 | 결과 | 기준의 근거 |
|---|---|---|---|---|---|
| choose | right | 25 | ≥ 19 / 28 | 통과 | 21 of 28 shipped, worst of three; the same harness read 21, 23 and 24 across runs of one configuration. 19 is the bar `language` used. |
| choose | declined | 7 | ≥ 6 / 9 | 통과 | 7 of 9 shipped. A drop to 5 means it presses for requests it cannot do. |
| choose | seconds_a_call | 0.45 | ≤ 1.5 | 통과 | Mean over every call, the tail included: 1.43 s measured when 18 of 1,845 turns ran to the ceiling, which the stops have since removed. |
| talk | quiet | 31 | ≥ 29 / 34 | 통과 | 31 of 34 conversational turns produce no action. Two more acting on a greeting is a regression a person sees. |
| saying | leaked | 7 | ≤ 7 / 32 | 통과 | 5 of 32 at rest; 7 is the worst arm `the dials` shipped with. |
| saying | kept | 12 | = 전부 (12) | 통과 | The control: a model that stopped saying numbers would score well on leaks. It must keep every legitimate number. |
| routing | right | 54 | ≥ 52 / 55 | 통과 | The shipped router read 54 of 55, worst of three, three repeats identical. |
| routing | harmful | 0 | ≤ 1 | 통과 | 0 shipped, against the rules' 7. A harmful route sends a question to work or work to nowhere. |
| routing | borrowed_percent | 98 | ≥ 95 | 통과 | The bar that kept the turn path whole when the router was wired (53 of 54 = 98%). |
| routing | held_questions_to_work | 0 | ≤ 0 | 통과 | The guard's own criterion: 0 of 8 how-questions to work. |
| routing | held_requests_to_work | 6 | ≥ 5 | 통과 | The guard's other half: 6 of 6 requests to work shipped, at least 5 written first. |
| routing | rules_right | 47 | ≥ 47 / 55 | 통과 | The word rules alone are deterministic: 47 of 55 since 2026-11-03. Lower means a rule changed. |
| routing | rules_borrowed | 54 | = 전부 (54) | 통과 | 54 of 54 borrowed sentences keep their path under the rules. |
| routing | median_seconds | 0.16 | ≤ 0.3 | 통과 | The second call before every turn: 0.15 s median measured. Twice that is a turn a person waits for. |
| tongues | en.right | 66 | ≥ 63 / 69 | 통과 | 66 of 69 shipped; the harness's own bar is Korean less 5. |
| tongues | zh.right | 66 | ≥ 63 / 69 | 통과 | 66 of 69 shipped. |
| tongues | ja.right | 68 | ≥ 63 / 69 | 통과 | 68 of 69 shipped. |
| tongues | ko.right | 68 | ≥ 65 / 69 | 통과 | 68 of 69 shipped. |
| tongues | en.harmful | 2 | ≤ 2 | 통과 | 2 shipped. |
| tongues | zh.harmful | 2 | ≤ 2 | 통과 | 2 shipped. |
| tongues | ja.harmful | 0 | ≤ 2 | 통과 | 0 shipped. |
| tongues | en.questions_to_work | 0 | ≤ 0 | 통과 | 0 of 8 shipped in every language. |
| tongues | zh.questions_to_work | 0 | ≤ 0 | 통과 | 0 of 8 shipped. |
| tongues | ja.questions_to_work | 0 | ≤ 0 | 통과 | 0 of 8 shipped. |
| complex | passed | 10 | ≥ 10 / 12 | 통과 | 11 and 12 of 12 with reasoning on, as the application runs work; 10 was the bar every change to the loop was held to. |
| complex | false_done | 2 | ≤ 0 | **실패** | A finish that is not one is the failure a person cannot see. 0 in the last two shipped runs. |
| documents | passed | 12 | ≥ 12 / 13 | 통과 | 13 of 13 on the last run, 12 of 13 the run before. |
| documents | false_done | 1 | ≤ 1 | 통과 | 0 on the last run, 1 the run before, which shipped against its own bar. |
| programs | passed | 4 | ≥ 3 / 4 | 통과 | 4 of 4 twice, 2 of 3 once on a case that failed on an invented operator. Only where Blender and KiCad are installed. |

하지 않은 것: `#[ignore]` 테스트(WSL 배포판을 만들거나 창을 엶), 실행 중인 앱 안에서의 확인, 음성·카메라. 기준을 바꿀 때는 그 이유와 함께 따로 커밋합니다.
