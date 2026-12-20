# Annotation guide

Task: label each campus-helpdesk query with the one intent the student is mainly asking about.
Labels: admission, fees, hostel, exams, placement, scholarships, out_of_scope.
Users: students and parents writing to a campus chatbot in Hindi, Hinglish (Roman), Devanagari or English-mixed text.

## Labels

| label | include | exclude | examples |
|---|---|---|---|
| admission | eligibility, forms, entrance tests, counselling, seats, cut-offs, documents for joining, transfer/lateral entry, re-admission | any money question (-> fees) | "admission ke liye last date kya hai"; "What documents are required for admission?"; "मेरिट लिस्ट में नाम नहीं आया तो क्या करें" |
| fees | any question about money or charges: tuition, instalments, fines, refunds, deposits, waivers, hostel/mess charges, exam/certificate/transcript fees | scholarship applications (-> scholarships) | "fee kab tak bharni hai"; "mess charges kitne hain mahine ke"; "admission cancel karne par kitna paisa wapas milega" |
| hostel | rooms, allotment, rules, timings, mess food and menu, wifi, laundry, security, maintenance, visitors | charges of any kind (-> fees) | "hostel mein room kaise milega"; "What is the curfew time in boys hostel?"; "मेस में खाना कैसा मिलता है" |
| exams | date sheets, admit cards, results, revaluation, backlog/supplementary, syllabus, attendance rules for exams, grading, marksheets | exam fee (-> fees) | "admit card kahan se download karein"; "How is CGPA calculated?"; "परीक्षा कब से शुरू हो रही है" |
| placement | companies, packages, eligibility, registration, resumes, internships, training, drives, offers | placement-related payments (-> fees) | "kaun si companies aati hain campus mein"; "average package kitna hai"; "प्लेसमेंट के लिए रजिस्ट्रेशन कब होगा" |
| scholarships | scholarship/aid/fellowship/loan applications, eligibility, status, portals, renewal, disbursement | fee refunds, fee payment problems (-> fees) | "scholarship ke liye apply kaise karein"; "NSP portal pe apply kaise karein"; "स्कॉलरशिप का स्टेटस कैसे देखें" |
| out_of_scope | greetings, small talk, unrelated topics, vague queries, other campus matters (library, bus, canteen, fest, clubs, medical) | anything that fits one of the six above | "namaste"; "aaj weather kaisa hai"; "library ki timing kya hai"; "kuch puchna tha" |

out_of_scope subtypes (stored in `oos_subtype`): greeting, smalltalk, campus_other, offtopic, vague.

## Tie-break rules

1. Money or charges of any kind -> fees (hostel fees, mess fees, refunds, fee waivers, late fines, exam fee, certificate fee).
2. Rooms, rules, allotment, mess food, facilities -> hostel.
3. Scholarship or financial-aid applications (including education loans) -> scholarships. A "fee waiver through scholarship" question is scholarships; a plain "fee maafi" question is fees.
4. Greetings, small talk, unrelated, or too vague to route -> out_of_scope.
5. Other campus services (library, bus, canteen, wifi on campus, fests, clubs, health centre, bonafide/NOC) -> out_of_scope / campus_other.

## Ambiguous, multi-intent, uncertain

- Multi-intent (two topics in one query): label the first/main intent and set flag `multi_intent`. Example: "fees aur hostel dono ka total batao" -> fees, multi_intent.
- Ambiguous (two labels both defensible after applying the tie-breaks): pick the closer one, set flag `ambiguous`.
- Uncertain (annotator cannot decide at all): set flag `uncertain`; these go to adjudication, not into the label count silently.
- A query too short to route ("help", "info", "kab") is out_of_scope/vague, not a guess.
- Typos and script do not change the label. Judge the intent.
- Queries with no letters (emoji only, numbers only) and empty text are rejected before labelling.

## Other columns

- `script_type` is computed from letters only: devanagari, romanized (Latin letters, including plain English), mixed_script.
- `mix_type`: hindi, english, code_mixed. First pass is a lexicon heuristic; the reviewer corrects it and sets `mix_type_source=human`.
- `tricky=Y` marks a seed written specifically to sit on a label boundary.

## Process

One review sheet holds all seeds with the author's intended label prefilled (data/annotation/seeds_reviewed.csv). The reviewer checks each label, edits where the guide says otherwise, and writes their code in `annotator`. A second annotator labels a blind sample (pilot 50, main 200 distinct seeds, sheets without intended labels); Cohen's kappa is computed before adjudication by src/kappa.py and disagreements are adjudicated into `A+B`. No agreement number exists until two people have filled the sheets.
