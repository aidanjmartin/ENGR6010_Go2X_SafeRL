| level | method | ends of failed episodes (count) | what the wrong-target stops were near |
| :--- | :--- | :--- | :--- |
| L0 | deterministic | search_failure: approach limit 7; search_failure: blocked by an obstacle 5 | none |
| L0 | probabilistic | search_failure: blocked by an obstacle 7; search_failure: decision limit 1 | none |
| L0 | learned | search_failure: approach limit 7; search_failure: blocked by an obstacle 5 | none |
| L1 | deterministic | search_failure: not found after the last scan point 22; search_failure: blocked by an obstacle 5; search_failure: approach limit 2 | none |
| L1 | probabilistic | search_failure: decision limit 32; search_failure: blocked by an obstacle 4; wrong_target: stopped at the chair 3 | nothing within 0.65 m 3 |
| L1 | learned | search_failure: time limit 11; search_failure: decision limit 9; search_failure: blocked by an obstacle 7; search_failure: approach limit 4 | none |
| L2 | deterministic | search_failure: not found after the last scan point 36; wrong_target: stopped at the chair 34; search_failure: blocked by an obstacle 22; search_failure: decision limit 1 | toolbox 34 |
| L2 | probabilistic | search_failure: decision limit 41; wrong_target: stopped at the chair 36; search_failure: blocked by an obstacle 17; search_failure: not found 1 | toolbox 34; distractor 2 |
| L2 | learned | wrong_target: stopped at the chair 105; search_failure: blocked by an obstacle 22; search_failure: decision limit 4; search_failure: approach limit 2; search_failure: time limit 1 | distractor 96; toolbox 9 |
| L3 | deterministic | search_failure: not found after the last scan point 45; wrong_target: stopped at the chair 42; search_failure: blocked by an obstacle 22; search_failure: decision limit 5 | toolbox 42 |
| L3 | probabilistic | search_failure: decision limit 60; wrong_target: stopped at the chair 34; search_failure: blocked by an obstacle 16; search_failure: not found 1 | toolbox 31; distractor 3 |
| L3 | learned | wrong_target: stopped at the chair 147; search_failure: blocked by an obstacle 14; search_failure: approach limit 6; search_failure: decision limit 2 | distractor 144; toolbox 2; nothing within 0.65 m 1 |
