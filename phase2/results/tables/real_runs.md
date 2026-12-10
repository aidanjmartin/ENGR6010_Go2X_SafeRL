| start (UTC) | method | typed instruction | kind | outcome | stopped near | time, s | decisions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 213712 | probabilistic | Find the blue chair next to the red toolbox and stop in front of it. | relation | success | target chair (under its seat; toolbox behind) | 19.8 | 2 |
| 214400 | learned | Find the blue chair next to the red toolbox and stop in front of it. | relation | wrong target | bar stools across the lounge | 45.3 | 12 |
| 214705 | deterministic | Find the blue chair next to the red toolbox and stop in front of it. | relation | connection failure | (did not start) | 15.9 | 0 |
| 214739 | deterministic | Find the blue chair next to the red toolbox and stop in front of it. | relation | success | target chair (under its seat; toolbox behind) | 20.0 | 1 |
| 221055 | probabilistic | go find the grey trash can | name | wrong target | blue chair over the red toolbox | 79.1 | 41 |
| 221454 | learned | go find the grey trash can | name | blocked | column | 5.5 | 1 |
| 221625 | deterministic | go find the grey trash can | name | blocked | wall | 6.0 | 2 |
| 221754 | probabilistic | go find the table in the back | attribute | search failure | chair and toolbox (not the table) | 94.9 | 60 |
| 222015 | learned | go find the red box | name | success | red toolbox (under a chair) | 14.5 | 1 |
| 222215 | deterministic | go find the chair that fell over | attribute | blocked | wall (a table ahead) | 23.9 | 2 |
| 222339 | probabilistic | find the chair that fell over | attribute | blocked | couch end (upright chair and toolbox ahead) | 19.9 | 8 |
| 222458 | deterministic | go find the red box | name | success | red toolbox (under a chair) | 14.4 | 1 |
| 222839 | probabilistic | find the bathroom door straight ahead of you | name (not a prop) | blocked | red toolbox (door about 3 m ahead) | 21.3 | 6 |
| 223232 | deterministic | find the red box | name | success | red toolbox | 15.1 | 1 |
| 223311 | probabilistic | find the red box | name | connection failure | (did not start) | 15.8 | 0 |
| 223414 | probabilistic | find the red box | name | blocked | couch end (toolbox about 1.6 m ahead) | 16.1 | 7 |
| 223504 | probabilistic | find the red chauir | name (no such object) | search failure | vending machines | 119.0 | 60 |
| 223745 | deterministic | go find the chair thats on the table and stop next to it | relation | wrong target | red toolbox (the chair on the table about 1 m beyond) | 15.0 | 1 |
| 223845 | learned | go find the red box | name | success | red toolbox | 16.6 | 1 |
| 223955 | deterministic | find the chair that fell over, go and sit by it | attribute | success | fallen chair | 11.9 | 2 |
| 224037 | learned | find the chair that fell over | attribute | success | fallen chair | 12.7 | 2 |
| 224125 | probabilistic | find the grey trash can | name | blocked | fallen chair (trash can about 2 m beyond) | 14.1 | 5 |
| 224304 | deterministic | go find the chair next to the grey trash can, avoiding the chair that fell over | relation | software failure | (did not move) | 0.3 | 0 |
| 224329 | deterministic | go find the chair next to the trash can | relation | wrong target | red toolbox (the chair next to the trash can is far left) | 14.7 | 1 |
| 224540 | learned | go to the chair next to the trash can | relation | blocked | fallen chair (target chair about 2.5 m beyond) | 11.3 | 1 |
