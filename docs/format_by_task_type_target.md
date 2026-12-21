# Format by task type (target kitchens, step 150000, oracle command)

- sentence: rows per policy seed {0: 900, 1: 900, 2: 900}, schedules ['L', 'L', 'L']
- 3D target: rows per policy seed {0: 900, 1: 900, 2: 900}, schedules ['L', 'L', 'S']
- point map + sentence: rows per policy seed {0: 900, 1: 900, 2: 900}, schedules ['S', 'S', 'S']
- RGB + 3D tokens: rows per policy seed {0: 900, 1: 900}, schedules ['S', 'S']
- 2D point: rows per policy seed {0: 900}, schedules ['L']

| format | articulated | pick-place | button/knob | navigation |
|---|---|---|---|---|
| sentence | 194/350 ; 137/350 ; 136/350 | 136/300 ; 75/300 ; 56/300 | 99/200 ; 38/200 ; 45/200 | 1/50 ; 0/50 ; 1/50 |
| 3D target | 256/350 ; 249/350 ; 268/350 | 185/300 ; 156/300 ; 188/300 | 138/200 ; 118/200 ; 122/200 | 35/50 ; 26/50 ; 35/50 |
| point map + sentence | 214/350 ; 236/350 ; 248/350 | 35/300 ; 153/300 ; 131/300 | 83/200 ; 106/200 ; 120/200 | 2/50 ; 3/50 ; 4/50 |
| RGB + 3D tokens | 154/350 ; 119/350 | 80/300 ; 47/300 | 70/200 ; 39/200 | 0/50 ; 0/50 |
| 2D point | 205/350 | 80/300 | 119/200 | 3/50 |

Paired tests per type (matched policy seed index, task, episode seed; Holm within type):

**articulated**
- sentence vs 3D target: 51 wins / 357 losses of 1050 pairs, p 1.21e-57, Holm 1.21e-56
- sentence vs point map + sentence: 72 wins / 303 losses of 1050 pairs, p 8.06e-35, Holm 6.45e-34
- sentence vs RGB + 3D tokens: 150 wins / 92 losses of 700 pairs, p 0.000233, Holm 0.000699
- sentence vs 2D point: 50 wins / 61 losses of 350 pairs, p 0.343, Holm 0.685
- 3D target vs point map + sentence: 155 wins / 80 losses of 1050 pairs, p 1.13e-06, Holm 5.67e-06
- 3D target vs RGB + 3D tokens: 259 wins / 27 losses of 700 pairs, p 9.74e-49, Holm 8.76e-48
- 3D target vs 2D point: 75 wins / 24 losses of 350 pairs, p 2.77e-07, Holm 1.66e-06
- point map + sentence vs RGB + 3D tokens: 224 wins / 47 losses of 700 pairs, p 8.3e-29, Holm 5.81e-28
- point map + sentence vs 2D point: 57 wins / 48 losses of 350 pairs, p 0.435, Holm 0.685
- RGB + 3D tokens vs 2D point: 31 wins / 82 losses of 350 pairs, p 1.73e-06, Holm 6.92e-06

**pick-place**
- sentence vs 3D target: 74 wins / 336 losses of 900 pairs, p 5.8e-41, Holm 5.8e-40
- sentence vs point map + sentence: 160 wins / 212 losses of 900 pairs, p 0.0081, Holm 0.0162
- sentence vs RGB + 3D tokens: 150 wins / 66 losses of 600 pairs, p 1.07e-08, Holm 6.44e-08
- sentence vs 2D point: 88 wins / 32 losses of 300 pairs, p 3.18e-07, Holm 1.27e-06
- 3D target vs point map + sentence: 299 wins / 89 losses of 900 pairs, p 1.2e-27, Holm 9.64e-27
- 3D target vs RGB + 3D tokens: 253 wins / 39 losses of 600 pairs, p 1.44e-39, Holm 1.3e-38
- 3D target vs 2D point: 121 wins / 16 losses of 300 pairs, p 3.9e-21, Holm 2.73e-20
- point map + sentence vs RGB + 3D tokens: 151 wins / 90 losses of 600 pairs, p 0.000103, Holm 0.000308
- point map + sentence vs 2D point: 16 wins / 61 losses of 300 pairs, p 2.42e-07, Holm 1.21e-06
- RGB + 3D tokens vs 2D point: 50 wins / 50 losses of 300 pairs, p 1, Holm 1

**button/knob**
- sentence vs 3D target: 28 wins / 224 losses of 600 pairs, p 3.78e-39, Holm 3.78e-38
- sentence vs point map + sentence: 61 wins / 188 losses of 600 pairs, p 3.07e-16, Holm 2.46e-15
- sentence vs RGB + 3D tokens: 71 wins / 43 losses of 400 pairs, p 0.0111, Holm 0.0334
- sentence vs 2D point: 22 wins / 42 losses of 200 pairs, p 0.0169, Holm 0.0337
- 3D target vs point map + sentence: 133 wins / 64 losses of 600 pairs, p 9.93e-07, Holm 4.97e-06
- 3D target vs RGB + 3D tokens: 160 wins / 13 losses of 400 pairs, p 2.28e-33, Holm 2.06e-32
- 3D target vs 2D point: 42 wins / 23 losses of 200 pairs, p 0.0248, Holm 0.0337
- point map + sentence vs RGB + 3D tokens: 113 wins / 33 losses of 400 pairs, p 1.9e-11, Holm 1.33e-10
- point map + sentence vs 2D point: 22 wins / 58 losses of 200 pairs, p 7.01e-05, Holm 0.00028
- RGB + 3D tokens vs 2D point: 18 wins / 67 losses of 200 pairs, p 8.41e-08, Holm 5.05e-07

**navigation**
- sentence vs 3D target: 2 wins / 96 losses of 150 pairs, p 3.06e-26, Holm 3.06e-25
- sentence vs point map + sentence: 1 wins / 8 losses of 150 pairs, p 0.0391, Holm 0.234
- sentence vs RGB + 3D tokens: 1 wins / 0 losses of 100 pairs, p 1, Holm 1
- sentence vs 2D point: 1 wins / 3 losses of 50 pairs, p 0.625, Holm 1
- 3D target vs point map + sentence: 90 wins / 3 losses of 150 pairs, p 2.71e-23, Holm 2.44e-22
- 3D target vs RGB + 3D tokens: 61 wins / 0 losses of 100 pairs, p 8.67e-19, Holm 6.94e-18
- 3D target vs 2D point: 35 wins / 3 losses of 50 pairs, p 6.68e-08, Holm 4.67e-07
- point map + sentence vs RGB + 3D tokens: 5 wins / 0 losses of 100 pairs, p 0.0625, Holm 0.312
- point map + sentence vs 2D point: 2 wins / 3 losses of 50 pairs, p 1, Holm 1
- RGB + 3D tokens vs 2D point: 0 wins / 3 losses of 50 pairs, p 0.25, Holm 1

