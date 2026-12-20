# Pointer track, step 1: where the pointer loses against oracle targets (Dec 20)

Adi, Dec 20: new track, cap 300 SU, improve the pointer. First a breakdown from existing rows; no training until this is written.

**Rows used (no new runs):** Table 1, 3D policy 150k, 3 policy seeds. Oracle = simulator label points. Perceived = pointer_v1 plus depth. 18 tasks x 50 seeds (1000-1049), paired per (task, seed, policy seed), so 150 pairs per task per scene. Target and all-new kitchens.
**Script:** `scripts/pointer_breakdown.py`, built on `scripts/table1_perceived.py`.

**Columns:**
- **L:** oracle succeeds and perceived fails.
- **G:** the reverse. This is the run-to-run noise floor.
- **Error columns:** the pointer's grasp and place errors on the lost episodes. Over 5 cm counts as a pointing miss; both at most 5 cm means the point was fine and the episode failed anyway.

## target kitchens, 3 policy seeds pooled (150 paired episodes per task)

| task | oracle | perceived | loss pts | L | G | L with grasp err > 5 | L with place err > 5 | L with both <= 5 | median grasp err (all) | median place err (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| CloseBlenderLid | 21/150 | 15/150 | +4.0 | 13 | 7 | 0 | 0 | 13 | 1.2 | nan |
| CloseFridge | 117/150 | 85/150 | +21.3 | 40 | 8 | 24 | 0 | 16 | 3.5 | nan |
| CloseToasterOvenDoor | 125/150 | 118/150 | +4.7 | 14 | 7 | 5 | 0 | 9 | 1.4 | nan |
| CoffeeSetupMug | 85/150 | 86/150 | -0.7 | 19 | 20 | 3 | 3 | 13 | 4.0 | 1.4 |
| NavigateKitchen | 96/150 | 1/150 | +63.3 | 95 | 0 | 0 | 94 | 1 | nan | 298.6 |
| OpenCabinet | 139/150 | 135/150 | +2.7 | 7 | 3 | 0 | 0 | 7 | 2.2 | nan |
| OpenDrawer | 120/150 | 125/150 | -3.3 | 6 | 11 | 3 | 0 | 3 | 2.2 | nan |
| OpenStandMixerHead | 145/150 | 136/150 | +6.0 | 9 | 0 | 7 | 0 | 2 | 6.4 | nan |
| PickPlaceCounterToCabinet | 91/150 | 58/150 | +22.0 | 45 | 12 | 9 | 45 | 0 | 3.7 | 86.2 |
| PickPlaceCounterToStove | 84/150 | 84/150 | +0.0 | 15 | 15 | 0 | 0 | 15 | 2.4 | 1.8 |
| PickPlaceDrawerToCounter | 62/150 | 60/150 | +1.3 | 17 | 15 | 2 | 0 | 15 | 2.8 | nan |
| PickPlaceSinkToCounter | 87/150 | 86/150 | +0.7 | 17 | 16 | 1 | 0 | 16 | 2.7 | 0.8 |
| PickPlaceToasterToCounter | 120/150 | 123/150 | -2.0 | 11 | 14 | 7 | 0 | 4 | 4.2 | 0.8 |
| SlideDishwasherRack | 106/150 | 32/150 | +49.3 | 77 | 3 | 77 | 0 | 0 | 57.2 | nan |
| TurnOffStove | 58/150 | 36/150 | +14.7 | 26 | 4 | 20 | 0 | 6 | 1.6 | nan |
| TurnOnElectricKettle | 125/150 | 120/150 | +3.3 | 9 | 4 | 2 | 0 | 7 | 0.9 | nan |
| TurnOnMicrowave | 83/150 | 81/150 | +1.3 | 12 | 10 | 1 | 0 | 11 | 0.5 | nan |
| TurnOnSinkFaucet | 112/150 | 102/150 | +6.7 | 23 | 13 | 19 | 0 | 4 | 8.3 | nan |
| **total** | 1776 | 1483 | +10.9 | 455 | 162 | 180 | 142 | 142 | | |

largest per-task losses (points): NavigateKitchen +63.3, SlideDishwasherRack +49.3, PickPlaceCounterToCabinet +22.0, CloseFridge +21.3, TurnOffStove +14.7, TurnOnSinkFaucet +6.7

## all_new kitchens, 3 policy seeds pooled (150 paired episodes per task)

| task | oracle | perceived | loss pts | L | G | L with grasp err > 5 | L with place err > 5 | L with both <= 5 | median grasp err (all) | median place err (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| CloseBlenderLid | 0/150 | 0/150 | +0.0 | 0 | 0 | 0 | 0 | 0 | 2.0 | nan |
| CloseFridge | 100/150 | 59/150 | +27.3 | 54 | 13 | 50 | 0 | 4 | 63.8 | nan |
| CloseToasterOvenDoor | 123/150 | 113/150 | +6.7 | 18 | 8 | 9 | 0 | 9 | 1.8 | nan |
| CoffeeSetupMug | 60/150 | 56/150 | +2.7 | 20 | 16 | 2 | 5 | 13 | 4.0 | 2.0 |
| NavigateKitchen | 75/150 | 0/150 | +50.0 | 75 | 0 | 0 | 75 | 0 | nan | 294.4 |
| OpenCabinet | 56/150 | 53/150 | +2.0 | 7 | 4 | 3 | 0 | 4 | 2.3 | nan |
| OpenDrawer | 90/150 | 91/150 | -0.7 | 12 | 13 | 7 | 0 | 5 | 1.9 | nan |
| OpenStandMixerHead | 131/150 | 129/150 | +1.3 | 8 | 6 | 8 | 0 | 0 | 9.1 | nan |
| PickPlaceCounterToCabinet | 73/150 | 49/150 | +16.0 | 34 | 10 | 7 | 34 | 0 | 3.3 | 73.9 |
| PickPlaceCounterToStove | 75/150 | 79/150 | -2.7 | 13 | 17 | 0 | 0 | 13 | 2.8 | 2.3 |
| PickPlaceDrawerToCounter | 60/150 | 42/150 | +12.0 | 28 | 10 | 6 | 0 | 22 | 2.2 | nan |
| PickPlaceSinkToCounter | 68/150 | 68/150 | +0.0 | 11 | 11 | 0 | 0 | 11 | 2.7 | 0.9 |
| PickPlaceToasterToCounter | 94/150 | 106/150 | -8.0 | 9 | 21 | 3 | 0 | 6 | 4.8 | 0.8 |
| SlideDishwasherRack | 93/150 | 28/150 | +43.3 | 70 | 5 | 70 | 0 | 0 | 59.0 | nan |
| TurnOffStove | 23/150 | 11/150 | +8.0 | 16 | 4 | 14 | 0 | 2 | 11.1 | nan |
| TurnOnElectricKettle | 82/150 | 77/150 | +3.3 | 15 | 10 | 8 | 0 | 7 | 1.4 | nan |
| TurnOnMicrowave | 12/150 | 11/150 | +0.7 | 5 | 4 | 4 | 0 | 1 | 5.1 | nan |
| TurnOnSinkFaucet | 73/150 | 54/150 | +12.7 | 23 | 4 | 20 | 0 | 3 | 9.2 | nan |
| **total** | 1288 | 1026 | +9.7 | 418 | 156 | 211 | 114 | 100 | | |

largest per-task losses (points): NavigateKitchen +50.0, SlideDishwasherRack +43.3, CloseFridge +27.3, PickPlaceCounterToCabinet +16.0, TurnOnSinkFaucet +12.7, PickPlaceDrawerToCounter +12.0

## Reading

The loss is concentrated, not spread.

**Target kitchens.** The net loss is 293 episodes (10.9 points). Five tasks carry 256 of them (87%):
- NavigateKitchen: 95
- SlideDishwasherRack: 74
- PickPlaceCounterToCabinet: 33
- CloseFridge: 32
- TurnOffStove: 22

**All-new kitchens.** The net loss is 262 episodes (9.7 points). Five tasks carry 224 of them (85%):
- NavigateKitchen: 75
- SlideDishwasherRack: 65
- CloseFridge: 41
- PickPlaceCounterToCabinet: 24
- TurnOnSinkFaucet: 19

Without NavigateKitchen, the gap is 7.8 points (target) and 7.3 points (all-new).

There are four separate problems:

1. **NavigateKitchen** (perceived 1/150 and 0/150). The place error has a median of about 3 m. The navigation goal is usually not in the cameras' view, so a pointer cannot give it. This is a missing input, not a pointing error. It should be reported apart and not "fixed" by pointer training.
2. **SlideDishwasherRack.** The grasp error has a median of 57 cm (target) and 59 cm (all-new). Every lost episode is a pointing miss (77/77 and 70/70). This error is systematic: the pointer is very likely on the wrong part, though not yet checked in frames.
3. **PickPlaceCounterToCabinet.** The place error has a median of 86 cm and 74 cm, and every lost episode has a place error over 5 cm (45/45 and 34/34). The grasp point is fine (median 3.7 cm). The pointer misses the place, meaning the cabinet interior.
4. **Fixture targets that degrade in new kitchens:**
   - CloseFridge: grasp error median 3.5 cm in target kitchens, but **64 cm** in all-new.
   - TurnOnSinkFaucet: about 9 cm in both.
   - TurnOffStove: 1.6 cm in target kitchens, 11 cm in all-new.
   - In CloseFridge all-new, 50 of 54 losses are pointing misses.

**Not the pointer:**
- Losses with both errors at most 5 cm: 142 (target) and 100 (all-new).
- These sit at the noise floor (G = 162 and 156). Tasks such as PickPlaceSinkToCounter and PickPlaceCounterToStove lose about as many episodes as they gain.
- So small point errors cost little. The gap comes from large, systematic misses.

## What follows (before any training)

1. **Look first.** Draw the pointed and label points on frames for SlideDishwasherRack, PickPlaceCounterToCabinet (place) and CloseFridge (all-new): 10 episodes each, fixed seeds. The question is what the pointer is pointing at. This costs nothing, using the existing grasp_uv / place_uv columns and the eval frames.
2. **Then a targeted fix.** The fix depends on what the frames show:
   - a wrong query text: change the query, no training;
   - a wrong label convention, where the pointer was trained on a different part: relabel;
   - real perception failures in new kitchens: fine-tune the pointer on those task types.
3. **NavigateKitchen** goes in its own row, "goal not perceivable". It is excluded from the pointer bar.
4. **Bar for any pointer change:** recover at least half of the non-navigation gap (about 3.5-4 points of 7.3-7.8), paired, 3 seeds, in all-new kitchens.

Cost so far: 0 SU (existing rows).
