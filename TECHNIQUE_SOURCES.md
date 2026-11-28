# Where the kick targets come from

The target ranges in `src/pose/analysis.ts` (`targetsFor`) were checked against published motion-capture
studies of elite and black-belt athletes, Kukkiwon's technical terminology, and written instruction from
named coaches. Nobody was interviewed and no video was reviewed: this is a literature check, not sign-off
by a coach. Where no measurement exists the target is a wide range based on coaching opinion and carries a
low weight in the score.

Angle convention in the app: knee 180° = straight. Papers that report "flexion" (0° = straight) are
converted below.

## Backed by measurements

| Target | Evidence | Source |
|---|---|---|
| Roundhouse chamber fold 40–95° (TKD), 50–105° (MMA) | Peak swing flexion 96–99° in Muay Thai, karate and TKD black belts, i.e. 81–84° included angle | Gavagan & Sayers 2017, https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0182645 |
| Roundhouse knee at impact: TKD 155–180°, MMA 130–172° | TKD/karate land ~15° short of straight (≈165°); Muay Thai lands ~43° bent (≈137°) and drives through | same |
| Roundhouse hip rotation: TKD rear leg 60–150°, MMA 55–135° | Pelvis axial rotation range 122 ± 27° and 129 ± 15° (TKD), 92 ± 23° (Muay Thai) | same; Kim J.W. 2008, https://ojs.ub.uni-konstanz.de/cpa/article/view/2005 |
| Time to impact allows roughly 100–480 ms for a 154 cm athlete | Elite rear roundhouse, toe-off to contact: 213 ± 9 ms; 260 ms; back kick 270 ms; spinning hook 360 ms; hook 400 ms | Moreira 2021, https://pmc.ncbi.nlm.nih.gov/articles/PMC8189470/ ; Kim, Kim & Im 2011, https://jssm.org/jssm-10-31.xml-Fulltext |
| Return time up to ~700 ms (TKD) / 800 ms (MMA) | Recoil to heel-down is the longest phase: 0.65 ± 0.17 s in Muay Thai, longer in TKD power kicks | Gavagan & Sayers 2017 |
| Back kick chamber 40–110° | Knee flexion peaks near 100° (≈80° included) in elite back kicks | Detjareny, https://ojs.ub.uni-konstanz.de/cpa/article/view/5736 |
| Axe kick leg ≥150° at the top; timing | Front-leg axe: knee 84° at the fold, 171° at contact, movement time 0.33 s; upswing 0.35 s + drive 0.31 s | Tsai 2005, https://ojs.ub.uni-konstanz.de/cpa/article/view/827 ; Mailapalli 2015, https://www.redalyc.org/pdf/3010/301042304013.pdf |
| Hook-kick fold is optional (50–150°, low weight) | Measured hook kicks end in only slight knee flexion; Kukkiwon allows the kick without bending the knee | Kim, Kim & Im 2011; Kukkiwon terminology, https://wientaekwondo.com/wp-content/uploads/2022/07/Technical_Terminology_ENG.pdf |
| Jump back kick gets nearly the same time allowance as the standing one | Execution time and joint speeds comparable; jump spin back kick 0.51 s vs roundhouse 0.46 s from first movement | Cheng 2015 (abstract), https://lida.sport-iat.de/ta/Record/4035469?lng=en ; Falco 2011, https://ojs.ub.uni-konstanz.de/cpa/article/view/4812 |

## Coaching opinion only (no measured value found)

- **Support-foot pivot, every kick.** No study measured it. Sources range from flat-footed (Thai fighters,
  via Sylvie von Duuglas-Ittu, https://8limbsus.com/?p=15790) and "no pivot" for sport bandal chagi
  (Kukkiwon) to heel pointing at the target (Kukkiwon traditional; side kick per Stephen Thompson's
  teaching). Pivot ranges are therefore wide.
- **Trunk lean, every kick.** No absolute trunk angle was measured anywhere. Thai sources call leaning
  back a fault; for the axe kick the sources contradict each other (Preuschl 2016,
  https://jssm.org/jssm-15-92.xml-Fulltext, vs Hee Il Cho and the Andy Hug variant). Lean has a low weight.
- **Back kick turn (70–180°) and "tall through the turn".** Sang H. Kim (hips turn about 90°, torso upright,
  https://www.turtlepress.com/training/analysis-of-taekwondos-spinning-kicks), Goran Lozo
  (https://www.blackbeltmag.com/post/7-reasons-your-spinning-back-kick-isn-t-working), Raymond Daniels via
  Dynamic Striking (do not over-pivot; look over the shoulder). Thomas Kurz disagrees on the eyes and
  teaches looking under the arm.
- **Front kick / teep, side kick, low kick wording.** Evolve MMA, Sean Fagan, Hee Il Cho, Pedro Rizzo and
  Duane Ludwig via Dynamic Striking. Front-kick chamber (71°, n = 4) and side-kick timing (0.39 s lift,
  ITF juniors, Wasik 2011) are consistent with the ranges but too thin to tune them.
- **Low kick, switch kick, lead roundhouse, non-spinning hook kick, tornado kick.** No measured kinematics
  were found for any of these. Their ranges are derived from the nearest measured kick and should be
  treated as provisional. The jump-height range (10–60 % of leg length) has no source at all.

- **Support knee (142–180°, 130–180° for low and spinning kicks) and foot shape (instep pointed for
  Taekwondo round kicks, toes pulled back for side and back kicks).** Standard coaching cues ("soft bend,
  not a squat", "strike with the instep", "lead with the heel"); no measured values were found, so both
  carry low weight. Foot shape is read from the heel and toe markers, the least reliable in the pose model,
  and is left out whenever those markers are not clearly visible.

## Known limits of the measurement itself

- "Impact" is chosen after the kick, from the whole recorded movement: among the frames where the foot is
  near its highest and the leg is about as straight as it got, the one where the foot stopped or turned
  back, otherwise the highest (always the top of the swing for the axe kick). On a bag this lands on or
  within a frame of contact; in the air it is full extension. It is not a contact sensor.
- Timing starts at the last frame the foot was still on the floor. At 30 frames per second every time is
  only good to about ±35 ms.
- Foot speed is the foot's speed across the camera's view, converted with the leg length estimated from
  height. Movement toward or away from the camera is invisible to it and frame rate caps it, so it reads
  low. It is shown for comparing one's own kicks and is not scored.
- Body turn and hip rotation rely on the pose model's depth estimate, which is its noisiest output, and
  smoothing makes fast turns read roughly 10° short. Thigh height uses the same 3D estimate; lean is read
  in the image plane and is most accurate side-on to the kick.
- A reading whose joints were not clearly visible (hidden by the bag, the far leg when side-on) is shown
  greyed out and is left out of the score and the advice.
- The tracking and kick-detection logic is checked by `tests/kick-sim.ts` on synthetic pose sequences
  (run `node tests/kick-sim.ts`), not on recorded kicks from real athletes.
