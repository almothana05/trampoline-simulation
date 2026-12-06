# Trampoline simulation (AMCS 255 final project)

A beginner's guide to what this project does and how the code works.

---

## 1. The project in one paragraph

We build a trampoline on the computer, drop a ball on it, and watch what happens.
The question:

> **The computer moves time forward in small jumps. Does the method used for those jumps change the result?**

We compare three methods (Störmer–Verlet, Explicit Euler, Implicit Euler) by watching
one number: the **total energy**. Real physics keeps it constant, so any change is the method's fault.

---

## 2. The physics in 5 ideas

**Idea 1: the sheet is a grid of small masses joined by springs.**

```
#---#---#---#---#     #   = border node: FIXED (nailed to the frame)
|   |   |   |   |     o   = inner node: free to move
#---o---o---o---#     - | = spring
|   |   |   |   |
#---o---o---o---#     The ball is one more mass, with a radius.
|   |   |   |   |
#---#---#---#---#
```

Our grid is 21 × 21 nodes on a 1 m × 1 m square, so the nodes are 5 cm apart.

**Idea 2: springs follow Hooke's law.**
A spring pulls back with force = k × (how much it is stretched).
We make every spring's natural ("rest") length 90% of the node spacing, so the springs
start out **stretched**. That makes the sheet tight like a real trampoline. A loose
sheet would sag like a wet towel.

**Idea 3: every force comes with an energy.**

| Force | Its energy | In words |
|---|---|---|
| Spring | ½ · k · stretch² | energy stored in a stretched spring |
| Gravity | m · g · height | higher = more energy |
| Contact (ball pushing sheet) | ½ · k_contact · overlap² | a very stiff spring that only exists while touching |
| (motion) | ½ · m · speed² | **kinetic energy**: energy of moving |

**Idea 4: the total energy never changes** (when there is no friction).
Energy only moves between forms:
- The ball falls: gravity energy turns into kinetic energy.
- It hits the sheet: kinetic energy turns into spring energy (the sheet stretches).
- The sheet throws it back up: spring energy turns into kinetic, then gravity energy.

The **sum** stays the same. This is why total energy is our test: if it changes in the simulation, the time-stepping method made an error.

**Idea 5: Newton's 2nd law, a = F / m.**
If we know all the forces, we know every acceleration. Acceleration tells us how the
velocity changes, and velocity tells us how the position changes.

---

## 3. How the computer moves time forward

The computer can't follow smooth motion. It takes small **time steps** of length `h`
(we use h = 0.0001 s, so 10,000 steps per second of motion).

The recipe for one step is called an **integrator**. Here are the three in plain words:

| Method | Recipe for one step | What goes wrong |
|---|---|---|
| **Explicit Euler** | Use the *current* velocity to move and the *current* force to change the velocity. | It always overshoots a little, so the energy **grows** step after step until the simulation explodes. |
| **Implicit Euler** | Use the force at the *end* of the step (you have to solve an equation to find it). | It always undershoots a little, so the energy **shrinks**, like fake friction. This is called *numerical dissipation*. |
| **Störmer–Verlet** | Half kick, drift, half kick (below). | Energy wiggles slightly but **never drifts away**. This is the good one. |

**Störmer–Verlet, step by step:**
1. **Half kick:** update the velocity using half a step's worth of acceleration.
2. **Drift:** move every position forward by a full step using that velocity.
3. **Half kick:** compute the forces at the new positions and add the other half to the velocity.

Because it is **symmetric** (half, full, half), the error from one step cancels the error of the next.
The technical name for this property is **symplectic**.

---

## 4. The files

| File | What it does |
|---|---|
| `model.py` | The physics: the grid, springs, ball, forces, energies, stiffness matrix, optional drag. |
| `integrators.py` | The three time-stepping methods: Explicit Euler, Störmer–Verlet, Implicit Euler. |
| `oscillator.py` | One mass on one spring. Its exact answer is known, so it's used for testing. |
| `simulate.py` | Runs the step-after-step loop and records what happened. |
| `tests.py` | 13 checks that the code does what the maths says. |
| `experiments.py` | Every experiment and figure for the report. |
| `plots.py`, `animate.py` | Turn results into pictures and GIF movies. |
| `day1_demo.py` | The first demo (Verlet only). |
| `figures/` | All the plots. |
| `movies/` | The GIF animations. |
| `results/` | The numbers behind every experiment, as text files. |

---

## 5. How to run it

You need Python 3 and the packages in `requirements.txt`.

```
git clone https://github.com/almothana05/trampoline-simulation.git
cd trampoline-simulation
pip install -r requirements.txt
python tests.py          # about 30 s: should end with "13 of 13 checks passed"
python experiments.py    # about 8 min: makes every figure, movie and number (except E7)
python experiments.py e7 # redraws E7 from the saved runs in results/e7_grid/
python day1_demo.py      # about 5 s: the first simple demo
```

You can run single experiments too, e.g. `python experiments.py e1 e5`.
E7 is slow when its saved runs are missing (about 2 hours: Implicit Euler at 1 µs is 1.2 million Newton solves),
so it only runs when you ask for it.

---

## 6. What the Day 1 pictures show

**`day1_motion.png`**: the ball (blue) falls, hits the sheet at about 0.32 s,
pushes the centre down about 14 cm, and bounces back up. The orange line (the sheet's centre)
keeps wiggling after the ball leaves. That's the sheet vibrating.

The ball bounces a little lower each time (0.47 m, then 0.45 m). Energy isn't lost. Some of it
went into making the sheet vibrate, and that energy is still in the system.

**`day1_energy.png`**: the most important picture.
- **Top:** the coloured lines swap energy back and forth: gravity goes down while kinetic goes up, and spring energy spikes at each impact.
  The thick black **TOTAL** line stays flat at 0.
- **Bottom:** zooms in on the total. The biggest change is about 0.0016 J, which is
  only ~0.2% of the ball's energy. It changes only during the short moments when the ball
  touches the sheet. Contact is the fastest, stiffest part of the motion, so a fixed time step finds it hardest.
  Between bounces the total is perfectly flat.

**`day1_snapshots.png`**: 3D pictures of the start and of the deepest moment.

---

## 7. Words you'll see

| Word | Meaning |
|---|---|
| node | one small mass in the sheet grid |
| k (spring stiffness) | how hard a spring pulls per metre of stretch [N/m] |
| rest length | the length at which a spring doesn't pull at all |
| time step h | how far forward in time each jump goes |
| integrator / scheme | the recipe for one time step |
| energy drift | total energy slowly going up or down when it shouldn't |
| stable / unstable | stays sensible / blows up to huge numbers |
| symplectic | a property of Verlet that keeps energy error bounded forever |
| numerical dissipation | energy lost because of the method, not real friction |
| penalty contact | modelling a collision as a very stiff temporary spring |

---

## 8. The results in plain words

| Experiment | What it shows | Figure |
|---|---|---|
| E0 | On one mass on a spring, Explicit Euler spirals out, Implicit Euler spirals in, and Verlet goes round in a circle, exactly as the formulas predict. | `e0_oscillator.png` |
| E1 | Same time step (0.0001 s): Verlet keeps the energy within 0.06%, Explicit Euler explodes by 0.3 s, Implicit Euler loses 12%. | `e1_energy_same_h.png` |
| E2 | Bigger time steps: Verlet's error grows, Explicit Euler explodes sooner, Implicit Euler loses more energy. | `e2_energy_vs_h.png`, `e2_error_vs_h.png` |
| E3 | Halving the time step halves the Euler errors (order 1) and quarters the Verlet error (order 2). | `e3_order.png` |
| E4 | Verlet is safe below about 0.5 ms (contact sets the limit). Explicit Euler is never safe. Implicit Euler never explodes, but at 5 ms the ball falls through the sheet. | `e4_stability.png` |
| E5 | With Implicit Euler the ball bounces lower and lower as the time step grows (0.46 m down to 0.34 m). | `e5_motion.png` |
| E6 | Real friction gives the same energy loss for any small time step. Implicit Euler's fake friction changes with the time step. With strong drag the ball comes to rest. | `e6_*.png` |
| E7 | All three methods on ONE grid of 20 time steps, 1 µs to 5 ms. Explicit Euler only works at 1–2 µs. Verlet's error shrinks 4× each time the step halves and it works up to 0.5 ms. Implicit Euler still loses 2% of the energy at 1 µs. For about 3% error, Verlet needs ~1 s of computer time, Explicit Euler ~250 s and Implicit Euler ~4,600 s. | `e7_grid.png` |

![E7: energy error, cost and bounce height for every method and time step](figures/e7_grid.png)

### The recordings (`movies/rec*.mp4`, and the same as `.gif`)

Every movie is saved twice: `.mp4` is a normal video (small, plays on phones and in PowerPoint), and `.gif` works in any
web page or document. The submitted zip file has only the `.mp4` copies; the `.gif` copies (24 MB) are on GitHub.
The MP4 copy needs `pip install imageio-ffmpeg` (already installed on this computer).
Slow motion (4×): 1 second of simulation lasts 4 seconds in the movie. The 3D view is on top, and a graph draws itself underneath
(the dotted line is "now"). Under each title, the **energy error** is shown in black (good), orange (more than 5% wrong) or red (garbage).
Make them again with `python experiments.py recordings` (about 5 min).

| Recording | What to watch for |
|---|---|
| `rec1_verlet_energy.mp4` | Energy moves from height → movement → stretch and back, but the black **TOTAL** line stays flat at 0. |
| `rec2_three_methods_same_h.mp4` | Same time step for all three: Verlet stays at 0, Explicit Euler shoots up and explodes, Implicit Euler slowly sinks (energy lost). |
| `rec3_explicit_euler_smaller_h.mp4` | Making the step 10× smaller does not save Explicit Euler. It only explodes later. |
| `rec4_verlet_stability_limit.mp4` | Verlet at 0.5 ms is fine; at 0.6 ms it goes unstable; at 1.2 ms it explodes. The limit is real. |
| `rec5_implicit_euler_bigger_h.mp4` | Bigger Implicit Euler steps give lower bounces; at 5 ms the ball falls straight through the sheet. |
| `rec6_same_cost.mp4` | About the same computer time for each method (5–10 s, from E7): Verlet bounces back to 0.47 m, Explicit Euler explodes in the first impact, Implicit Euler only reaches 0.34 m. |

**The one sentence to remember:** total energy should stay constant, so its change measures the method's error.
Verlet keeps it, Explicit Euler adds energy until it explodes, and Implicit Euler removes energy like fake friction.

