# Procedural Audio & Music DSL (`.sfx` / `.kit`)

Pure-DSP synthesizer and sequencer compiling to 16-bit PCM `.wav` with validation and 5-panel spectrogram/waveform diagnostics (`--plot`).

Comments start with `#`. Expressions `$var = <expr>` support arithmetic and math functions. Note names (`C4`, `F#3`, `Bb2`) are accepted wherever a frequency is expected.

---

## Header & Voice Kits

```text
sfx <name> [dur=1 | bpm=120 bars=2 bpb=4] [sr=44100] [ch=2] [loop=0|1] [xfade=0.02] [curve=lin|eqp] [norm=-1|0] [seed=1]
use <rel.kit>
$var = <expr>
```

- If `dur=` is omitted and `bars=` is given, `dur = bars * bpb * 60 / bpm`.
- `loop=1`: renders with 2-cycle pre-warming so filters, delays, and reverbs wrap smoothly across the loop boundary, then crossfades by `xfade` seconds using `curve=lin` (linear, phase-coherent) or `curve=eqp` (equal-power, uncorrelated signals).
- `norm=-1` (default): peak-normalizes to `-1 dBFS`; `norm=0` disables normalization.
- `--var N`: renders `N` deterministic seeded variations (`<stem>_01.wav` .. `<stem>_NN.wav`).
- Reusable voices in `.kit` or inline in `.sfx`:
  ```text
  def <voice_name>
    # generator / grp / ref layers
  end
  ```
- Group bus & master bus:
  ```text
  grp [common flags...] [| fx...]
    ...
  end
  bus | <fx1> | <fx2> ...
  ```

---

## Common Layer Flags

Supported on generators, `grp`, `ref`, `pat`, `seq`, `sct`:
- `g=<gain>` — linear gain multiplier (default `1.0`).
- `pan=<-1..1>` — stereo pan (`-1` left, `0` center, `+1` right).
- `t=<sec>` / `tb=<beats>` — start time offset.
- `dur=<sec>` — explicit layer duration.
- `mute=0|1` — silences the layer.
- `env=<a,d,s,r>` or `env=<t0:v0,t1:v1,...>` — amplitude ADSR or piecewise time:value breakpoints.
- `penv=<v0>v1:dt[:exp|lin|log|sm]>` (multi-stage `v0>v1:dt1>v2:dt2`) or `penv=<t0:v0,t1:v1,...[:curve]>` — pitch envelope (Hz or note names; default curve `exp`).
- `cenv=<...>` — filter cutoff envelope (same syntax as `penv`).
- `lfo=<tgt:hz:dep[:wav][:ph],...>` — LFO modulation (`tgt`: `g` gain, `p` pitch cents, `cf` cutoff Hz, `pan`; `wav`: `sin|tri|saw|sqr`; `ph`: `0..1`).
- `cl=0|1` — cycle-locks periodic `osc` and `lfo` frequencies to integer multiples of loop duration.
- `flt=<mode:fc[:q]>` — inline pre-chain filter shorthand (`lp|hp|bp|notch|bell`).

---

## Generators

```text
osc  <sin|tri|saw|sqr|pls> <hz|note> [pwm=0.5] [ph=0..1] [flags...] [| fx...]
ssaw <hz|note> [w=saw] [v=5] [det=12] [spr=0.8] [flags...] [| fx...]
fm   <hz|note> [mr=2] [mi=2.5] [md=<sec>] [ph=0..1] [flags...] [| fx...]
mod  <hz|note> p=<r0:a0[:dec0],r1:a1[:dec1],...> [abs=0|1] [flags...] [| fx...]
plk  <hz|note> [damp=0.992] [br=0.65] [flags...] [| fx...]
noi  <white|pink|brown|crackle> [dens=40] [st=1] [flags...] [| fx...]
```
- `ssaw`: supersaw/unison (`v` voices `2..9`, `det` detune in cents, `spr` stereo spread `0..1`).
- `fm`: 2-op FM (`mr` modulator ratio, `mi` modulation index, `md` index decay in seconds).
- `mod`: modal resonator bank (`p=` list of `ratio:amp[:decay_sec]`; `abs=1` treats `r` as absolute Hz).
- `plk`: Karplus-Strong plucked string (`damp` feedback damping, `br` brightness).
- `noi`: noise generator (`dens` crackle impulses/sec, `st=0|1` stereo decorrelation).

---

## Composition & Sequencing

```text
ref <voice> [note=<N>|freq=<Hz>] [semi=0] [flags...] [| fx...]
pat <voice> "<steps>" [step=0.25] [swing=0] [rep=1] [flags...] [| fx...]
seq <voice> "<events>" [gate=0.9] [rep=1] [tr=0] [flags...] [| fx...]
sct <voice> [n=8] [win=0..dur] [gap=0.01] [pr=0..0] [gr=0.7..1] [pan=-0.4..0.4] [seed=1] [flags...] [| fx...]
```
- `pat` step symbols: `X` strong (`1.0`), `x` normal (`0.75`), `o` soft (`0.5`), `g` ghost (`0.3`), `.`/`-`/`_` rest. `step` is in beats; `swing` delays off-beats.
- `seq` events: space-separated `<note|[n1,n2,...]|->[:beats][@vel]` (e.g. `"C3:1 [E3,G3]:1 -:0.5 D3:.5@.7"`). `gate` is note-length fraction of step; `tr` transposes in semitones.
- `sct` scatters `n` hits of `<voice>` across `win=t0..t1` seconds with minimum `gap`, random semitone pitch range `pr=lo..hi`, gain range `gr=lo..hi`, and pan range `pan=lo..hi`.

---

## Stereo Pipe FX (`| ...`)

Chained left-to-right on any layer, `grp`, or `bus`:

```text
| flt   <lp|hp|bp|notch|bell> <fc> [q=0.707] [db=0] [mix=1]       # alias: eq; fc=, q= accepted
| drv   [amt=2] [asym=0] [mix=1]                                  # alias: sat; positional amt or amt=
| crush [bits=6] [rate=11025] [mix=1]                             # positional bits [rate] or bits= rate=
| cho   [rate=0.5] [depth=3] [mix=0.4] [dly=12]                   # positional or rate= depth= dly= mix=
| dly   [<sec>|b=<beats>] [mix=0.3] [fb=0.35] [damp=4000] [pp=0|1]# t=<sec> or b=<beats>; pp=1 ping-pong
| rev   [room=0.75] [mix=0.3] [damp=0.4] [pre=0]                  # positional or room= mix= damp= pre=
| cmp   [thr=-12] [rat=3] [atk=0.01] [rel=0.12] [mk=0]            # positional or thr= rat=/ratio= atk= rel= mk=
| wid   [amt=1.2]                                                 # stereo width 0..2; positional or amt=
```

---

## Telemetry & Diagnostics

- CLI prints `dur`, `sr`, `ch`, `peak` (dB), `rms` (dB), `dc`, `clip`, `seam` (loop seam delta with `PASS` `<= 0.03`, `OK` `<= 0.08`, `WARN` `> 0.08` when `loop=1`), 6-band spectral energy (`sub`, `bas`, `lmd`, `mid`, `hmd`, `air`), and spectral centroid (`cent`).
- `--plot <diag.png> [--size WxH]` renders a 5-panel diagnostic image (waveform, attack zoom, ±25 ms loop seam zoom, 6-band energy chart, spectrogram).
- `artisan validate <file.wav> [--loop]` validates an existing WAV file.
