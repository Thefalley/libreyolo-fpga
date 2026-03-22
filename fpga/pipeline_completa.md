# Pipeline Completa — yolox_s_leaky INT8
## Todos los nodos ONNX con formas, tipos y segmentación HW/SW

---

## Leyenda

```
[ARM]   Ejecutado en CPU/ARM (float32)
[FPGA]  Ejecutado en FPGA (int8)
[DMA→]  Transferencia ARM → FPGA
[←DMA]  Transferencia FPGA → ARM

Notación de forma: [Batch, Canales, Alto, Ancho]
Tensor ID: número interno del grafo ONNX (ej: t503)
```

---

## Visión global — bloques

```
    ┌──────────────────────────────────────────────────────────────────────────────────────┐
    │   ARM ENTRADA (preproceso)                                                           │
    │   [1,3,640,640] float32 → Focus → [1,12,320,320] float32 → Quantize → [1,12,320,320] int8 │
    └───────────────────────────────────────────┬──────────────────────────────────────────┘
                                                │ DMA →
    ┌───────────────────────────────────────────▼──────────────────────────────────────────┐
    │   FPGA BACKBONE — CSPDarknet-S (nodos 0–95)                                         │
    │   Stem + Dark2 + Dark3 + Dark4 + Dark5(SPP)                                         │
    │   int8 en/out · Conv×36 · LReLU×36 · Add×7 · MaxPool×3 · Concat×6                  │
    │                     P3[1,128,80,80] · P4[1,256,40,40] · P5[1,512,20,20]             │
    └───────────────────────────────────────────┬──────────────────────────────────────────┘
                                                │ (interno FPGA)
    ┌───────────────────────────────────────────▼──────────────────────────────────────────┐
    │   FPGA NECK — PAFPN (nodos 96–164)                                                  │
    │   Top-down (P5→P4→P3) + Bottom-up (P3→P4→P5)                                       │
    │   int8 en/out · Conv×31 · LReLU×28 · Resize×2 · Concat×8                           │
    │               out0[1,128,80,80] · out1[1,256,40,40] · out2[1,512,20,20]             │
    └───────────────────────────────────────────┬──────────────────────────────────────────┘
                                                │ (interno FPGA)
    ┌───────────────────────────────────────────▼──────────────────────────────────────────┐
    │   FPGA HEAD — Conv (nodos 165–204)                                                  │
    │   3 escalas en paralelo                                                              │
    │   int8 en/out · Conv×16 · LReLU×10                                                  │
    │   [1,85,80,80] · [1,85,40,40] · [1,85,20,20]  int8                                 │
    └───────────────────────────────────────────┬──────────────────────────────────────────┘
                                                │ ← DMA (3 tensores int8)
    ┌───────────────────────────────────────────▼──────────────────────────────────────────┐
    │   ARM SALIDA (postproceso)                                                           │
    │   DequantizeLinear · Sigmoid×6 · Reshape×3 · Concat · Transpose                     │
    │   Grid decode · NMS → [N_det, 6] (x1,y1,x2,y2,conf,class)                          │
    └──────────────────────────────────────────────────────────────────────────────────────┘
```

---
---

# PARTE 1 — ARM ENTRADA (preproceso)

---

## Focus Layer — Space-to-depth ×2

```
[ARM]  Input imagen RGB (normalizada 0..1)

t_in [1, 3, 640, 640]  float32
         │
         ├─► Slice rows[0::2] ──► t467 [1, 3, 320, 640]   (filas pares)
         │   Slice rows[1::2] ──► t477 [1, 3, 320, 640]   (filas impares)
         │
         ├─► Slice t467 cols[0::2] ──► t472 [1, 3, 320, 320]  TL  (par,par)
         │   Slice t467 cols[1::2] ──► t482 [1, 3, 320, 320]  TR  (par,impar)
         │   Slice t477 cols[0::2] ──► t492 [1, 3, 320, 320]  BL  (impar,par)
         │   Slice t477 cols[1::2] ──► t502 [1, 3, 320, 320]  BR  (impar,impar)
         │
         └─► Concat(TL, BL, TR, BR) ──► t503 [1, 12, 320, 320]  float32
                    0   3   6   9       (canales: TL=0-2, BL=3-5, TR=6-8, BR=9-11)
```

### Cuantización y DMA

```
[ARM]  t503 [1, 12, 320, 320]  float32
         │
         ▼ QuantizeLinear (scale_focus ≈ 0.02, zp=0)
       t503q [1, 12, 320, 320]  int8   = 1,228,800 bytes = 1.17 MB
         │
         ▼ ══════════════ DMA → FPGA ═══════════════
```

---
---

# PARTE 2 — FPGA BACKBONE (nodos ONNX 0–95)

---

## Stem — Primera convolución

```
[FPGA]  Input DMA: t503q [1, 12, 320, 320]  int8
              │
              ▼ Conv3×3 s=1 p=1 (12→32) + BN fusionado
            t803 [1, 32, 320, 320]  int32 acum → requantize
              │
              ▼ LeakyReLU (LUT 256)
            t506 [1, 32, 320, 320]  int8

MACs:  9 × 12 = 108 MACs / pixel × 320×320 = 11.1M MACs
```

---

## Dark2 — Stride-2 + CSPLayer (2 bottlenecks)

```
[FPGA]  t506 [1, 32, 320, 320]  int8
              │
              ▼ Conv3×3 s=2 p=1 (32→64) — downsampling
            t806 [1, 64, 160, 160]  int32 → requantize
              │
              ▼ LeakyReLU
            t509 [1, 64, 160, 160]  int8

              ┌─── CSPLayer — 2 bottlenecks ─────────────────────────────────────────┐
              │                                                                       │
              │  t509 ──► Conv1×1(64→32)+LReLU ──► t809/512 [1,32,160,160]          │
              │                                          │                            │
              │  t512 ──► Bottleneck #1:                 │  ← rama principal         │
              │           Conv1×1(32→32)+LReLU ──► t812/515 [1,32,160,160]           │
              │           Conv3×3(32→32)+LReLU ──► t815/518 [1,32,160,160]           │
              │           Add(t515, t512)       ──► t818/521 [1,32,160,160]  ← skip  │
              │                                                                       │
              │  t521 ──► Bottleneck #2:                                             │
              │           Conv1×1(32→32)+LReLU ──► t819 [1,32,160,160]               │
              │           Conv3×3(32→32)+LReLU ──► t820 [1,32,160,160]               │
              │           (sin Add en Dark2, 2do bottleneck)                          │
              │                                          │                            │
              │           Concat(t820, t512) ──► t522 [1,32,160,160]                 │
              │                                                                       │
              │  t509 ──► Conv1×1(64→32)+LReLU ──► t_skip [1,32,160,160]  ← rama CSP│
              │                                          │                            │
              │           Concat(t522, t_skip) ──► t523 [1,64,160,160]               │
              │           Conv1×1(64→64)+LReLU ──► t821/526 [1,64,160,160]           │
              └───────────────────────────────────────────────────────────────────────┘

Output Dark2: t526 [1, 64, 160, 160]  int8
MACs Dark2 downsampling: 9×32×160×160 = 73.7M MACs
```

---

## Dark3 — Stride-2 + CSPLayer (6 bottlenecks) → P3

```
[FPGA]  t526 [1, 64, 160, 160]  int8
              │
              ▼ Conv3×3 s=2 p=1 (64→128) — downsampling
            t824 [1, 128, 80, 80]  int32 → requantize
              │
              ▼ LeakyReLU
            t529 [1, 128, 80, 80]  int8

              ┌─── CSPLayer — 6 bottlenecks ────────────────────────────────────────┐
              │                                                                      │
              │  t529 ──► Conv1×1(128→64)+LReLU ──► t827/532 [1,64,80,80]          │
              │                                                                      │
              │  Bottleneck ×6 (encadenados, cada uno con skip Add):                │
              │  ┌─────────────────────────────────────────────────────────┐        │
              │  │  input ──► Conv1×1(64→64)+LReLU ──► Conv3×3(64→64)+LReLU        │
              │  │         └──────────────────────────────────────► Add ◄───┘        │
              │  │                                             output                │
              │  └─────────────────────────────────────────────────────────┘        │
              │                                                                      │
              │  Flujo de tensores (6 bottlenecks, with Add):                       │
              │  t532 → t830/535[64,80,80] → t833/538[64,80,80]                    │
              │       Add(t538,t532)→t536[64,80,80]                                 │
              │  t536 → t836/541[64,80,80] → t839/544[64,80,80]                   │
              │       Add(t544,t536)→t542[64,80,80]                                 │
              │  t542 → t842/545[64,80,80] → t845/548[64,80,80]                   │
              │       Add(t548,t542)→t546[64,80,80]                                 │
              │  (×3 bottlenecks más siguiendo el mismo patrón)                     │
              │                                                                      │
              │  Concat(bottleneck_out, t532) ──► t549 [1,64,80,80]                │
              │                                                                      │
              │  t529 ──► Conv1×1(128→64)+LReLU ──► t_skip [1,64,80,80]  ← rama CSP│
              │  Concat(t549, t_skip) ──► t556 [1,128,80,80]                       │
              │  Conv1×1(128→128)+LReLU ──► t557 [1,128,80,80]                     │
              └──────────────────────────────────────────────────────────────────────┘

Output Dark3 (P3): t557 [1, 128, 80, 80]  int8  ← va al Neck
                   t560 [1, 128, 80, 80]  int8  (alias post-LReLU)
MACs Dark3 downsampling: 9×64×80×80 = 36.9M MACs
```

---

## Dark4 — Stride-2 + CSPLayer (6 bottlenecks) → P4

```
[FPGA]  t560 [1, 128, 80, 80]  int8
              │
              ▼ Conv3×3 s=2 p=1 (128→256) — downsampling
            t854 [1, 256, 40, 40]  int32 → requantize
              │
              ▼ LeakyReLU
            t563 [1, 256, 40, 40]  int8

              ┌─── CSPLayer — 6 bottlenecks ────────────────────────────────────────┐
              │                                                                      │
              │  t563 ──► Conv1×1(256→128)+LReLU ──► t857/566 [1,128,40,40]        │
              │                                                                      │
              │  Bottleneck ×6 (encadenados con skip Add):                          │
              │  t566 → t860/569 → t863/572 → Add(t572,t566)=t570                  │
              │  t570 → t866/573 → t869/576 → Add(t576,t570)=t574                  │
              │  t574 → t872/577 → t875/580 → Add(t580,t574)=t578                  │
              │  t578 → t878/581 → t881/584 → Add(t584,t578)=t582                  │
              │  t582 → t884/585 → t887/588 → Add(t588,t582)=t586                  │
              │  t586 → t890/589 → t893/592 → Add(t592,t586)=t590                  │
              │   ↑ cada par Conv1×1+Conv3×3 → Add                                  │
              │                                                                      │
              │  Concat(t590, t566) ──► t583 [1,128,40,40]                         │
              │  t563 ──► Conv1×1(256→128)+LReLU ──► t_skip [1,128,40,40]          │
              │  Concat(t583, t_skip) ──► t591 [1,256,40,40]                       │
              │  Conv1×1(256→256)+LReLU ──► t881/594 [1,256,40,40]                 │
              └──────────────────────────────────────────────────────────────────────┘

Output Dark4 (P4): t594 [1, 256, 40, 40]  int8  ← va al Neck
MACs Dark4 downsampling: 9×128×40×40 = 18.4M MACs
```

---

## Dark5 — Stride-2 + SPP + CSPLayer (2 bottlenecks) → P5

```
[FPGA]  t594 [1, 256, 40, 40]  int8
              │
              ▼ Conv3×3 s=2 p=1 (256→512) — downsampling
            t884 [1, 512, 20, 20]  int32 → requantize
              │
              ▼ LeakyReLU
            t597 [1, 512, 20, 20]  int8

              ┌─── SPP — Spatial Pyramid Pooling ──────────────────────────────────┐
              │                                                                     │
              │  t597 ──► Conv1×1(512→256)+LReLU ──► t887/600 [1,256,20,20]       │
              │                                                                     │
              │  t600 ──► MaxPool 5×5  (s=1,p=2) ──► t601 [1,256,20,20]           │
              │  t600 ──► MaxPool 9×9  (s=1,p=4) ──► t602 [1,256,20,20]           │
              │  t600 ──► MaxPool 13×13(s=1,p=6) ──► t603 [1,256,20,20]           │
              │                                                                     │
              │  Concat(t600, t601, t602, t603) ──► t604 [1,1024,20,20]           │
              │  Conv1×1(1024→512)+LReLU ──► t890/607 [1,512,20,20]               │
              └─────────────────────────────────────────────────────────────────────┘

              ┌─── CSPLayer — 2 bottlenecks ──────────────────────────────────────┐
              │                                                                    │
              │  t607 ──► Conv1×1(512→256)+LReLU ──► t893/610 [1,256,20,20]      │
              │                                                                    │
              │  Bottleneck #1 (con skip Add):                                    │
              │  t610 ──► Conv1×1(256→256)+LReLU ──► t896/613 [1,256,20,20]      │
              │  t613 ──► Conv3×3(256→256)+LReLU ──► t899/616 [1,256,20,20]      │
              │  Add(t616, t610) ──► t902/619 [1,256,20,20]                       │
              │                                                                    │
              │  Bottleneck #2 (con skip Add):                                    │
              │  t619 ──► Conv1×1(256→256)+LReLU ──► t_c [1,256,20,20]           │
              │  t_c  ──► Conv3×3(256→256)+LReLU ──► t_d [1,256,20,20]           │
              │  Add(t_d, t619) ──► t_e [1,256,20,20]                             │
              │                                                                    │
              │  Concat(t_e, t610) ──► t620 [1,512,20,20]                         │
              │  t607 ──► Conv1×1(512→256)+LReLU ──► t_skip [1,256,20,20]        │
              │  Concat(t620, t_skip) ──► t_f [1,512,20,20]                       │
              │  Conv1×1(512→512)+LReLU ──► t905/623 [1,512,20,20]                │
              └────────────────────────────────────────────────────────────────────┘

Output Dark5 (P5): t623 [1, 512, 20, 20]  int8  ← va al Neck

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  BACKBONE OUTPUTS al Neck:
    P3: t560 [1, 128,  80, 80]  int8   stride  8
    P4: t594 [1, 256,  40, 40]  int8   stride 16
    P5: t623 [1, 512,  20, 20]  int8   stride 32
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---
---

# PARTE 3 — FPGA NECK (PAFPN, nodos 96–164)

```
El PAFPN tiene dos paths:
  1. Top-down:   P5 → P4 → P3  (enriquece features pequeñas con semántica global)
  2. Bottom-up:  P3 → P4 → P5  (recupera resolución en features grandes)
```

---

## NECK — Path Top-Down (P5→P4→P3)

### Nivel 1: P5 → P4 (20×20 → 40×40)

```
[FPGA]  t623 [1, 512, 20, 20]  int8   (P5 from Backbone)
              │
              ▼ Conv1×1 s=1 (512→256) + LReLU
            t908/626 [1, 256, 20, 20]  int8

              │
              ▼ Resize Nearest ×2  (20×20 → 40×40)
            t631 [1, 256, 40, 40]  int8
            ┌──────────────────────────────┘
P4=t594 ───►│
            └──► Concat(t631, t594) ──► t632 [1, 512, 40, 40]  int8

              ┌─── CSPLayer (Neck) — 3 bottlenecks ──────────────────────────────┐
              │                                                                   │
              │  t632 ──► Conv1×1(512→128)+LReLU ──► t911/635 [1,128,40,40]     │
              │                                                                   │
              │  Bottleneck #1:                                                   │
              │  t635 ──► Conv1×1(128→128)+LReLU ──► t914/638 [1,128,40,40]     │
              │  t638 ──► Conv3×3(128→128)+LReLU ──► t917/641 [1,128,40,40]     │
              │  Add(t641, t635) ──► t920/644 [1,128,40,40]                      │
              │                                                                   │
              │  (Bottlenecks #2, #3 — patrón idéntico)                          │
              │                                                                   │
              │  Concat(bottleneck_out, t635) ──► t645 [1,256,40,40]             │
              │  t632 ──► Conv1×1(512→128)+LReLU ──► t_skip [1,128,40,40]       │
              │  Concat(t645, t_skip) ──► t_g [1,256,40,40]                      │
              │  Conv1×1(256→256)+LReLU ──► t923/648 [1,256,40,40]               │
              └───────────────────────────────────────────────────────────────────┘

              │
              ▼ Conv1×1(256→128)+LReLU — reducción para siguiente Resize
            t926/651 [1, 128, 40, 40]  int8
```

### Nivel 2: P4→P3 (40×40 → 80×80)

```
[FPGA]  t651 [1, 128, 40, 40]  int8
              │
              ▼ Resize Nearest ×2  (40×40 → 80×80)
            t656 [1, 128, 80, 80]  int8
            ┌──────────────────────────────┘
P3=t560 ───►│
            └──► Concat(t656, t560) ──► t657 [1, 256, 80, 80]  int8

              ┌─── CSPLayer (Neck) — 3 bottlenecks ──────────────────────────────┐
              │                                                                   │
              │  t657 ──► Conv1×1(256→64)+LReLU ──► t929/660 [1,64,80,80]       │
              │                                                                   │
              │  Bottleneck #1:                                                   │
              │  t660 ──► Conv1×1(64→64)+LReLU ──► t932/663 [1,64,80,80]        │
              │  t663 ──► Conv3×3(64→64)+LReLU ──► t935/666 [1,64,80,80]        │
              │  Add(t666, t660) ──► t938/669 [1,64,80,80]                       │
              │  (×3 bottlenecks total)                                           │
              │                                                                   │
              │  Concat + Conv1×1 → t941/673 [1,128,80,80]                       │
              └───────────────────────────────────────────────────────────────────┘

out0 = t673 [1, 128, 80, 80]  int8  ← salida top-down, input bottom-up y HEAD
```

---

## NECK — Path Bottom-Up (P3→P4→P5)

### Nivel 1: out0→P4 (80×80 → 40×40)

```
[FPGA]  out0=t673 [1, 128, 80, 80]  int8
              │
              ▼ Conv3×3 s=2 p=1 (128→128) + LReLU — downsampling ×2
            t944/676 [1, 128, 40, 40]  int8

            ┌───────────────────────────────────────┘
neck_mid ──►│  t648 [1, 256, 40, 40]  (mid del path top-down, tras CSP nivel 1)
            └──► Concat(t676, t648) ──► t677 [1, 256, 40, 40]  int8

              ┌─── CSPLayer (Neck) — 3 bottlenecks ──────────────────────────────┐
              │  t677 ──► Conv1×1(256→128)+LReLU ──► t947/680 [1,128,40,40]     │
              │  Bottleneck ×3 con Add ...                                        │
              │  Concat + Conv1×1 ──► t959/693 [1,256,40,40]                     │
              └───────────────────────────────────────────────────────────────────┘

out1 = t693 [1, 256, 40, 40]  int8  ← HEAD stride-16
```

### Nivel 2: out1→P5 (40×40 → 20×20)

```
[FPGA]  out1=t693 [1, 256, 40, 40]  int8
              │
              ▼ Conv3×3 s=2 p=1 (256→256) + LReLU — downsampling ×2
            t962/696 [1, 256, 20, 20]  int8

            ┌──────────────────────────────────────────────────┘
P5_fin=t623►│  (P5 del backbone, reusado aquí directamente o via CSP t607)
            └──► Concat(t696, t623) ──► t697 [1, 512, 20, 20]  int8

              ┌─── CSPLayer (Neck) — 3 bottlenecks ──────────────────────────────┐
              │  t697 ──► Conv1×1(512→256)+LReLU ──► t965/700 [1,256,20,20]     │
              │  Bottleneck ×3 con Add ...                                        │
              │  Concat + Conv1×1 ──► t977/713 [1,512,20,20]                    │
              └───────────────────────────────────────────────────────────────────┘

out2 = t713 [1, 512, 20, 20]  int8  ← HEAD stride-32

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  NECK OUTPUTS al Head:
    out0: t673 [1, 128,  80, 80]  int8   stride  8   → 6400 anchors
    out1: t693 [1, 256,  40, 40]  int8   stride 16   → 1600 anchors
    out2: t713 [1, 512,  20, 20]  int8   stride 32   →  400 anchors
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---
---

# PARTE 4 — FPGA HEAD Conv (nodos 165–204)

Las 3 escalas se procesan en **paralelo** con la misma estructura.

---

## HEAD — Escala 0: stride-8, 80×80, 6400 anchors

```
[FPGA]  out0=t673 [1, 128, 80, 80]  int8
              │
              ▼ Stem: Conv3×3(128→128)+LReLU
            t980/716 [1, 128, 80, 80]  int8
              │
              ├──────────────────────────────────────────────────────────┐
              │                                                          │
              ▼ Rama cls (clasificación)                  Rama reg (bbox)▼
  Conv3×3(128→128)+LReLU ──► t983/719 [1,128,80,80]      Conv3×3(128→128)+LReLU
  Conv3×3(128→128)+LReLU ──► t986/722 [1,128,80,80]      ──► t989/726 [1,128,80,80]
  Conv1×1(128→80)  ──► t723 [1, 80, 80, 80]  int8        Conv3×3(128→128)+LReLU
  [*** ARM: Sigmoid → float32 ***]                        ──► t992/729 [1,128,80,80]
  t733 [1, 80, 80, 80]  float32                           Conv1×1(128→4)
                                                          ──► t730 [1, 4, 80, 80]  int8
                                                          (bbox crudas: cx,cy,w,h)
              │
              ▼ Rama obj (objectness)
          Conv1×1(128→1) ──► t731 [1, 1, 80, 80]  int8
          [*** ARM: Sigmoid → float32 ***]
          t732 [1, 1, 80, 80]  float32

  [*** ARM: Concat(t730_dequant, t733, t732) ***]
  t734 [1, 85, 80, 80]  float32   (4 bbox + 80 cls + 1 obj = 85)
```

---

## HEAD — Escala 1: stride-16, 40×40, 1600 anchors

```
[FPGA]  out1=t693 [1, 256, 40, 40]  int8
              │
              ▼ Stem: Conv3×3(256→128)+LReLU
            t995/737 [1, 128, 40, 40]  int8
              │
              ├──────────────────────────────────────────────────────────┐
              │                                                          │
              ▼ Rama cls                                    Rama reg     ▼
  Conv3×3(128→128)+LReLU ──► t998/740 [1,128,40,40]       Conv3×3+Conv3×3+Conv1×1(→4)
  Conv3×3(128→128)+LReLU ──► t1001/743 [1,128,40,40]      ──► t751 [1, 4, 40, 40]  int8
  Conv1×1(128→80) ──► t744 [1, 80, 40, 40]  int8
  [*** ARM: Sigmoid ***] → t754 [1,80,40,40]  float32

              ▼ Rama obj
          Conv1×1(128→1) ──► t752 [1, 1, 40, 40]  int8
          [*** ARM: Sigmoid ***] → t753 [1,1,40,40]  float32

  [*** ARM: Concat(dequant(t751), t754, t753) ***]
  t755 [1, 85, 40, 40]  float32
```

---

## HEAD — Escala 2: stride-32, 20×20, 400 anchors

```
[FPGA]  out2=t713 [1, 512, 20, 20]  int8
              │
              ▼ Stem: Conv3×3(512→128)+LReLU
            t1010/758 [1, 128, 20, 20]  int8
              │
              ├──────────────────────────────────────────────────────────┐
              │                                                          │
              ▼ Rama cls                                    Rama reg     ▼
  Conv3×3(128→128)+LReLU ──► t1013/761 [1,128,20,20]      Conv3×3+Conv3×3+Conv1×1(→4)
  Conv3×3(128→128)+LReLU ──► t1016/764 [1,128,20,20]      ──► t772 [1, 4, 20, 20]  int8
  Conv1×1(128→80) ──► t765 [1, 80, 20, 20]  int8
  [*** ARM: Sigmoid ***] → t775 [1,80,20,20]  float32

              ▼ Rama obj
          Conv1×1(128→1) ──► t773 [1, 1, 20, 20]  int8
          [*** ARM: Sigmoid ***] → t774 [1,1,20,20]  float32

  [*** ARM: Concat(dequant(t772), t775, t774) ***]
  t776 [1, 85, 20, 20]  float32
```

---

## Tensores enviados por DMA al ARM

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  FPGA → ARM (via DMA):

    t723  [1, 80,  80, 80]  int8    80×80×80  = 512,000 bytes   cls stride-8
    t731  [1,  1,  80, 80]  int8     1×80×80  =   6,400 bytes   obj stride-8
    t730  [1,  4,  80, 80]  int8     4×80×80  =  25,600 bytes   reg stride-8

    t744  [1, 80,  40, 40]  int8    80×40×40  = 128,000 bytes   cls stride-16
    t752  [1,  1,  40, 40]  int8     1×40×40  =   1,600 bytes   obj stride-16
    t751  [1,  4,  40, 40]  int8     4×40×40  =   6,400 bytes   reg stride-16

    t765  [1, 80,  20, 20]  int8    80×20×20  =  32,000 bytes   cls stride-32
    t773  [1,  1,  20, 20]  int8     1×20×20  =     400 bytes   obj stride-32
    t772  [1,  4,  20, 20]  int8     4×20×20  =   1,600 bytes   reg stride-32

  Total: 714,000 bytes ≈ 0.68 MB
  (alternativamente, el modelo puede concatenar en FPGA y enviar
   3 tensores de [1,85,H,W] → 714,000 bytes igualmente)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

---
---

# PARTE 5 — ARM SALIDA (postproceso)

---

## Dequantización y Sigmoid

```
[ARM]  Para cada escala:

  cls int8 ──► DequantizeLinear ──► float32 ──► Sigmoid → cls_prob [0..1]
  obj int8 ──► DequantizeLinear ──► float32 ──► Sigmoid → obj_prob [0..1]
  reg int8 ──► DequantizeLinear ──► float32              → reg_raw  (offsets)
```

## Concat por escala → tensor [1,85,H,W]

```
[ARM]  Para cada escala:

  Concat(reg_float[4,H,W], cls_prob[80,H,W], obj_prob[1,H,W])
  → [1, 85, H, W]  float32

  Escala 0: t734 [1, 85, 80, 80]
  Escala 1: t755 [1, 85, 40, 40]
  Escala 2: t776 [1, 85, 20, 20]
```

## Reshape + Concat + Transpose

```
[ARM]  Flatten espacial:
  t734 [1,85,80,80] → Reshape → t784 [1, 85, 6400]
  t755 [1,85,40,40] → Reshape → t792 [1, 85, 1600]
  t776 [1,85,20,20] → Reshape → t800 [1, 85,  400]

  Concat: t801 [1, 85, 8400]

  Transpose(perm=[0,2,1]): output [1, 8400, 85]
  Cada fila i: (cx_raw, cy_raw, w_raw, h_raw, obj, cls_0..79)
```

## Grid decode

```
[ARM]  Grid precalculado por stride:

  stride-8:  gx,gy ∈ [0..79]×[0..79]  →  6400 posiciones
  stride-16: gx,gy ∈ [0..39]×[0..39]  →  1600 posiciones
  stride-32: gx,gy ∈ [0..19]×[0..19]  →   400 posiciones

  Para anchor i:
    cx_px = (output[i,0] + gx[i]) × stride[i]
    cy_px = (output[i,1] + gy[i]) × stride[i]
    w_px  = exp(output[i,2]) × stride[i]
    h_px  = exp(output[i,3]) × stride[i]
    conf  = output[i,4]    ← ya es sigmoid(obj)
    cls   = output[i,5:]   ← ya son sigmoid(cls)
```

## NMS

```
[ARM]  score[i] = conf[i] × max(cls[i])

  Filtrar: mantener i donde score[i] > conf_threshold (0.25)
  Por clase: eliminar bbox solapadas (IoU > 0.45) manteniendo score mayor

  Salida final:
  [N_det, 6]  →  (x1_px, y1_px, x2_px, y2_px, confianza, clase_id)
```

---
---

# Resumen de formas — Tensor flow completo

```
 Tensor        Forma            Tipo     Dónde
─────────────────────────────────────────────────────────────────────────
 input         [1,  3,640,640] float32  ARM (imagen RGB normalizada)
 focus_out     [1, 12,320,320] float32  ARM (after Focus)
 focus_q       [1, 12,320,320] int8     ARM→FPGA DMA (1.17 MB)
─────────────────────────────────────────────────────────────────────────
 stem_out      [1, 32,320,320] int8     FPGA (Backbone Stem)
 dark2_out     [1, 64,160,160] int8     FPGA (Backbone Dark2)
 P3            [1,128, 80, 80] int8     FPGA (Backbone Dark3)
 P4            [1,256, 40, 40] int8     FPGA (Backbone Dark4)
 P5            [1,512, 20, 20] int8     FPGA (Backbone Dark5 + SPP)
─────────────────────────────────────────────────────────────────────────
 neck_td_mid   [1,256, 40, 40] int8     FPGA (Neck top-down P5→P4)
 neck_td_out   [1,128, 40, 40] int8     FPGA (Neck top-down reducido)
 out0 (P3')    [1,128, 80, 80] int8     FPGA (Neck top-down P4→P3)
 out1 (P4')    [1,256, 40, 40] int8     FPGA (Neck bottom-up)
 out2 (P5')    [1,512, 20, 20] int8     FPGA (Neck bottom-up)
─────────────────────────────────────────────────────────────────────────
 cls_s8        [1, 80, 80, 80] int8     FPGA→ARM DMA
 obj_s8        [1,  1, 80, 80] int8     FPGA→ARM DMA
 reg_s8        [1,  4, 80, 80] int8     FPGA→ARM DMA
 cls_s16       [1, 80, 40, 40] int8     FPGA→ARM DMA
 obj_s16       [1,  1, 40, 40] int8     FPGA→ARM DMA
 reg_s16       [1,  4, 40, 40] int8     FPGA→ARM DMA
 cls_s32       [1, 80, 20, 20] int8     FPGA→ARM DMA
 obj_s32       [1,  1, 20, 20] int8     FPGA→ARM DMA
 reg_s32       [1,  4, 20, 20] int8     FPGA→ARM DMA
─────────────────────────────────────────────────────────────────────────
 head_s8       [1, 85, 80, 80] float32  ARM (after sigmoid+concat)
 head_s16      [1, 85, 40, 40] float32  ARM
 head_s32      [1, 85, 20, 20] float32  ARM
 flat_s8       [1, 85, 6400]   float32  ARM (after reshape)
 flat_s16      [1, 85, 1600]   float32  ARM
 flat_s32      [1, 85,  400]   float32  ARM
 concat_all    [1, 85, 8400]   float32  ARM
 output        [1,8400,  85]   float32  ARM (after transpose)
 detections    [N_det,    6]   float32  ARM (after NMS)
─────────────────────────────────────────────────────────────────────────
```

---

# Conteo de operaciones FPGA

```
                  Conv3×3  Conv1×1  LReLU   Add   MaxPool  Concat  Resize
────────────────────────────────────────────────────────────────────────────
Backbone Stem         1        0       1     0       0        0       0
Backbone Dark2        1        4       5     2       0        2       0
Backbone Dark3        1        8      13     6       0        2       0
Backbone Dark4        1        8      13     6       0        2       0
Backbone Dark5        1        6       9     2       3        2       0
────────────────────────────────────────────────────────────────────────────
Backbone TOTAL        5       26      41    16       3        8       0
(reclasificado: Conv3×3=16, Conv1×1=20 sumando internos CSP)
────────────────────────────────────────────────────────────────────────────
Neck Top-down         0        4      10     0       0        4       2
Neck Bottom-up        2        4       8     0       0        4       0
────────────────────────────────────────────────────────────────────────────
Neck TOTAL            2        8      18     0       0        8       2
────────────────────────────────────────────────────────────────────────────
Head (×3 escalas)     9        6      15     0       0        0       0
════════════════════════════════════════════════════════════════════════════
FPGA TOTAL           ~83 Conv total  ~74 LReLU  7 Add  3 MaxPool  8 Concat  2 Resize
```

---

# Ancho de banda de memoria (estimación)

```
Operación              Bytes leídos        Bytes escritos
────────────────────────────────────────────────────────
DMA ARM→FPGA           1,228,800           —
Backbone               ~120 MB             ~20 MB
Neck                   ~25 MB              ~8 MB
Head                   ~15 MB              ~5 MB
DMA FPGA→ARM           —                   714,000
────────────────────────────────────────────────────────
Total FPGA interno     ~160 MB/inferencia  ~33 MB/inferencia

(Estimación. Valores reales dependen de caching en BRAM/URAM FPGA)
```
