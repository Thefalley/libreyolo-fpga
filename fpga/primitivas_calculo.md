# Primitivas de Cálculo — yolox_s_leaky INT8
## Guía de implementación FPGA

---

## Arquitectura general y partición HW/SW

```
┌──────────────────────────────────────────────────────────────────────────┐
│                            yolox_s_leaky                                 │
│                                                                          │
│  ┌───────────────────┐   ┌──────────────────┐   ┌─────────────────────┐ │
│  │     BACKBONE      │   │   NECK (PAFPN)   │   │        HEAD         │ │
│  │   CSPDarknet-S    │──►│ Feature Pyramid  │──►│  Decoupled detect.  │ │
│  │                   │   │ Path Aggregation │   │  cls / reg / obj    │ │
│  │  36 Conv          │   │  31 Conv         │   │  16 Conv            │ │
│  │  36 LReLU         │   │  28 LReLU        │   │  10 LReLU           │ │
│  │   7 Add           │   │   2 Resize       │   │   6 Sigmoid (ARM)   │ │
│  │   3 MaxPool       │   │   8 Concat       │   │                     │ │
│  │   6 Concat        │   │                  │   │                     │ │
│  └───────────────────┘   └──────────────────┘   └─────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────┘

  ARM entrada          ◄──────────── FPGA (int8) ────────────►   ARM salida

  Focus layer (Slice)  Backbone + Neck + Head Conv              Sigmoid ×6
  Quantize → int8 ───►                       ───► int8 por DMA ─► Reshape
                                                                  Transpose
                                                                  Grid decode
                                                                  NMS
```

### ¿Qué está en la FPGA?

**Todo lo que es Conv + LeakyReLU está en la FPGA**, sin importar si es backbone, neck o head:

| Bloque    | Nodos ONNX | Conv | LReLU | Add | MaxPool | Resize | Concat | Sigmoid | FPGA |
|-----------|-----------|------|-------|-----|---------|--------|--------|---------|------|
| Backbone  | 0 – 95    | 36   | 36    | 7   | 3       | 0      | 6      | 0       | ✅   |
| Neck      | 96 – 164  | 31   | 28    | 0   | 0       | 2      | 8      | 0       | ✅   |
| Head Conv | 165 – 204 | 16   | 10    | 0   | 0       | 0      | 4      | 0       | ✅   |
| Head dec. | —         | 0    | 0     | 0   | 0       | 0      | 0      | 6       | ❌ ARM |
| Focus     | —         | 0    | 0     | 0   | 0       | 0      | 0      | 0       | ❌ ARM |

---

## Nota previa: BatchNorm fusionado

El modelo exportado **no contiene nodos BatchNorm**. Durante el export a ONNX los
parámetros de BatchNorm (γ, β, μ, σ²) se absorben dentro de los pesos y bias de cada Conv:

```
weight_final[c] = weight[c] × (γ[c] / √(var[c] + ε))
bias_final[c]   = β[c] − mean[c] × γ[c] / √(var[c] + ε)
```

Todo Conv ya lleva la normalización incorporada. En hardware solo existe **Conv + bias**.

---

## Cuantización QDQ — el esquema base

Cada tensor tiene asociado un **factor de escala** y un **zero point**:

```
valor_real ≈ (valor_int8 − zero_point) × scale
```

El flujo completo de un bloque Conv cuantizado:

```
int8_input  ──► DequantizeLinear ──► float32 ──┐
                                               ├─► Conv ──► float32 ──► QuantizeLinear ──► int8_output
int8_weight ──► DequantizeLinear ──► float32 ──┘
```

En hardware FPGA esto se implementa directamente como:

```
int8 × int8 → int32 (MAC) → escalar y redondear → int8
```

El factor de escala se precalcula y se aplica como un multiplicador fijo o shift aritmético.

---
---

# BLOQUE ARM — ENTRADA

---

## 1. Focus Layer
> **Dónde:** ARM (preproceso antes del DMA)

### Qué hace

Transforma la imagen tomando píxeles alternos en filas y columnas, produciendo
4 sub-imágenes que se concatenan por el eje de canales (space-to-depth ×2).

```
Input:  [1,  3, 640, 640]  float32
Output: [1, 12, 320, 320]  float32  →  int8 (QuantizeLinear antes del DMA)
```

### Ejemplo con imagen 4×4 de 1 canal

```
Imagen original (4×4):

  col:  0    1    2    3
row 0 [ 10,  20,  30,  40 ]
row 1 [ 50,  60,  70,  80 ]
row 2 [ 90, 100, 110, 120 ]
row 3 [130, 140, 150, 160 ]
```

Se extraen 4 sub-imágenes de 2×2 según paridad de fila/columna:

```
TL (par,par)      BL (impar,par)    TR (par,impar)    BR (impar,impar)
┌────────┐         ┌────────┐         ┌────────┐         ┌────────┐
│ 10  30 │         │ 50  70 │         │ 20  40 │         │ 60  80 │
│ 90 110 │         │130 150 │         │100 120 │         │140 160 │
└────────┘         └────────┘         └────────┘         └────────┘
canales 0,1,2     canales 3,4,5      canales 6,7,8     canales 9,10,11
```

Output concatenado por canal:

```
Output [1, 4, 2, 2]  (C=1 → C×4=4 canales):

canal 0: [ 10,  30,  90, 110 ]   ← TL
canal 1: [ 50,  70, 130, 150 ]   ← BL
canal 2: [ 20,  40, 100, 120 ]   ← TR
canal 3: [ 60,  80, 140, 160 ]   ← BR
```

### Fórmula

```
output[s*C + c, h, w] = input[c, 2h + roff[s], 2w + coff[s]]

  s    roff  coff   sub-imagen
  0     0     0       TL
  1     1     0       BL
  2     0     1       TR
  3     1     1       BR
```

### En el modelo real

```
input:  [1,  3, 640, 640]  float32
output: [1, 12, 320, 320]  float32

Tras QuantizeLinear:
output: [1, 12, 320, 320]  int8   ← viaja por DMA al FPGA
```

---
---

# BLOQUE FPGA — BACKBONE  (CSPDarknet-S, nodos ONNX 0–95)

```
Input DMA:  [1, 12, 320, 320]  int8

Estructura:
  Stem   → Conv3×3(12→32)   + LReLU                         [1, 32, 320, 320]
  Dark2  → Conv3×3 s=2(32→64)  + CSPLayer (bottlenecks+Add) [1, 64, 160, 160]
  Dark3  → Conv3×3 s=2(64→128) + CSPLayer                   [1,128,  80,  80] ← P3
  Dark4  → Conv3×3 s=2(128→256)+ CSPLayer                   [1,256,  40,  40] ← P4
  Dark5  → Conv3×3 s=2(256→512)+ SPP(MaxPool×3) + CSPLayer  [1,512,  20,  20] ← P5

Salidas al Neck (3 escalas):
  P3: [1, 128, 80, 80]  stride 8   → objetos pequeños
  P4: [1, 256, 40, 40]  stride 16
  P5: [1, 512, 20, 20]  stride 32  → objetos grandes

Operaciones: Conv×36  LeakyReLU×36  Add×7  MaxPool×3  Concat×6
```

---

## 2. Conv3×3
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅
>
> - **Backbone:** stem (s=1, 12→32) + downsampling (s=2, ×4) + CSPLayer internos
> - **Neck:** bottom-up path (s=2, ×2) + CSPLayer internos
> - **Head:** stem por escala (Cin→128) + ramas cls y reg (128→128, ×2 por rama)

### Qué hace

Convolución 2D estándar. Es la operación más costosa computacionalmente.
**Pesos int8, bias int32** (BN fusionado).

```
Input:   [B, Cin,  H,   W  ]  int8
Pesos:   [Cout, Cin, 3, 3  ]  int8
Bias:    [Cout]               int32
Output:  [B, Cout, H',  W' ]  int8    (H' = H/stride)
```

### Ejemplo numérico: 1 canal de salida, ventana 3×3

```
Activación de entrada int8 (mostramos ventana 3×3):

┌──────────────────┐
│  2   5   1       │
│  3   8   4   ... │
│  1   6   2       │
└──────────────────┘

Filtro int8 (3×3):

┌────────────┐
│  1  -1   0 │
│  2   3  -1 │
│  0   1   2 │
└────────────┘

Bias int32: b = 10
```

MAC acumulado en int32:

```
acum  =  2×1  +  5×(−1) +  1×0
       + 3×2  +  8×3    +  4×(−1)
       + 1×0  +  6×1    +  2×2

      =  2 − 5 + 0 + 6 + 24 − 4 + 0 + 6 + 4  =  33   (int32)

acum += bias → 33 + 10 = 43  (int32)
```

Requantización a int8:

```
scale_total  = scale_weight × scale_act = 0.04 × 0.02 = 0.0008
scale_output = 0.035
factor       = 0.0008 / 0.035 ≈ 0.0229

output_int8 = clamp(round(43 × 0.0229), −128, 127) = 1
```

### Esquema de hardware

```
Para cada pixel (h,w) y canal de salida cout:

  acum = 0  (int32)

  for cin in [0, Cin):
    for kh in [0, 1, 2]:
      for kw in [0, 1, 2]:
        acum += int8_input[cin, h×s+kh, w×s+kw]   ← int8
              × int8_weight[cout, cin, kh, kw]      ← int8
              ──────────────────────────────────────
              MAC int8×int8 → acumula en int32 (sin overflow)

  acum += bias[cout]       (int32)
  out   = requantize(acum) (int32 → int8)
```

### Instancias en el modelo real

```
Backbone — Stem:
  [1,12,320,320] → Conv3×3 s=1(12→32) → [1,32,320,320]   108 MACs/pixel

Backbone — Dark2..5 (downsampling, stride=2):
  [1,32,320,320] → Conv3×3 s=2(32→64) → [1,64,160,160]   288 MACs/pixel
  ... (×4 capas de downsampling)

Neck — bottom-up (stride=2):
  [1,128,80,80] → Conv3×3 s=2(128→256) → [1,256,40,40]   1152 MACs/pixel

Head — stem por escala:
  [1,128,80,80] → Conv3×3 s=1(128→128) → [1,128,80,80]   1152 MACs/pixel
```

---

## 3. Conv1×1
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅
>
> - **Backbone:** bottleneck de los bloques CSP (reducción/expansión de canales)
> - **Neck:** reducción de canales antes de Resize + bottleneck CSP
> - **Head:** capas finales de predicción (cls→80, reg→4, obj→1)

### Qué hace

Igual que Conv3×3 pero kernel 1×1. Sin contexto espacial, solo mezcla de canales.
Mucho más barato: **Cin MACs por pixel** (vs 9×Cin en Conv3×3).

```
Input:   [B, Cin,  H, W]  int8
Pesos:   [Cout, Cin, 1, 1]  int8
Bias:    [Cout]              int32
Output:  [B, Cout, H, W]  int8
```

### Ejemplo numérico: 4 canales de entrada, 1 de salida

```
Activación en pixel (h,w) — 4 canales:
  input = [ 3, −2, 7, 1 ]  (int8)

Filtro del canal de salida 0:
  weight = [ 2, 1, −1, 3 ]  (int8)

bias[0] = 5  (int32)

acum = 3×2 + (−2)×1 + 7×(−1) + 1×3
     = 6 − 2 − 7 + 3 = 0

acum += bias → 0 + 5 = 5  (int32)
output_int8 = requantize(5) ≈ 1
```

### Esquema

```
  acum = 0  (int32)
  for cin in [0, Cin):
    acum += int8_input[cin, h, w] × int8_weight[cout, cin]
  acum += bias[cout]
  out   = requantize(acum)
```

### Instancias destacadas

```
Backbone — CSP bottleneck:    64→32,  128→64,  256→128  (mezcla interna)
Neck     — reducción FPN:    512→256, 256→128            (antes de Resize)
Head     — predicciones:     128→80  (clases)
                             128→4   (bbox: cx,cy,w,h)
                             128→1   (objectness)
```

---

## 4. LeakyReLU
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅ (sigue a cada Conv en los tres bloques)

### Qué hace

Función de activación no lineal. Sigue inmediatamente a cada Conv (excepto las
capas finales de predicción del head, que van directo a Sigmoid).
En int8 se implementa como una **LUT de 256 entradas**.

```
if x >= 0:  salida = x
if x <  0:  salida = round(x × 0.1)
## suma al resultado un 0.5 para redondear. y lueog lo shiftea eso hay que tenerlo en cuenta...
```

### Tabla de valores

```
int8 entrada  │  operación float  │  salida int8
──────────────┼───────────────────┼─────────────
     127      │   127 × 1.0       │    127
      10      │    10 × 1.0       │     10
       1      │     1 × 1.0       │      1
       0      │     0 × 1.0       │      0
      −1      │    −1 × 0.1 = −0.1│      0
      −5      │    −5 × 0.1 = −0.5│     −1
     −10      │   −10 × 0.1 = −1.0│     −1
     −20      │   −20 × 0.1 = −2.0│     −2
     −50      │   −50 × 0.1 = −5.0│     −5
    −100      │  −100 × 0.1 =−10.0│    −10
    −128      │  −128 × 0.1 =−12.8│    −13
```

### En hardware FPGA

```
LUT[256] precalculada en síntesis:
  índice 0..255 → uint8(input) → salida int8

output = LUT[ (uint8) input ]

Coste: 0 MACs, 1 acceso a tabla, latencia = 1 ciclo.
Tamaño: 256 bytes de BRAM o registros.
```

---

## 5. Add — skip connections
> **Dónde:** Backbone ✅ · Neck ✗ · Head ✗
>
> Solo en el Backbone, dentro de los bloques CSP (conexiones residuales).

### Qué hace

Suma elemento a elemento de dos tensores int8. Los tensores pueden tener
distintos factores de escala, por lo que se requiere una requantización.

```
Input A: [B, C, H, W]  int8  (scale_A, zp_A)
Input B: [B, C, H, W]  int8  (scale_B, zp_B)
Output:  [B, C, H, W]  int8  (scale_out, zp_out)
```

### Ejemplo numérico

```
Pixel A:  int8=40  scale_A=0.05  zp_A=0   →  real = 40 × 0.05 = 2.0
Pixel B:  int8=20  scale_B=0.10  zp_B=0   →  real = 20 × 0.10 = 2.0

Suma real:  2.0 + 2.0 = 4.0

Requantize (scale_out=0.04, zp_out=0):
  out_int8 = clamp(round(4.0 / 0.04), −128, 127) = 100 
  ## (aqui realmente hacer primero una suma de 0.5 y elugo lo shiftea. para hacer el redondeo.)
  ## realmente no entiendo porque en el round tiene una division de 0.04? realmente porque es eso?
```

### En hardware (sin float)

```
Convertir ambas entradas a escala común antes de sumar:

  A_rescaled = round(A × scale_A / scale_out)   (multiplicador fijo)
  B_rescaled = round(B × scale_B / scale_out)
  out_int8   = clamp(A_rescaled + B_rescaled, −128, 127)

Ejemplo visual (bloque CSP en Dark3):

  ┌─────────────┐
  │  Conv1×1    │──────────────────────────┐
  │  Conv3×3    │                          │ skip
  │  Conv1×1    │──► [feature A int8]      │ connection
  └─────────────┘           │              │
                            ▼              ▼
                          Add ──► [salida int8]
```

---

## 6. MaxPool 5×5 — SPP block
> **Dónde:** Backbone ✅ · Neck ✗ · Head ✗
>
> Solo en el Backbone, dentro del bloque SPP (Spatial Pyramid Pooling) de Dark5.
> Se aplican 3 MaxPool en paralelo con tamaños 5×5, 9×9 y 13×13 (todos stride=1).

### Qué hace

Pooling de máximo en ventana 5×5, stride=1, padding=2.
**Sin MACs**, solo comparaciones entre enteros.

```
Input:  [B, C, H, W]  int8
Output: [B, C, H, W]  int8   (misma resolución, stride=1)
```

### Ejemplo numérico: ventana 3×3 (simplificado)

```
Ventana de activaciones int8:

┌──────────────────┐
│  3   9   2       │
│  7   5  −1   ... │
│ −3   8   4       │
└──────────────────┘

max(3, 9, 2, 7, 5, −1, −3, 8, 4) = 9

output[h, w] = 9  (int8)
```

### En el modelo real (ventana 5×5)

```
for h, w:
  max_val = −128  (mínimo int8)
  for kh in [0..4]:
    for kw in [0..4]:
      val = input[h + kh − 2, w + kw − 2]
      if val > max_val: max_val = val
  output[h, w] = max_val

Coste: 24 comparaciones int8 por pixel. 0 multiplicaciones.
```

### Rol en el SPP

```
input [1,512,20,20]
  ├─► MaxPool5×5  ──┐
  ├─► MaxPool9×9  ──┤── Concat ──► [1,2048,20,20] ──► Conv1×1 ──► [1,512,20,20]
  └─► MaxPool13×13──┘
```

---
---

# BLOQUE FPGA — NECK  (PAFPN, nodos ONNX 96–164)

```
Entradas: P3[1,128,80,80]  P4[1,256,40,40]  P5[1,512,20,20]  int8

Path top-down (enriquece features pequeñas con contexto global):
  P5 ──► Conv1×1(512→256) + LReLU ──► Resize×2 ──────────────┐
                                      [1,256,40,40]            │
  P4 ──────────────────────────────────────────────────────────┤
                                                    Concat [1,512,40,40]
                                                      │
                                                 CSPLayer [1,256,40,40]
                                                      │
                                         Conv1×1(256→128) + LReLU
                                              Resize×2
                                         [1,128,80,80]
  P3 ──────────────────────────────────────── Concat [1,256,80,80]
                                                CSPLayer → out0[1,128,80,80]

Path bottom-up (recupera resolución para objetos grandes):
  out0 ──► Conv3×3 s=2 ──► Concat(CSP_mid) ──► CSPLayer → out1[1,256,40,40]
  out1 ──► Conv3×3 s=2 ──► Concat(P5)      ──► CSPLayer → out2[1,512,20,20]

Salidas al Head:
  out0: [1, 128, 80, 80]  stride 8
  out1: [1, 256, 40, 40]  stride 16
  out2: [1, 512, 20, 20]  stride 32

Operaciones: Conv×31  LeakyReLU×28  Resize×2  Concat×8
```

---

## 7. Concat — concatenación de feature maps
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅
>
> - **Backbone (×6):** unión de ramas dentro de bloques CSP
> - **Neck (×8):** mezcla de escalas en el FPN (punto clave de la pirámide)
> - **Head (×4):** concatenación de salidas de las 3 escalas

### Qué hace

Concatena tensores por el eje de canales.
**Operación de memoria pura, cero cómputo aritmético.**

```
Tensor A: [B, C1, H, W]  int8
Tensor B: [B, C2, H, W]  int8
Output:   [B, C1+C2, H, W]  int8
```

### Ejemplo: fusión FPN en el Neck (P4 + Resize(P5))

```
Resize(P5):  [1, 256, 40, 40]  int8   ← contexto global (objetos grandes)
P4:          [1, 256, 40, 40]  int8   ← features medias

Concat por eje canal:

  ch 0..255  → de Resize(P5)   ← información semántica profunda
  ch 256..511→ de P4           ← información espacial media

Output: [1, 512, 40, 40]  int8   → entra al CSPLayer del Neck
```

### En hardware

```
En memoria NCHW:

  Tensor A ocupa bytes [0 .. C1×H×W × sizeof(int8)]
  Tensor B ocupa bytes [C1×H×W .. (C1+C2)×H×W × sizeof(int8)]

Solo es una copia de dos bloques de memoria contiguos. Sin operaciones aritméticas.
```

---

## 8. Resize Nearest ×2 — upsampling FPN
> **Dónde:** Backbone ✗ · Neck ✅ · Head ✗
>
> Solo en el Neck, en el path top-down del FPN. Ocurre 2 veces:
> P5 (20×20 → 40×40) y el resultado intermedio (40×40 → 80×80).

### Qué hace

Duplica la resolución espacial replicando cada pixel en un bloque 2×2.
**Sin MACs**, solo copia de memoria con direccionamiento floor.

```
Input:  [B, C, H,   W  ]  int8
Output: [B, C, H×2, W×2]  int8
```

### Ejemplo: feature map 2×2 → 4×4

```
Input int8 (1 canal):           Output nearest ×2:

┌──────┐                        ┌──────────────┐
│  3  7│                        │  3   3   7  7│
│ −2  5│                        │  3   3   7  7│
└──────┘                        │ −2  −2   5  5│
                                │ −2  −2   5  5│
                                └──────────────┘

Fórmula: output[h, w] = input[ floor(h/2), floor(w/2) ]
```

### Rol en el FPN

```
P5 [1,512,20,20]
   ──► Conv1×1(512→256) ──► [1,256,20,20]
   ──► Resize×2         ──► [1,256,40,40]  ← mismo canal, doble resolución
   ──► Concat(P4)       ──► [1,512,40,40]
```

---
---

# BLOQUE FPGA — HEAD Conv  (nodos ONNX 165–204, parte Conv)

```
Para cada una de las 3 escalas (procesadas en paralelo):

  Escala 0 (stride 8):   out0[1,128,80,80] ──► stem ──► cls/reg/obj ──► [1,85,80,80]
  Escala 1 (stride 16):  out1[1,256,40,40] ──► stem ──► cls/reg/obj ──► [1,85,40,40]
  Escala 2 (stride 32):  out2[1,512,20,20] ──► stem ──► cls/reg/obj ──► [1,85,20,20]

Por escala:
  ┌─ Stem ─────────────────────────────────────────────────────┐
  │  Conv3×3(Cin→128) + LReLU  →  [1,128,H,W]                 │
  └────────────────────────────────────────────────────────────┘
           │
           ├─── Rama cls (clasificación) ──────────────────────┐
           │    Conv3×3(128→128) + LReLU                       │
           │    Conv3×3(128→128) + LReLU                       │
           │    Conv1×1(128→80)          → [1,80,H,W]  int8    │
           │    *** Sigmoid → float32  (ARM) ***                │
           │                                                    │
           ├─── Rama reg (bounding box) ───────────────────────┤
           │    Conv3×3(128→128) + LReLU                       │
           │    Conv3×3(128→128) + LReLU                       │
           │    Conv1×1(128→4)           → [1, 4,H,W]  int8   │
           │                                                    │
           └─── Rama obj (objectness) ─────────────────────────┘
                Conv1×1(128→1)           → [1, 1,H,W]  int8
                *** Sigmoid → float32  (ARM) ***

  Concat(reg[4], cls_sigmoid[80], obj_sigmoid[1]) → [1,85,H,W]

Operaciones FPGA: Conv×16  LeakyReLU×10
Operaciones ARM:  Sigmoid×6 (objectness + clases, ×3 escalas)
```

---
---

# BLOQUE ARM — SALIDA

---

## 9. Sigmoid
> **Dónde:** Head ✅ (ARM, fuera del FPGA)
>
> 6 instancias: objectness (×3 escalas) + clasificación (×3 escalas).

### Qué hace

Aplica la función sigmoide a los logits crudos de objectness y clases.
Se ejecuta en el ARM tras recibir los datos del FPGA por DMA.

```
Input: int8 → DequantizeLinear → float32

  sigmoid(x) = 1 / (1 + e^(−x))
```

### Tabla de valores

```
x float   │  sigmoid(x)
──────────┼────────────
  −4.0    │    0.018
  −2.0    │    0.119
  −1.0    │    0.269
   0.0    │    0.500
   1.0    │    0.731
   2.0    │    0.881
   4.0    │    0.982
```

---

## 10. Reshape + Transpose + Grid Decode + NMS
> **Dónde:** Head ✅ (ARM, fuera del FPGA)

### Reshape ×3 — aplanar por escala

```
[1, 85, 80, 80] → [1, 85, 6400]   (stride-8,  80×80 anchors)
[1, 85, 40, 40] → [1, 85, 1600]   (stride-16, 40×40 anchors)
[1, 85, 20, 20] → [1, 85,  400]   (stride-32, 20×20 anchors)
```

### Concat + Transpose — salida final

```
Concat: [1,85,6400] + [1,85,1600] + [1,85,400] → [1, 85, 8400]
Transpose(perm=[0,2,1]):  [1, 85, 8400] → [1, 8400, 85]
```

### Grid decode — recuperar coordenadas reales

Los 4 primeros valores de los 85 son offsets crudos (la FPGA no los decodifica):

```
Para cada anchor i (de 0 a 8399):

  cx_pixel = (cx_raw[i] + grid_x[i]) × stride[i]
  cy_pixel = (cy_raw[i] + grid_y[i]) × stride[i]
  w_pixel  =  exp(w_raw[i])           × stride[i]
  h_pixel  =  exp(h_raw[i])           × stride[i]

  Strides: 8 (anchors 0..6399), 16 (6400..7999), 32 (8000..8399)
```

### NMS — Non-Maximum Suppression

```
Filtrar por umbral de confianza:
  score = objectness × max(class_scores)
  mantener si score > conf_threshold (ej: 0.25)

Para cada clase, ordenar por score y eliminar solapamientos:
  si IoU(box_A, box_B) > iou_threshold (ej: 0.45): eliminar la de menor score

Salida: [N, 6]  →  (x1, y1, x2, y2, confianza, clase)
```

---

## Resumen — Flujo completo con bloques

```
[imagen JPG]
     │
     ▼ float32
┌────────────────────────────────────────────┐
│  ARM ENTRADA                               │
│                                            │
│  Focus layer (8×Slice)                     │
│  [1,3,640,640] → [1,12,320,320]  float32   │
│  QuantizeLinear → int8                     │
└──────────────────┬─────────────────────────┘
                   │  DMA  int8
                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│  FPGA  (todo int8)                                                     │
│                                                                        │
│  ┌─── BACKBONE ────────────────────────────────────────────────────┐   │
│  │  Stem:  Conv3×3(12→32) + LReLU                                  │   │
│  │  Dark2: Conv3×3 s=2(32→64) + CSP[Conv1×1,Conv3×3,Add] ×n       │   │
│  │  Dark3: Conv3×3 s=2(64→128) + CSP ×n              → P3(80×80)  │   │
│  │  Dark4: Conv3×3 s=2(128→256) + CSP ×n             → P4(40×40)  │   │
│  │  Dark5: Conv3×3 s=2(256→512) + SPP(MaxPool×3) + CSP → P5(20×20)│   │
│  │                                    Conv×36  LReLU×36  Add×7     │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                         P3, P4, P5                                     │
│                            │                                           │
│  ┌─── NECK (PAFPN) ────────▼───────────────────────────────────────┐   │
│  │  Top-down:  Conv1×1 + Resize×2 + Concat + CSP  (×2 niveles)     │   │
│  │  Bottom-up: Conv3×3 s=2 + Concat + CSP         (×2 niveles)     │   │
│  │                              Conv×31  LReLU×28  Resize×2        │   │
│  │  out0[1,128,80,80]  out1[1,256,40,40]  out2[1,512,20,20]        │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                      out0, out1, out2                                  │
│                            │                                           │
│  ┌─── HEAD (Conv part) ────▼───────────────────────────────────────┐   │
│  │  ×3 escalas:                                                     │   │
│  │    stem: Conv3×3(Cin→128) + LReLU                                │   │
│  │    cls:  Conv3×3+Conv3×3+Conv1×1(→80)  int8                     │   │
│  │    reg:  Conv3×3+Conv3×3+Conv1×1(→4)   int8                     │   │
│  │    obj:  Conv1×1(→1)                   int8                     │   │
│  │                              Conv×16  LReLU×10                  │   │
│  │  [1,85,80,80]  [1,85,40,40]  [1,85,20,20]                       │   │
│  └─────────────────────────────────────────────────────────────────┘   │
└───────────────────────────────┬────────────────────────────────────────┘
                                │  DMA  int8
                                ▼
┌────────────────────────────────────────────┐
│  ARM SALIDA                                │
│                                            │
│  DequantizeLinear → float32               │
│  Sigmoid ×6  (obj + cls, ×3 escalas)      │
│  Reshape ×3  (aplanar por escala)          │
│  Concat + Transpose → [1, 8400, 85]        │
│  Grid decode (cx,cy,w,h → pixel space)     │
│  NMS                                       │
│                                            │
│  → [N, 6]  (x1,y1,x2,y2, conf, clase)    │
└────────────────────────────────────────────┘
```

---

## Tabla final de primitivas

| Primitiva      | Backbone | Neck | Head | Total | En FPGA | Primitiva HW              |
|----------------|----------|------|------|-------|---------|---------------------------|
| Conv 3×3 s=1   | ✅       | ✅   | ✅   | 25    | ✅      | int8×int8→int32, 9×Cin MAC |
| Conv 3×3 s=2   | ✅       | ✅   | ✗    | 6     | ✅      | igual, resolución ÷2       |
| Conv 1×1       | ✅       | ✅   | ✅   | 52    | ✅      | int8×int8→int32, Cin MAC   |
| LeakyReLU      | ✅       | ✅   | ✅   | 74    | ✅      | LUT 256 entradas           |
| Add            | ✅       | ✗    | ✗    | 7     | ✅      | suma + requantizar         |
| MaxPool 5×5    | ✅       | ✗    | ✗    | 3     | ✅      | max 25 int8, 0 MACs        |
| Concat         | ✅       | ✅   | ✅   | 18    | ✅      | copia de memoria           |
| Resize nearest | ✗        | ✅   | ✗    | 2     | ✅      | copia ×2, floor addressing |
| Sigmoid        | ✗        | ✗    | ✅   | 6     | ❌ ARM  | 1/(1+e^-x), float32        |
| Reshape        | ✗        | ✗    | ✅   | 3     | ❌ ARM  | reordenamiento de memoria  |
| Transpose      | ✗        | ✗    | ✅   | 1     | ❌ ARM  | reordenamiento de ejes     |
| Focus (Slice)  | ✗        | ✗    | ✗    | 8     | ❌ ARM  | indexado de píxeles alternos|

**Total Conv: 83 · Total LeakyReLU: 74 · Todo int8 dentro del FPGA**
