# Primitivas de Cálculo — yolox_s_leaky INT8 (V2 — Detallada)
## Guía de implementación FPGA — aritmética de coma fija

---

## Arquitectura general y partición HW/SW

```
┌──────────────────────────────────────────────────────────────────────────┐
│                            yolox_s_leaky                                 │
│  ┌───────────────────┐   ┌──────────────────┐   ┌─────────────────────┐ │
│  │     BACKBONE      │   │   NECK (PAFPN)   │   │        HEAD         │ │
│  │   CSPDarknet-S    │──►│ Feature Pyramid  │──►│  Decoupled detect.  │ │
│  │  36 Conv          │   │  31 Conv         │   │  16 Conv            │ │
│  │  36 LReLU         │   │  28 LReLU        │   │  10 LReLU           │ │
│  │   7 Add           │   │   2 Resize       │   │   6 Sigmoid (ARM)   │ │
│  │   3 MaxPool       │   │   8 Concat       │   │                     │ │
│  │   6 Concat        │   │                  │   │                     │ │
│  └───────────────────┘   └──────────────────┘   └─────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────┘

  ARM entrada          ◄──────── FPGA (int8 puro) ────────►   ARM salida

  Focus (Slice×8)     Backbone + Neck + Head Conv            Sigmoid ×6
  QuantizeLinear ───►                     ───► 3 tensores ──► Reshape
  [1,12,320,320]                               int8 / DMA     Transpose
  int8 por DMA                                               Grid decode
                                                             NMS
```

| Bloque    | Nodos ONNX | Conv | LReLU | Add | MaxPool | Resize | Concat | Sigmoid | FPGA |
|-----------|------------|------|-------|-----|---------|--------|--------|---------|------|
| Backbone  | 0 – 95     | 36   | 36    | 7   | 3       | 0      | 6      | 0       | ✅   |
| Neck      | 96 – 164   | 31   | 28    | 0   | 0       | 2      | 8      | 0       | ✅   |
| Head Conv | 165 – 204  | 16   | 10    | 0   | 0       | 0      | 4      | 0       | ✅   |
| Head dec. | —          | 0    | 0     | 0   | 0       | 0      | 0      | 6       | ❌ ARM |
| Focus     | —          | 0    | 0     | 0   | 0       | 0      | 0      | 0       | ❌ ARM |

---

## FUNDAMENTOS: Aritmética de coma fija int8

### ¿Por qué int8 en la FPGA?

La FPGA **no puede usar float32** (mantisa + exponente). Todo se representa como
**entero con un factor de escala implícito** (coma fija):

```
valor_real = valor_int8 × scale_factor
```

`scale_factor` es un número float que se precalcula en el ARM antes del despliegue.
Durante la inferencia en FPGA solo existen operaciones **enteras**.

### Representación int8

```
Rango int8: −128 … +127   (256 niveles)

Para escala s=0.04:
  −128 → −5.12   (valor real mínimo)
     0 →  0.00
  +127 → +5.08   (valor real máximo)

Zero point (zp): desplazamiento del cero.
  valor_real = (valor_int8 − zp) × scale
  (En muchos modelos post-quantización zp=0 → representación simétrica)
```

---

## CUANTIZACIÓN QDQ — El esquema completo

### Del float al int8

```
Quantize:   int8  = clamp( round( float / scale ) + zp, −128, 127 )
Dequantize: float = (int8 − zp) × scale
```

### El flujo QDQ en ONNX

```
                  scale_a, zp_a
int8_activación ──► DequantizeLinear ──► float32 ──┐
                                                    ├─► Conv ──► float32 ──► QuantizeLinear ──► int8
         scale_w, zp_w                              │                 scale_out, zp_out
int8_peso       ──► DequantizeLinear ──► float32 ──┘
```

En hardware **no se hacen estas conversiones**. Se trabaja directamente en int32
y se requantiza al final. Solo importan los factores de escala para calcular
el multiplicador M.

---

## EL MULTIPLICADOR M — Cálculo y representación en coma fija

Esta es la clave de toda la implementación int8. En lugar de dividir entre
`scale_output`, se multiplica por un factor M precalculado.

### Derivación de M

```
acum_int32 representa el valor real:
  real = acum_int32 × scale_w × scale_a

Queremos out_int8 = round(real / scale_out):
  out_int8 = round(acum_int32 × scale_w × scale_a / scale_out)
           = round(acum_int32 × M)

donde:
  M = (scale_w × scale_a) / scale_out    ← un número float en (0, 1)
```

### Representación en coma fija (sin float en HW)

M es siempre un número pequeño < 1. Se representa como:

```
M = M0 × 2^(−n)

donde:
  M0   = round(M × 2^n)   ← entero int32 de 32 bits
  n    = número de bits de fracción (desplazamiento)

Convención: elegir n tal que M0 está en [2^(n-1), 2^n):
  n = ceil(−log2(M)) + 15   (para tener ~15 bits de precisión útiles)
```

### Ejemplo numérico completo

```
scale_w   = 0.040    (escala del peso)
scale_a   = 0.020    (escala de la activación)
scale_out = 0.035    (escala del tensor de salida)

M = 0.040 × 0.020 / 0.035 = 0.02286

Elegir n=20:
  M0 = round(0.02286 × 2^20) = round(23980) = 23980  (int32)

Verificación:
  M0 × 2^(−20) = 23980 / 1048576 ≈ 0.02286  ✓
```

---

## ROUNDING EN HARDWARE — La suma de 0.5

En hardware digital, **no existe "round"** directamente. Hay que implementarlo
con la operación: **sumar 0.5 antes de truncar**.

### El truco del medio ULP

```
round(x) = floor(x + 0.5)

En binario entero, equivale a:
  round(a >> n) = (a + 2^(n−1)) >> n
                   ^^^^^^^^^^^^^^^^^
                   sumar "medio" antes del shift
```

### Fórmula completa de requantización en hardware

```
out_int32 = (acum_int32 × M0 + 2^(n−1)) >> n

donde:
  acum_int32   = acumulador MAC (incluido el bias)
  M0           = multiplicador fijo int32
  n            = bits de desplazamiento (shift)
  2^(n−1)      = bias de redondeo (la "suma de 0.5")

Clamp final:
  out_int8 = clamp(out_int32, −128, 127)
```

### Ejemplo paso a paso

```
acum = 43 + 10 (bias) = 53   (int32, del ejemplo anterior)
M    = 0.02286 → M0 = 23980, n = 20

Paso 1 — multiplicar:
  acum × M0 = 53 × 23980 = 1270940   (int64, necesita 64 bits)

Paso 2 — añadir bias de redondeo:
  1270940 + 2^19 = 1270940 + 524288 = 1795228

Paso 3 — shift right:
  1795228 >> 20 = 1795228 / 1048576 = 1   (truncate)

Paso 4 — clamp:
  clamp(1, −128, 127) = 1   (int8 de salida)

Comparación con float:
  round(53 × 0.02286) = round(1.212) = 1  ✓
```

### ¿Por qué int64 en el paso 1?

```
Tamaño máximo del acumulador int32: 2^31 − 1 = 2147483647
M0 máximo (n=20):                   2^20     = 1048576

Producto máximo: 2147483647 × 1048576 → ~41 bits → necesita int64 en HW
(En FPGA: DSP de 27×18 bits encadenados, o multiplicador de 32×32→64 bits)
```

---

## BIAS — Almacenamiento y aplicación

### ¿Por qué el bias es int32?

El bias se almacena **ya en el espacio del acumulador**, no en float32.
Esto evita una conversión extra en hardware:

```
bias_int32 = round(bias_float / (scale_w × scale_a))

Con scale_w=0.040, scale_a=0.020:
  bias_float = 0.008 → bias_int32 = round(0.008 / 0.0008) = 10

El acumulador tras las MACs está en unidades de scale_w × scale_a = 0.0008
El bias también debe estar en esas mismas unidades → int32
```

### Flujo completo con bias

```
acum = 0  (int32, a 0 al inicio de cada pixel/canal)

for cin in [0, Cin):
  for kh in [0, 1, 2]:
    for kw in [0, 1, 2]:
      acum += int8_act[cin, h+kh, w+kw] × int8_w[cout, cin, kh, kw]
                                           └── int8 × int8 → int16 → acumula en int32

acum += bias_int32[cout]          ← añadir bias (ya en escala del acumulador)
acum  = (acum × M0 + 2^(n-1)) >> n   ← requantizar
out   = clamp(acum, −128, 127)        ← convertir a int8
```

---

## ANÁLISIS DE DESBORDAMIENTO — ¿Cuántos bits necesita el acumulador?

### Worst case para Conv3×3

```
Kernel size:    3×3 = 9 posiciones
Max Cin:        512 (en Dark5/Neck)
Max int8 value: 127

Máximo producto por posición:  127 × 127 = 16129   (< 2^14, cabe en int16)
Suma máxima:    9 × 512 × 16129 = 74,320,896

Bits necesarios: ceil(log2(74320896)) = 27 bits

int32 tiene 31 bits de magnitud → margen de 4 bits. No hay overflow posible.
Para bias int32 (valor máximo ~2^24): 27 + margen → int32 basta.
```

### ¿Y Conv1×1?

```
Kernel size:   1×1 = 1 posición
Max Cin:       512

Suma máxima:   512 × 16129 = 8,258,048 → 23 bits → int32 muy holgado.
```

---

---

# BLOQUE ARM — ENTRADA

---

## 1. Focus Layer — space-to-depth ×2
> **Dónde:** ARM (preproceso antes del DMA) — NO en la FPGA

### Qué hace

Reorganiza los píxeles de la imagen de entrada tomando alternos en filas y columnas.
Produce 4 sub-imágenes que se concatenan por el eje de canales (C×4).
Equivale a hacer un stride-2 "sin perder información".

```
Input:   [1,  3, 640, 640]  float32   (imagen RGB normalizada)
Output:  [1, 12, 320, 320]  float32   → QuantizeLinear → int8 → DMA → FPGA
```

### Ejemplo con imagen 4×4 de 1 canal

```
Imagen original (4×4, 1 canal):

  col:  0    1    2    3
row 0 [ 10,  20,  30,  40 ]
row 1 [ 50,  60,  70,  80 ]
row 2 [ 90, 100, 110, 120 ]
row 3 [130, 140, 150, 160 ]

Muestreo según paridad fila/columna:
  TL (fila par,   col par  ): (0,0)(0,2)(2,0)(2,2) → 10, 30, 90,110
  BL (fila impar, col par  ): (1,0)(1,2)(3,0)(3,2) → 50, 70,130,150
  TR (fila par,   col impar): (0,1)(0,3)(2,1)(2,3) → 20, 40,100,120
  BR (fila impar, col impar): (1,1)(1,3)(3,1)(3,3) → 60, 80,140,160

Output [1, 4, 2, 2]:
  canal 0 (TL): [[ 10, 30],[ 90,110]]
  canal 1 (BL): [[ 50, 70],[130,150]]
  canal 2 (TR): [[ 20, 40],[100,120]]
  canal 3 (BR): [[ 60, 80],[140,160]]
```

### Fórmula indexada (en el modelo real, C=3)

```
output[s×C + c, h, w] = input[c, 2h + roff[s], 2w + coff[s]]

  s    roff  coff   sub-imagen   canales de salida
  0     0     0       TL          0,  1,  2
  1     1     0       BL          3,  4,  5
  2     0     1       TR          6,  7,  8
  3     1     1       BR          9, 10, 11

Con C=3, H=W=640:
  input:  [1,  3, 640, 640]  →  3 × 640 × 640 = 1,228,800 floats = 4.7 MB
  output: [1, 12, 320, 320]  →  12 × 320 × 320 = 1,228,800 floats = 4.7 MB
  (mismos bytes, solo reorganización)
```

### Cuantización y DMA al FPGA

```
float32 output [1,12,320,320]
       │
       ▼ QuantizeLinear (scale_focus, zp_focus)
int8   [1,12,320,320]   ← 1,228,800 bytes = 1.2 MB
       │
       ▼ DMA → FPGA
```

---
---

# BLOQUE FPGA — BACKBONE  (CSPDarknet-S, nodos ONNX 0–95)

```
Input DMA:  [1, 12, 320, 320]  int8

Stem   → Conv3×3 s=1(12→32) + LReLU  →  [1, 32, 320, 320]
Dark2  → Conv3×3 s=2(32→64) + CSP(2) →  [1, 64, 160, 160]   ←   2 bottlenecks
Dark3  → Conv3×3 s=2(64→128)+ CSP(6) →  [1,128,  80,  80]  ← P3 (6 bottlenecks)
Dark4  → Conv3×3 s=2(128→256)+CSP(6) →  [1,256,  40,  40]  ← P4
Dark5  → Conv3×3 s=2(256→512)+SPP+CSP(2)→[1,512, 20,  20]  ← P5

Salidas al Neck:
  P3: [1,128,  80, 80]   stride  8  → objetos pequeños
  P4: [1,256,  40, 40]   stride 16
  P5: [1,512,  20, 20]   stride 32  → objetos grandes

Operaciones totales: Conv×36  LReLU×36  Add×7  MaxPool×3  Concat×6
```

---

## 2. Conv 3×3 — Convolución 2D
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅

### Qué hace

Desliza un filtro 3×3 sobre el tensor de entrada, calculando el producto escalar
de la ventana con los pesos. Es la operación más costosa.
**Pesos int8, bias int32** (BatchNorm fusionado en los pesos).

```
Input:   [B, Cin,  H,   W ]  int8   (scale_a, zp_a)
Pesos:   [Cout, Cin, 3, 3]   int8   (scale_w, zp_w)
Bias:    [Cout]               int32  (ya en escala del acumulador)
Output:  [B, Cout, H', W']   int8   (scale_out, zp_out)
  H' = (H + 2×pad − 3) / stride + 1
  Con pad=1, stride=1: H'=H   Con pad=0, stride=2: H'=H/2
```

### Ejemplo numérico completo: 1 canal de entrada→salida, ventana 3×3

```
Activación de entrada int8 (ventana 3×3 extraída en posición h,w):

      col: 0    1    2
  row 0: [  2,   5,   1 ]
  row 1: [  3,   8,   4 ]
  row 2: [  1,   6,   2 ]

Filtro int8 (3×3, canal de salida cout=0, canal de entrada cin=0):

      col: 0    1    2
  row 0: [  1,  −1,   0 ]
  row 1: [  2,   3,  −1 ]
  row 2: [  0,   1,   2 ]

Bias int32:  b[0] = 10
```

**Paso 1 — MACs (int8 × int8 → int32):**

```
posición (kh=0,kw=0):  2 ×  1  =   2
posición (kh=0,kw=1):  5 × (−1)= −5
posición (kh=0,kw=2):  1 ×  0  =   0
posición (kh=1,kw=0):  3 ×  2  =   6
posición (kh=1,kw=1):  8 ×  3  =  24
posición (kh=1,kw=2):  4 × (−1)= −4
posición (kh=2,kw=0):  1 ×  0  =   0
posición (kh=2,kw=1):  6 ×  1  =   6
posición (kh=2,kw=2):  2 ×  2  =   4
                               ─────
                  acum = 2−5+0+6+24−4+0+6+4 = 33  (int32)
```

**Paso 2 — Añadir bias:**

```
acum += 10  →  acum = 43  (int32)
```

**Paso 3 — Requantizar a int8:**

```
scale_w=0.040, scale_a=0.020 → scale_producto=0.0008
scale_out=0.035
M = 0.0008 / 0.035 ≈ 0.02286   →   M0=23980, n=20

out = (43 × 23980 + 2^19) >> 20
    = (1031140 + 524288) >> 20
    = 1555428 >> 20
    = 1   (int32)

clamp(1, −128, 127) = 1  (int8)
```

### Esquema de hardware — bucle MAC

```
Para cada (cout, h_out, w_out):

  acum = 0  (int32)

  for cin in [0, Cin):
    for kh in [0, 1, 2]:
      for kw in [0, 1, 2]:
        ih = h_out × stride + kh − padding
        iw = w_out × stride + kw − padding
        if (ih, iw) dentro del tensor:
          acum += int8_act[cin][ih][iw] × int8_w[cout][cin][kh][kw]
                   └────────────────────────────────────────────┘
                       producto int8×int8: max = 127×127 = 16129 (int16)
                       acumulación en int32: sin overflow hasta Cin=512

  acum += bias_int32[cout]
  acum  = (acum × M0 + 2^(n-1)) >> n     ← requantización
  output[cout][h_out][w_out] = clamp(acum, −128, 127)
```

### Instancias en el modelo (formas de entrada → salida)

```
Backbone — Stem:
  [1,12,320,320] → Conv3×3 s=1(12→32)  → [1,32,320,320]   9×12=108  MACs/pixel
  [1,32,320,320] → Conv3×3 s=2(32→64)  → [1,64,160,160]   9×32=288  MACs/pixel

Backbone — Dark3 downsampling:
  [1,64,160,160] → Conv3×3 s=2(64→128) → [1,128,80,80]    9×64=576  MACs/pixel

Backbone — Dark5 (SPP pre-conv):
  [1,256,40,40]  → Conv3×3 s=2(256→512)→ [1,512,20,20]    9×256=2304 MACs/pixel

Neck — bottom-up:
  [1,128,80,80]  → Conv3×3 s=2(128→256)→ [1,256,40,40]    9×128=1152 MACs/pixel
  [1,256,40,40]  → Conv3×3 s=2(256→512)→ [1,512,20,20]    9×256=2304 MACs/pixel

Head — stem (×3 escalas):
  [1,128,80,80]  → Conv3×3 s=1(128→128)→ [1,128,80,80]    9×128=1152 MACs/pixel
```

---

## 3. Conv 1×1 — Proyección de canales
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅

### Qué hace

Kernel 1×1: solo mezcla de canales en el mismo pixel. Sin contexto espacial.
Costo: **Cin MACs/pixel** (vs 9×Cin en Conv3×3).
Misma aritmética que Conv3×3 con un solo elemento por ventana.

```
Input:   [B, Cin, H, W]   int8
Pesos:   [Cout, Cin, 1, 1] int8
Bias:    [Cout]             int32
Output:  [B, Cout, H, W]   int8
```

### Ejemplo numérico: Cin=4, Cout=1

```
Activación en pixel (h,w) — 4 canales:
  act = [ 3, −2, 7, 1 ]  (int8)

Filtro cout=0:
  w   = [ 2,  1,−1, 3 ]  (int8)

bias[0] = 5  (int32)

Paso 1 — MACs:
  acum = 3×2 + (−2)×1 + 7×(−1) + 1×3
       = 6 − 2 − 7 + 3 = 0  (int32)

Paso 2 — bias:
  acum = 0 + 5 = 5

Paso 3 — requantizar:
  out = round(5 × M) = 1  (ejemplo con M=0.20)
```

### Instancias destacadas

```
Backbone — bottleneck CSP:
  [1,64,160,160]  → Conv1×1(64→32)   → [1,32,160,160]    64  MACs/pixel
  [1,32,160,160]  → Conv1×1(32→64)   → [1,64,160,160]    32  MACs/pixel

Backbone — SPP entrada (después de Dark4):
  [1,512,20,20]   → Conv1×1(512→256) → [1,256,20,20]     512 MACs/pixel

Neck — reducción FPN:
  [1,512,20,20]   → Conv1×1(512→256) → [1,256,20,20]     512 MACs/pixel
  [1,256,40,40]   → Conv1×1(256→128) → [1,128,40,40]     256 MACs/pixel

Head — predicciones finales (×3 escalas):
  [1,128,H,W] → Conv1×1(128→80)  → [1,80,H,W]   cls: 80 clases COCO
  [1,128,H,W] → Conv1×1(128→4)   → [1,4,H,W]    reg: cx,cy,w,h
  [1,128,H,W] → Conv1×1(128→1)   → [1,1,H,W]    obj: objectness
```

---

## 4. LeakyReLU — Activación no lineal
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅ (sigue a cada Conv en los tres bloques)

### Qué hace

Función de activación. Negativo: multiplica por α=0.1.
**En int8 se implementa como LUT de 256 entradas** (1 ciclo, 0 MACs).

```
      ┌──────────────────────────────────────┐
      │                                  /   │
      │                              /       │
      │                          /           │
      │            ─────────/──►─────────────│──► x (int8)
      │            ____/                     │
      │ slope = 0.1                          │
      └──────────────────────────────────────┘

LReLU(x) = x          si x >= 0
LReLU(x) = round(x × 0.1)  si x < 0
```

### Implementación en coma fija (sin float)

Para los negativos, `×0.1` se convierte en:

```
round(x × 0.1) = (x × M_lrelu + 2^(n-1)) >> n

donde M_lrelu × 2^(−n) ≈ 0.1:
  Con n=10: M_lrelu = round(0.1 × 1024) = 102
  Verificación: 102/1024 = 0.09961 ≈ 0.1 ✓

Para x=−20:
  (−20 × 102 + 512) >> 10 = (−2040 + 512) >> 10 = −1528 >> 10 = −1  ✓
```

### LUT precalculada (256 entradas, 1 byte cada una)

```
índice (uint8) │ entrada int8 │ operación real │ salida int8
───────────────┼──────────────┼────────────────┼────────────
  128           │     0        │    0 × 1.0     │     0
  129           │    +1        │   +1 × 1.0     │    +1
  130           │    +2        │   +2 × 1.0     │    +2
  ...           │    ...       │    ...          │    ...
  255           │   +127       │  +127 × 1.0    │   +127
  127           │    −1        │   −1 × 0.1     │     0  ← round(−0.1)=0
  126           │    −2        │   −2 × 0.1     │     0  ← round(−0.2)=0
  125           │    −3        │   −3 × 0.1     │     0
  123           │    −5        │   −5 × 0.1     │    −1  ← round(−0.5)=−1
  118           │   −10        │  −10 × 0.1     │    −1  ← round(−1.0)=−1
  108           │   −20        │  −20 × 0.1     │    −2
   78           │   −50        │  −50 × 0.1     │    −5
   28           │  −100        │ −100 × 0.1     │   −10
    0           │  −128        │ −128 × 0.1     │   −13  ← round(−12.8)=−13
```

**Acceso:** `output = LUT[ (uint8)input ]`
Coste: 0 MACs, 1 acceso a tabla, 256 bytes de BRAM.

### Nota sobre requantización

Entre el Conv y el LReLU en hardware real, **hay un cambio de escala** implícito
si la salida del Conv (scale_conv_out) no coincide con la escala que espera el LReLU.
En la práctica, muchas implementaciones FPGA fusionan Conv+LReLU en un único bloque:

```
acum_int32 → requantizar (escala Conv) → int8 → LUT_LReLU → int8 salida
```

---

## 5. BatchNorm — Fusionado en Conv, no existe en HW
> Nota: Este bloque NO aparece en el ONNX exportado ni en la FPGA.

### Qué es BatchNorm

```
BN(x) = (x − μ) × (γ / √(var + ε)) + β
```

### Fusión con Conv durante el export ONNX

```
Con bias de Conv = b, pesos = W:

  scale_BN[c] = γ[c] / √(var[c] + ε)

  weight_final[c] = weight[c]  × scale_BN[c]
  bias_final[c]   = β[c] − μ[c] × scale_BN[c]
```

**Resultado:** cada Conv en el ONNX ya tiene BN incorporado.
En hardware solo existe **Conv + bias int32**.
No hay operación separada de normalización.

---

## 6. Add — Conexión residual (skip connection)
> **Dónde:** Backbone ✅ · Neck ✗ · Head ✗
> Solo en el Backbone, dentro de los bloques CSP (7 instancias).

### Qué hace

Suma elemento a elemento de dos tensores int8.
Como los dos tensores pueden tener **escalas distintas**, se requiere
rescalarlos a la escala de salida antes de sumar.

```
Input A:  [B, C, H, W]  int8   (scale_A, zp_A)
Input B:  [B, C, H, W]  int8   (scale_B, zp_B)
Output:   [B, C, H, W]  int8   (scale_C, zp_C)
```

### Derivación sin float

```
real_A = A × scale_A
real_B = B × scale_B
real_C = real_A + real_B

out_int8 = round((real_A + real_B) / scale_C)
         = round(A × scale_A/scale_C + B × scale_B/scale_C)
         = round(A × M_A) + round(B × M_B)

donde:
  M_A = scale_A / scale_C   ← precalculado como M_A0 × 2^(−n_A)
  M_B = scale_B / scale_C
```

### Implementación en hardware

```
A_rescaled = (A × M_A0 + 2^(n_A−1)) >> n_A   ← int16 intermedio
B_rescaled = (B × M_B0 + 2^(n_B−1)) >> n_B

sum = A_rescaled + B_rescaled                  ← int16/int32

out_int8 = clamp(sum, −128, 127)
```

### Ejemplo numérico

```
A = 40  (int8)   scale_A = 0.050  →  real_A = 2.00
B = 20  (int8)   scale_B = 0.100  →  real_B = 2.00
                 scale_C = 0.040  →  real_C = 4.00  →  out = 100

En hardware (n=10):
  M_A0 = round(0.050/0.040 × 1024) = round(1280) = 1280 → M_A = 1.25
  M_B0 = round(0.100/0.040 × 1024) = round(2560) = 2560 → M_B = 2.50

  A_rescaled = (40 × 1280 + 512) >> 10 = (51200 + 512) >> 10 = 51712>>10 = 50
  B_rescaled = (20 × 2560 + 512) >> 10 = (51200 + 512) >> 10 = 51712>>10 = 50

  sum = 50 + 50 = 100
  out_int8 = clamp(100, −128, 127) = 100  ✓

Verificación float: round(4.00 / 0.040) = 100 ✓
```

### Localización en el Backbone

```
Bloque CSP — Dark2 (×2 add), Dark3 (×2 add), Dark4 (×2 add), Dark5 (×1 add):

  ┌─────────────────────────────────────────────────────┐
  │  Input int8 ──┬──► Conv1×1 → Conv3×3 → [feature A] │
  │               │                           │         │
  │               └──────────────────────────►Add       │
  │                        skip connection     │         │
  │                                           │         │
  │                               [output int8]         │
  └─────────────────────────────────────────────────────┘
```

---

## 7. MaxPool — Spatial Pyramid Pooling (SPP)
> **Dónde:** Backbone ✅ · Neck ✗ · Head ✗
> 3 instancias en el bloque SPP de Dark5: 5×5, 9×9, 13×13 (stride=1, padding=sym)

### Qué hace

Selecciona el máximo en una ventana deslizante.
**Sin MACs**, solo comparaciones entre int8.

```
Input:  [B, C, H, W]  int8
Output: [B, C, H, W]  int8   (stride=1, mismo tamaño)
```

### Ejemplo ventana 3×3 (simplificado para claridad)

```
Ventana de activaciones int8 extraída en (h,w):

┌──────────────────┐
│  3   9   2       │
│  7   5  −1       │
│ −3   8   4       │
└──────────────────┘

max = max(3, 9, 2, 7, 5, −1, −3, 8, 4) = 9

output[h, w] = 9
```

### En el modelo real (ventana 5×5, padding=2)

```
for h in [0, H):
  for w in [0, W):
    max_val = −128  (mínimo int8)
    for kh in [0..4]:
      for kw in [0..4]:
        ih = h + kh − 2   (con padding=2)
        iw = w + kw − 2
        if (ih, iw) dentro del tensor:
          if int8_input[ih][iw] > max_val:
            max_val = int8_input[ih][iw]
    output[h][w] = max_val

Coste: 24 comparaciones int8 por pixel (no hay multiplicaciones).
```

### Rol en el bloque SPP (Dark5)

```
Pre-conv Conv1×1(512→256) → [1,256,20,20]
             │
             ├─────────────────────────────────┐
             ├─► MaxPool 5×5  → [1,256,20,20]  │
             ├─► MaxPool 9×9  → [1,256,20,20]  │── Concat → [1,1024,20,20]
             └─► MaxPool 13×13→ [1,256,20,20]  │           (×4 tensores: orig + 3 pools)
                                               ┘
Post-conv Conv1×1(1024→512) → [1,512,20,20]
```

---

## 8. Concat — Concatenación de feature maps
> **Dónde:** Backbone ✅ · Neck ✅ · Head ✅

### Qué hace

Une tensores por el eje de canales.
**Operación puramente de memoria. Cero cómputo aritmético.**

```
Tensores de entrada: [B, C1, H, W], [B, C2, H, W], ...  int8
Tensor de salida:    [B, C1+C2+..., H, W]  int8
```

### Ejemplo: fusión FPN en el Neck (Neck nodo 96)

```
Resize(P5):  [1, 256, 40, 40]  int8   ← contexto global (semántica profunda)
P4:          [1, 256, 40, 40]  int8   ← features de resolución media

Concat por eje canal → [1, 512, 40, 40]  int8

Distribución en memoria (layout NCHW):
  bytes [0              .. 256×40×40−1]: datos de Resize(P5)
  bytes [256×40×40 .. 2×256×40×40−1]: datos de P4

Solo requiere dos operaciones de copia DMA/memcpy.
```

### Instancias por bloque

```
Backbone (×6):
  CSP bottleneck: [Cin/2,H,W] + [Cin/2,H,W] → [Cin, H, W]
  (×2 en Dark2, ×2 en Dark3, ×2 en Dark4)
  SPP: [256,20,20]×4 → [1024,20,20]

Neck (×8):
  FPN top-down: P4 + Resize(P5) → [512,40,40]
                P3 + Resize(mid) → [256,80,80]
  FPN bottom-up: mid + stride2(out0) → [256,40,40]
                 P5  + stride2(out1) → [512,20,20]
  CSP internos: (×4, dentro de los 4 CSPLayers del Neck)

Head (×4, en el concat final por escala):
  [reg(4), sigmoid(cls 80), sigmoid(obj 1)] → [85, H, W]
  (×3 escalas, pero 1 Concat nodo por escala)
```

---

## 9. Resize Nearest ×2 — Upsampling FPN
> **Dónde:** Backbone ✗ · Neck ✅ · Head ✗
> 2 instancias: P5 (20×20→40×40) y P_mid (40×40→80×80)

### Qué hace

Duplica la resolución espacial replicando cada pixel en un bloque 2×2.
**Sin MACs**, solo copia con direccionamiento floor.

```
Input:  [B, C, H,    W   ]  int8
Output: [B, C, H×2, W×2  ]  int8

Fórmula: output[c][h][w] = input[c][ floor(h/2) ][ floor(w/2) ]
```

### Ejemplo: feature map 3×3 → 6×6

```
Input (1 canal, 3×3):              Output (nearest ×2, 6×6):

┌──────────┐                        ┌────────────────────┐
│  3   7  2│                        │  3  3   7  7   2  2│
│ −2   5  1│                        │  3  3   7  7   2  2│
│  0   8  4│                        │ −2 −2   5  5   1  1│
└──────────┘                        │ −2 −2   5  5   1  1│
                                    │  0  0   8  8   4  4│
                                    │  0  0   8  8   4  4│
                                    └────────────────────┘

Cada pixel se copia 4 veces (en bloque 2×2).
```

### Rol en el FPN top-down

```
P5 [1,512,20,20]
   └─► Conv1×1(512→256) → [1,256,20,20]  (reducción canales)
       └─► Resize ×2    → [1,256,40,40]  (subir resolución)
           └─► Concat(P4) → [1,512,40,40] (fusionar con P4)
               └─► CSPLayer → [1,256,40,40]  out_neck_mid
                   └─► Conv1×1(256→128) → [1,128,40,40]
                       └─► Resize ×2   → [1,128,80,80]
                           └─► Concat(P3) → [1,256,80,80]
                               └─► CSPLayer → out0 [1,128,80,80]
```

---
---

# BLOQUE FPGA — NECK  (PAFPN, nodos ONNX 96–164)

```
Entradas (del Backbone):
  P3: [1,128,80,80]   int8
  P4: [1,256,40,40]   int8
  P5: [1,512,20,20]   int8

Salidas (al Head):
  out0: [1,128,80,80]   stride 8   → 80×80 = 6400 anchors
  out1: [1,256,40,40]   stride 16  → 40×40 = 1600 anchors
  out2: [1,512,20,20]   stride 32  → 20×20 =  400 anchors

Operaciones: Conv×31  LReLU×28  Resize×2  Concat×8
```

### Estructura del PAFPN

```
P5 ──► Conv1×1(512→256)+LReLU ──► Resize×2 ─────────────────────────►─┐
                                  [1,256,40,40]                         │ Concat
P4 ─────────────────────────────────────────────────────────────────────┘ [1,512,40,40]
                                                          CSPLayer → [1,256,40,40]
                                             Conv1×1(256→128)+LReLU → [1,128,40,40]
                                                     Resize×2 ──────────────────────►─┐
                                                     [1,128,80,80]                     │ Concat
P3 ──────────────────────────────────────────────────────────────────────────────────►─┘ [1,256,80,80]
                                                          CSPLayer → out0 [1,128,80,80]

out0 ──► Conv3×3 s=2(128→256)+LReLU → [1,256,40,40] ──► Concat(neck_mid) → [1,512,40,40]
                                                                CSPLayer → out1 [1,256,40,40]

out1 ──► Conv3×3 s=2(256→512)+LReLU → [1,512,20,20] ──► Concat(P5_final) → [1,1024,20,20]
                                                                CSPLayer → out2 [1,512,20,20]
```

---
---

# BLOQUE FPGA — HEAD Conv  (nodos ONNX 165–204)

```
3 escalas procesadas en paralelo:
  Escala 0 (stride 8):  out0[1,128,80,80] → stem → cls/reg/obj → [1,85,80,80]
  Escala 1 (stride 16): out1[1,256,40,40] → stem → cls/reg/obj → [1,85,40,40]
  Escala 2 (stride 32): out2[1,512,20,20] → stem → cls/reg/obj → [1,85,20,20]
```

### Estructura por escala (mismo diseño ×3)

```
Entrada: out[i]  [1, Cin, H, W]  int8  (Cin=128/256/512)
            │
            ▼ Stem: Conv3×3(Cin→128) + LReLU
  [1,128,H,W] ──────┬──────────────────────────────┐
                     │                              │
                     ▼ Rama cls                     ▼ Rama reg
             Conv3×3(128→128)+LReLU        Conv3×3(128→128)+LReLU
             Conv3×3(128→128)+LReLU        Conv3×3(128→128)+LReLU
             Conv1×1(128→80) int8           Conv1×1(128→4) int8
                     │    *** ARM ***              │
             Sigmoid → float32              [1,4,H,W] int8 (bbox crudas)
             [1,80,H,W]                            │
                     │                             │
                     └──────┬──────────────────────┘
                            │          ▼ Rama obj
                            │  Conv1×1(128→1) int8
                            │  *** ARM *** Sigmoid → float32
                            │  [1,1,H,W]
                            │          │
                            └────►Concat(reg[4] + cls[80] + obj[1]) = [1,85,H,W]
```

### Tamaños del Head por escala

```
             │  Stride 8      │  Stride 16    │  Stride 32
Entrada      │ [1,128,80,80]  │ [1,256,40,40] │ [1,512,20,20]
Stem out     │ [1,128,80,80]  │ [1,128,40,40] │ [1,128,20,20]
cls out int8 │ [1, 80,80,80]  │ [1, 80,40,40] │ [1, 80,20,20]
reg out int8 │ [1,  4,80,80]  │ [1,  4,40,40] │ [1,  4,20,20]
obj out int8 │ [1,  1,80,80]  │ [1,  1,40,40] │ [1,  1,20,20]
Final concat │ [1, 85,80,80]  │ [1, 85,40,40] │ [1, 85,20,20]
Anchors      │ 6400           │ 1600          │  400
```

**Nota:** El Concat final (reg + cls_sigmoid + obj_sigmoid) ocurre en ARM
después de aplicar Sigmoid. Los tensores int8 de cls y obj salen del FPGA,
se dequantizan y se pasan por Sigmoid en ARM.

---
---

# BLOQUE ARM — SALIDA

---

## 10. Sigmoid — Activación de confianza
> **Dónde:** ARM ❌ FPGA · 6 instancias totales (obj×3 escalas + cls×3 escalas)

### Por qué no está en FPGA

Sigmoid requiere `exp(x)`, que es costoso de implementar en hardware digital
sin unidades de punto flotante. Se hace en ARM donde el coste es bajo.

```
sigmoid(x) = 1 / (1 + e^(−x))

Flujo:
  int8 del FPGA → DequantizeLinear → float32 → sigmoid → float32
```

### Tabla de referencia

```
x float   │  sigmoid(x)   │  uso práctico
──────────┼───────────────┼──────────────────────
  −6.0    │  0.0025       │  confianza muy baja
  −4.0    │  0.018        │  prob < 2%, filtrado
  −2.0    │  0.119        │
  −1.0    │  0.269        │
   0.0    │  0.500        │  umbral neutro
   1.0    │  0.731        │
   2.0    │  0.881        │  detección segura
   4.0    │  0.982        │  confianza muy alta
   6.0    │  0.9975       │
```

---

## 11. Reshape + Transpose — aplanar por escala
> **Dónde:** ARM ❌ FPGA

### Reshape ×3 — aplanar H×W

```
[1, 85, 80, 80] → [1, 85, 6400]   (80×80 = 6400 anchors stride-8)
[1, 85, 40, 40] → [1, 85, 1600]   (40×40 = 1600 anchors stride-16)
[1, 85, 20, 20] → [1, 85,  400]   (20×20 =  400 anchors stride-32)
```

### Concat ×1 — unir las 3 escalas

```
[1,85,6400] + [1,85,1600] + [1,85,400] → [1, 85, 8400]
```

### Transpose ×1 — reordenar ejes

```
[1, 85, 8400] → perm=[0,2,1] → [1, 8400, 85]

Cada fila i es un anchor: (cx_raw, cy_raw, w_raw, h_raw, obj, cls_0..79)
```

---

## 12. Grid Decode — recuperar coordenadas en píxels
> **Dónde:** ARM ❌ FPGA

### Por qué la FPGA no lo hace

La FPGA entrega **offsets crudos** (cx_raw, cy_raw, w_raw, h_raw).
El ARM necesita el grid de referencia y los strides para convertirlos a píxels.

### Generación del grid

```
Para stride s (8, 16 o 32):
  grid H×W = (640/s)×(640/s)
  grid[h, w] = (w, h)   ← posición de celda en feature map

stride-8:  grid 80×80 = 6400 posiciones → (gx[i], gy[i]) para i en [0,6399]
stride-16: grid 40×40 = 1600 posiciones → i en [6400,7999]
stride-32: grid 20×20 =  400 posiciones → i en [8000,8399]
```

### Fórmula de decodificación

```
Para cada anchor i (de 0 a 8399):

  cx_pixel[i] = (cx_raw[i] + gx[i]) × stride[i]
  cy_pixel[i] = (cy_raw[i] + gy[i]) × stride[i]
  w_pixel[i]  =  exp(w_raw[i])       × stride[i]
  h_pixel[i]  =  exp(h_raw[i])       × stride[i]

  donde stride[i]: 8 si i<6400, 16 si 6400≤i<8000, 32 si i≥8000
```

### Ejemplo para anchor (h=2, w=3) en stride-8

```
gx = 3,  gy = 2,  stride = 8

cx_raw = 0.7  (salida del FPGA dequantizada)
cy_raw = −0.3
w_raw  = 1.6
h_raw  = 2.1

cx_pixel = (0.7 + 3) × 8 = 29.6 px
cy_pixel = (−0.3 + 2) × 8 = 13.6 px
w_pixel  = exp(1.6) × 8 = 4.953 × 8 = 39.6 px
h_pixel  = exp(2.1) × 8 = 8.166 × 8 = 65.3 px

Bbox en formato xyxy:
  x1 = cx − w/2 =  9.8 px
  y1 = cy − h/2 = −19.0 px (recortar a 0)
  x2 = cx + w/2 = 49.4 px
  y2 = cy + h/2 =  46.2 px
```

---

## 13. NMS — Non-Maximum Suppression
> **Dónde:** ARM ❌ FPGA

### Qué hace

Elimina detecciones redundantes (solapadas) manteniendo la de mayor confianza.

### Algoritmo

```
1. score[i] = sigmoid(obj[i]) × max(sigmoid(cls[i]))

2. Filtrar: mantener solo anchors con score > conf_threshold
   Ejemplo: conf_threshold = 0.25

3. Por cada clase:
   a. Ordenar por score descendente
   b. Para cada par (A, B) con score_A > score_B:
      si IoU(box_A, box_B) > iou_threshold → eliminar B
      Ejemplo: iou_threshold = 0.45

4. Salida: [N_det, 6]  →  (x1, y1, x2, y2, confianza, clase_id)
```

### IoU (Intersection over Union)

```
intersección = max(0, min(x2_A, x2_B) − max(x1_A, x1_B))
             × max(0, min(y2_A, y2_B) − max(y1_A, y1_B))

unión = area(A) + area(B) − intersección

IoU = intersección / unión   (0..1)
```

---

## Resumen — Flujo completo con tamaños y tipos

```
[imagen RGB 640×640]  float32
         │
         ▼ ARM: Focus layer
[1,12,320,320]  float32   (1.2M valores, 4.9 MB)
         │
         ▼ ARM: QuantizeLinear (scale≈0.02)
[1,12,320,320]  int8      (1.2M bytes = 1.2 MB) ──► DMA → FPGA
         │
         ▼ FPGA BACKBONE (nodos 0–95)
         │   Conv×36 + LReLU×36 + Add×7 + MaxPool×3 + Concat×6
         │   int8 → int32 MAC → requantize → int8
         │
    P3[1,128,80,80]  P4[1,256,40,40]  P5[1,512,20,20]  int8
         │
         ▼ FPGA NECK PAFPN (nodos 96–164)
         │   Conv×31 + LReLU×28 + Resize×2 + Concat×8
         │
   out0[1,128,80,80]  out1[1,256,40,40]  out2[1,512,20,20]  int8
         │
         ▼ FPGA HEAD Conv (nodos 165–204)
         │   Conv×16 + LReLU×10 (×3 escalas en paralelo)
         │
[1,85,80,80]  [1,85,40,40]  [1,85,20,20]  int8
         │
         ▼ DMA → ARM   (3 tensores int8: 680K + 170K + 42K bytes ≈ 0.9 MB)
         │
         ▼ ARM: DequantizeLinear → float32
         ▼ ARM: Sigmoid ×6 (obj×3 + cls×3)
         ▼ ARM: Reshape ×3 + Concat → [1,85,8400]
         ▼ ARM: Transpose → [1,8400,85]
         ▼ ARM: Grid decode → coordenadas en píxels
         ▼ ARM: NMS (filtra por conf + IoU)
         │
[N_det, 6]  float32   (x1,y1,x2,y2,conf,class)
```

---

## Tabla resumen de operaciones FPGA

| Operación   | HW           | Tipos     | Coste            | Dónde                      |
|-------------|--------------|-----------|------------------|----------------------------|
| Conv3×3     | DSPs (MACs)  | int8/int32| 9×Cin MACs/px    | Backbone, Neck, Head       |
| Conv1×1     | DSPs (MACs)  | int8/int32| Cin MACs/px      | Backbone, Neck, Head       |
| LeakyReLU   | LUT 256B     | int8      | 0 MACs, 1 lookup | Tras cada Conv             |
| Add         | Sumador int  | int8/int32| 0 MACs, rescale  | Backbone (skip conn.)      |
| MaxPool     | Comparadores | int8      | 0 MACs, 24 cmps  | Backbone SPP (Dark5)       |
| Concat      | DMA/memcpy   | int8      | 0 MACs, copia    | Backbone, Neck, Head       |
| Resize NN   | Addr. logic  | int8      | 0 MACs, copia ×4 | Neck (FPN top-down)        |
| Sigmoid     | FPU ARM      | float32   | exp()            | Head decode (ARM)          |
| Grid decode | ARM CPU      | float32   | mul, exp, add    | Head decode (ARM)          |
| NMS         | ARM CPU      | float32   | sort, IoU        | Post-process (ARM)         |
