"""
verify_focus.py — Compila y verifica focus_layer.c contra el golden reference.

Uso:
    python fpga/verify_focus.py
"""

import subprocess
import sys
import numpy as np
from pathlib import Path

GOLDEN_DIR = Path("golden_reference")
FPGA_DIR   = Path("fpga")
BIN        = FPGA_DIR / "focus_layer"
SRC        = FPGA_DIR / "focus_layer.c"

# ------------------------------------------------------------------ #
# 1. Compilar
# ------------------------------------------------------------------ #
print("Compilando focus_layer.c ...")
result = subprocess.run(
    ["gcc", "-O2", "-o", str(BIN), str(SRC)],
    capture_output=True, text=True
)
if result.returncode != 0:
    print("ERROR al compilar:\n", result.stderr)
    sys.exit(1)
print("  OK ->", BIN)

# ------------------------------------------------------------------ #
# 2. Preparar input raw (quitamos la cabecera .npy)
# ------------------------------------------------------------------ #
inp_npy = np.load(GOLDEN_DIR / "input.npy")        # [1, 3, 640, 640]
inp_raw = inp_npy[0].astype(np.float32)            # [3, 640, 640] — batch eliminado

in_bin  = GOLDEN_DIR / "input_raw.bin"
out_bin = GOLDEN_DIR / "focus_out_c.bin"

inp_raw.tofile(in_bin)
print(f"\nInput guardado en: {in_bin}  shape={inp_raw.shape}")

C, H, W = inp_raw.shape

# ------------------------------------------------------------------ #
# 3. Ejecutar el binario C
# ------------------------------------------------------------------ #
print("\nEjecutando focus_layer ...")
result = subprocess.run(
    [str(BIN), str(in_bin), str(C), str(H), str(W), str(out_bin)],
    capture_output=True, text=True
)
print(" ", result.stdout.strip())
if result.returncode != 0:
    print("ERROR:", result.stderr)
    sys.exit(1)

# ------------------------------------------------------------------ #
# 4. Cargar salida C y golden reference
# ------------------------------------------------------------------ #
c_out  = np.fromfile(out_bin, dtype=np.float32).reshape(1, C * 4, H // 2, W // 2)
golden = np.load(GOLDEN_DIR / "layer_503.npy")

print(f"\nForma C output : {c_out.shape}")
print(f"Forma golden   : {golden.shape}")

# ------------------------------------------------------------------ #
# 5. Comparar
# ------------------------------------------------------------------ #
diff    = np.abs(c_out - golden)
max_err = diff.max()
mean_err = diff.mean()

print(f"\nError maximo : {max_err:.2e}")
print(f"Error medio  : {mean_err:.2e}")

ATOL = 1e-5
if max_err < ATOL:
    print(f"\n[PASS] Focus layer C == golden reference  (atol={ATOL})")
else:
    # Mostrar donde falla
    idx = np.unravel_index(diff.argmax(), diff.shape)
    print(f"\n[FAIL] Error maximo en {idx}")
    print(f"  C output : {c_out[idx]}")
    print(f"  Golden   : {golden[idx]}")
    sys.exit(1)
