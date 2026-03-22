/*
 * focus_layer.c — Space-to-depth x2 (Focus layer)
 *
 * Equivalente al bloque inicial del ONNX yolox_s_leaky:
 *   8x Slice sobre la imagen de entrada + Concat por eje de canales.
 *
 * Input  (raw float32, NCHW): [1, C,   H,   W  ]
 * Output (raw float32, NCHW): [1, C*4, H/2, W/2]
 *
 * Orden de sub-imagenes (eje canal, igual que el ONNX):
 *   ch 0..C-1   : filas pares,   cols pares   (TL) — tensor 472
 *   ch C..2C-1  : filas impares, cols pares   (BL) — tensor 492
 *   ch 2C..3C-1 : filas pares,   cols impares (TR) — tensor 482
 *   ch 3C..4C-1 : filas impares, cols impares (BR) — tensor 502
 *
 * Compilar:
 *   gcc -O2 -o focus_layer focus_layer.c
 *
 * Uso:
 *   ./focus_layer <input.bin> <C> <H> <W> <output.bin>
 *   ./focus_layer golden_reference/input_raw.bin 3 640 640 golden_reference/focus_out.bin
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Sub-imagen: {row_offset, col_offset} en el mismo orden que el ONNX Concat */
static const int ROFF[4] = {0, 1, 0, 1};  /* TL, BL, TR, BR */
static const int COFF[4] = {0, 0, 1, 1};

void focus_layer(const float *in, float *out, int C, int H, int W)
{
    int H2 = H / 2;
    int W2 = W / 2;

    for (int s = 0; s < 4; s++) {
        int ro = ROFF[s];
        int co = COFF[s];
        for (int c = 0; c < C; c++) {
            int oc = s * C + c;                  /* canal de salida */
            for (int h = 0; h < H2; h++) {
                for (int w = 0; w < W2; w++) {
                    int ih = 2 * h + ro;
                    int iw = 2 * w + co;
                    out[oc * H2 * W2 + h * W2 + w] =
                        in[c * H * W + ih * W + iw];
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */

static float *read_bin(const char *path, size_t n_floats)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Error: no se puede abrir '%s'\n", path); return NULL; }

    float *buf = (float *)malloc(n_floats * sizeof(float));
    if (!buf) { fprintf(stderr, "Error: malloc fallido\n"); fclose(f); return NULL; }

    size_t n = fread(buf, sizeof(float), n_floats, f);
    fclose(f);

    if (n != n_floats) {
        fprintf(stderr, "Error: se esperaban %zu floats, se leyeron %zu\n", n_floats, n);
        free(buf); return NULL;
    }
    return buf;
}

static int write_bin(const char *path, const float *data, size_t n_floats)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Error: no se puede crear '%s'\n", path); return -1; }
    fwrite(data, sizeof(float), n_floats, f);
    fclose(f);
    return 0;
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr,
            "Uso: %s <input.bin> <C> <H> <W> <output.bin>\n"
            "  input.bin  : imagen preprocesada en float32 raw (sin cabecera .npy)\n"
            "  C H W      : dimensiones del tensor de entrada (ej: 3 640 640)\n"
            "  output.bin : destino del tensor de salida float32 raw\n",
            argv[0]);
        return 1;
    }

    const char *in_path  = argv[1];
    int C = atoi(argv[2]);
    int H = atoi(argv[3]);
    int W = atoi(argv[4]);
    const char *out_path = argv[5];

    if (C <= 0 || H <= 0 || W <= 0 || H % 2 != 0 || W % 2 != 0) {
        fprintf(stderr, "Error: C/H/W invalidos (H y W deben ser pares)\n");
        return 1;
    }

    size_t in_elems  = (size_t)C * H * W;
    size_t out_elems = (size_t)(C * 4) * (H / 2) * (W / 2);

    float *in_data  = read_bin(in_path, in_elems);
    if (!in_data) return 1;

    float *out_data = (float *)malloc(out_elems * sizeof(float));
    if (!out_data) { fprintf(stderr, "Error: malloc fallido\n"); free(in_data); return 1; }

    focus_layer(in_data, out_data, C, H, W);

    if (write_bin(out_path, out_data, out_elems) != 0) {
        free(in_data); free(out_data); return 1;
    }

    printf("OK  [1,%d,%d,%d] -> [1,%d,%d,%d]  (%zu -> %zu floats)\n",
           C, H, W, C * 4, H / 2, W / 2, in_elems, out_elems);

    free(in_data);
    free(out_data);
    return 0;
}
