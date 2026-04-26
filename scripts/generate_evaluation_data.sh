#!/bin/bash

# ---------- AUTO‑DETECT PROJECT ROOT ----------
SCRIPT_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
ROOT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$ROOT_DIR/abc"

ABC_BIN="./abc"                                  # ABC binary (now we are inside abc/)
BENCH="../benchmarks"                            # benchmarks relative to abc/
GENLIB="NangateOpenCellLibrary.genlib"           # libraries are in the current directory
SUPER="NangateOpenCellLibrary.super"

# Torch shared library path
export LD_LIBRARY_PATH="$PWD/lib/libtorch/lib:$LD_LIBRARY_PATH"

# Output directory (absolute path)
OUTPUT_DIR="$ROOT_DIR/ml/evaluation/data"
mkdir -p "$OUTPUT_DIR"

NO_ML_CSV="$OUTPUT_DIR/results_no_ml.csv"
ML_CSV="$OUTPUT_DIR/results_ml.csv"

# ---------- CHECKS ----------
if [ ! -f "$ABC_BIN" ]; then
    echo "ERROR: ABC binary not found at $PWD/$ABC_BIN"
    exit 1
fi
if [ ! -f "$GENLIB" ]; then
    echo "ERROR: Genlib library not found: $PWD/$GENLIB"
    exit 1
fi
if [ ! -f "$SUPER" ]; then
    echo "ERROR: Supergate library not found: $PWD/$SUPER"
    exit 1
fi

# Designs grouped by folder (relative to BENCH)
declare -A FOLDER=(
  [adder]=evaluation
  [bar]=evaluation
  [max]=evaluation
  [sin]=evaluation
  [square]=training
  [multiplier]=evaluation
  [div]=evaluation
  [rc64b]=training
  [rc256b]=evaluation
  [c3540]=evaluation
  [c6288]=training
  [c7552]=evaluation
  [arbiter]=training
  [cavlc]=evaluation
  [ctrl]=evaluation
  [i2c]=evaluation
  [int2float]=evaluation
  [memctrl]=evaluation
  [priority]=evaluation
  [router]=evaluation
  [voter]=evaluation
)

# Write CSV headers
echo "design,area,delay,cuts" > "$NO_ML_CSV"
echo "design,area,delay,cuts" > "$ML_CSV"

# ---------- LOOP OVER DESIGNS ----------
for d in "${!FOLDER[@]}"; do
  folder="${FOLDER[$d]}"
  design_path="$BENCH/$folder/$d"

  # Determine file extension (.v or .blif)
  ext="v"
  [ -f "${design_path}.blif" ] && ext="blif"
  full_path="${design_path}.${ext}"

  if [ ! -f "$full_path" ]; then
    echo "Skipping $d (file not found: $full_path)"
    continue
  fi

  # ---------- NO ML ----------
  echo "=== No-ML: $d ==="
  out=$("$ABC_BIN" -c "
        read $full_path;
        strash;
        read_genlib $GENLIB;
        read_super $SUPER;
        map;
        print_stats;
        quit;
  " 2>&1)

  line=$(echo "$out" | grep -E 'area\s*=')

  if [ -z "$line" ]; then
    echo "ERROR: No stats line for $d (no ML). Full output saved to debug_${d}_no_ml.log"
    echo "$out" > "$OUTPUT_DIR/debug_${d}_no_ml.log"
    continue
  fi

  area=$(echo "$line" | sed -nE 's/.*area\s*=\s*([0-9.]*).*/\1/p')
  delay=$(echo "$line" | sed -nE 's/.*delay\s*=\s*([0-9.]*).*/\1/p')
  cuts=$(echo "$line" | sed -nE 's/.*cut\s*=\s*([0-9]*).*/\1/p')

  [ -z "$cuts" ] && cuts="N/A"
  echo "$d,$area,$delay,$cuts" >> "$NO_ML_CSV"

  # ---------- WITH ML ----------
  echo "=== ML: $d ==="
  out_ml=$("$ABC_BIN" -c "
        read $full_path;
        strash;
        read_genlib $GENLIB;
        read_super $SUPER;
        map -m;
        print_stats;
        quit;
  " 2>&1)

  line_ml=$(echo "$out_ml" | grep -E 'area\s*=')

  if [ -z "$line_ml" ]; then
    echo "ERROR: No stats line for $d (ML). Full output saved to debug_${d}_ml.log"
    echo "$out_ml" > "$OUTPUT_DIR/debug_${d}_ml.log"
    continue
  fi

  area_ml=$(echo "$line_ml" | sed -nE 's/.*area\s*=\s*([0-9.]*).*/\1/p')
  delay_ml=$(echo "$line_ml" | sed -nE 's/.*delay\s*=\s*([0-9.]*).*/\1/p')
  cuts_ml=$(echo "$line_ml" | sed -nE 's/.*cut\s*=\s*([0-9]*).*/\1/p')

  [ -z "$cuts_ml" ] && cuts_ml="N/A"
  echo "$d,$area_ml,$delay_ml,$cuts_ml" >> "$ML_CSV"
done

echo ""
echo "Done. Non‑ML results  → $NO_ML_CSV"
echo "      ML results      → $ML_CSV"