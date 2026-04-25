#!/bin/bash
set -e

# Go to project root
cd "$(dirname "$0")/.."

# --- Config ---
ABC_DIR="./abc"
ABC_BIN="./abc"

LIB_FILE="asap7_clean.lib"
GENLIB_FILE="asap7.genlib"
SUPER_FILE="asap7.super"

BENCH_DIR="./benchmarks/training"
OUTPUT_DIR="./ml/data"

export LD_LIBRARY_PATH="$PWD/abc/lib/libtorch/lib:$LD_LIBRARY_PATH"

mkdir -p "$OUTPUT_DIR"

# --- Step 1: Prepare library ---
cd "$ABC_DIR"

echo "=== Preparing library ==="
if [ ! -f "$GENLIB_FILE" ] || [ ! -f "$SUPER_FILE" ]; then
    $ABC_BIN -c "
        read_lib $LIB_FILE;
        write_genlib $GENLIB_FILE;
        read_library $GENLIB_FILE;
        super $GENLIB_FILE;
        write_super $SUPER_FILE;
    "
else
    echo "Library already exists, skipping..."
fi

# --- Step 2: Process files ---
echo "=== Generating training data ==="

for file in ../benchmarks/training/*; do
    [ -f "$file" ] || continue

    ext="${file##*.}"
    base=$(basename "$file" .$ext)
    out="../ml/data/${base}.pt"

    echo "Processing $base ($ext)..."

    # Select correct read command
    if [[ "$ext" == "v" || "$ext" == "blif" || "$ext" == "bench" ]]; then
        READ_CMD="read $file"
    else
        echo "Skipping unsupported file: $file"
        continue
    fi

    $ABC_BIN -c "
        read_library $GENLIB_FILE;
        read_super $SUPER_FILE;
        $READ_CMD;
        strash;
        resyn2;
        resyn2;
        dump_training_data -o $out;
        quit;
    "

    echo "  -> Saved to $out"
done

echo "=== Done ==="