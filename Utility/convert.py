# Desc: Script to convert CoolTerm data into the format expected by trainNN.

# Input file format:
#   Header line: "Time  Trace1  Trace2  Trace3  Trace4  Trace5(1000x)"
#   Data lines: 6 columns, tab-separated. The first column is a timestamp, the next 4 are sensor readings, the last is the output (0 or 1000).

# Output file format:
#   Each sample is 2 lines:
#   Line 1: 4 inputs (Trace1 ... Trace4) from the current row and the previous 24 rows, all normalized to 0-1 by dividing by MAX_SENSOR.
#   Line 2: one-hot output of the current row.


import os
import re
import glob

# folder that contains chill, thumbsup, etc.
BASE_DIR = ".\\data"
# None = auto-detect; or set an explicit order: ["chill", "thumbsup", ...]
FOLDERS = None
OUTPUT_FILE = "data.txt"
LABELS_FILE = "labels.txt"     # records which output position means which folder
WINDOW = 25                    # current row + previous 24
MAX_SENSOR = 5000.0            # inputs get divided by this to land in 0-1

# As the signal is best in the beginning of a run, we only record the first POS_START..POS_END rows of a run as positive.
POS_START = 10                 # first row of the run that is recorded as positive
# last row of the run that is recorded as positive (inclusive)
POS_END = 75
# What to do with positive rows outside that range (the first POS_START rows and everything after POS_END):
#   "skip"    = don't write a sample for those rows at all
#   "nothing" = write them as the "nothing" category
OUTSIDE_RANGE = "skip"


def find_folders():
    names = []
    for name in sorted(os.listdir(BASE_DIR)):
        path = os.path.join(BASE_DIR, name)
        if os.path.isdir(path) and glob.glob(os.path.join(path, "yan*.txt")):
            names.append(name)
    return names


def find_files(folder):
    files = glob.glob(os.path.join(BASE_DIR, folder, "yan*.txt"))
    return sorted(files, key=lambda p: int(re.search(r"(\d+)", os.path.basename(p)).group(1)))


def read_file(path, class_index, num_outputs):
    nothing = [0] * num_outputs
    nothing[0] = 1
    active = [0] * num_outputs
    active[class_index] = 1
    nothing_str = " ".join(f"{v:.5f}" for v in nothing)
    active_str = " ".join(f"{v:.5f}" for v in active)

    rows = []
    run_pos = 0
    with open(path, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            inputs = [float(v) / MAX_SENSOR for v in parts[1:5]]  # In1..In4
            out = int(float(parts[5]))

            if out == 0:
                run_pos = 0
                out_str = nothing_str
            elif out == 1000:
                if POS_START <= run_pos <= POS_END:
                    out_str = active_str
                elif OUTSIDE_RANGE == "nothing":
                    out_str = nothing_str
                else:
                    out_str = None
                run_pos += 1
            else:
                raise ValueError(f"Unexpected output value {out} in {path}")
            if out_str is not None:
                rows.append((inputs, out_str))
    return rows


folders = FOLDERS if FOLDERS is not None else find_folders()
num_outputs = len(folders) + 1  # +1 for the "nothing" category at position 0

# Save the label mapping
with open(LABELS_FILE, "w") as lf:
    lf.write("0 nothing\n")
    for i, name in enumerate(folders, start=1):
        lf.write(f"{i} {name}\n")

total_samples = 0
with open(OUTPUT_FILE, "w") as f:
    for class_index, folder in enumerate(folders, start=1):
        folder_samples = 0

        for path in find_files(folder):
            # only one file in memory at a time
            rows = read_file(path, class_index, num_outputs)
            file_samples = 0

            # Windows are built per file, so no sample mixes data from two files
            for end in range(WINDOW - 1, len(rows)):
                out_str = rows[end][1]
                if out_str is None:
                    continue  # positive row outside the recorded range

                in_window = rows[end - WINDOW + 1: end + 1]

                # Line 1: all 4 inputs from each of the rows in the window
                values = [f"{v:.5f}" for inputs,
                          _ in in_window for v in inputs]
                f.write(" ".join(values) + "\n")

                # Line 2: one-hot output of the final row in the window
                f.write(out_str + "\n")
                file_samples += 1

            folder_samples += file_samples
            print(f"{path}: {file_samples} samples")

        print(f"== {folder} (output #{class_index}): {folder_samples} samples")
        total_samples += folder_samples

print(
    f"Wrote {total_samples} samples with {num_outputs} outputs each to {OUTPUT_FILE}")
