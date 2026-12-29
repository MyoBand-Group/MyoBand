import json

input_file = r"C:\Users\User\Documents\le Project\My o Band\Myo (no git)\data\07.11.2026\chill\yan1.txt"      # Replace with your actual file name
output_file = "data.json"

emg = [[], [], [], [], []]

with open(input_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        # Skip empty lines or the header row
        if not parts or not parts[0].isdigit():
            continue
        
        # Append each trace value to its corresponding trace list
        for trace_idx in range(5):
            emg[trace_idx].append(int(parts[trace_idx + 1]))

# Save as a pure 2D JSON array (accessible as emg[tracenumb][i])
with open(output_file, "w", encoding="utf-8") as f:
    json.dump({"emg": emg}, f)

print(f"Done! Saved {len(emg)} traces with {len(emg[0])} samples each to {output_file}.")
