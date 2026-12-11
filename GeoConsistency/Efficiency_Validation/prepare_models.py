
from pathlib import Path

MODEL_DIR = Path("models")

files = [
    ("R2Former_original.py", "R2Former_cpu.py"),
    ("GAViT_original.py", "GAViT_cpu.py"),
]

for source_name, target_name in files:
    source = MODEL_DIR / source_name
    target = MODEL_DIR / target_name

    code = source.read_text(encoding="utf-8")

    # Only replace hard-coded CUDA device allocation
    count = code.count(".cuda()")
    code = code.replace(".cuda()", ".cpu()")

    target.write_text(code, encoding="utf-8")

    print(f"Created: {target}")
    print(f"CUDA replacements: {count}")

print("\nCPU model preparation completed.")
