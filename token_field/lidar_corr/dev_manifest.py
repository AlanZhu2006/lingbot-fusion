"""Verify the protected inventory and hash the delivered dev analysis products."""
import hashlib
from dev_common import PA,PB,ROOT,guard

def main():
    guard()
    assert (PA/"dev_protected_before.json").read_bytes()==(PA/"dev_protected_after.json").read_bytes()
    for directory in (PA,PB):
        dest=directory/"dev_delivery.sha256"
        product=list(directory.rglob("*"))
        sources=(ROOT/"token_field/lidar_corr").glob("*.py")
        files=set(p for p in product if p.is_file() and p!=dest)|set(sources)
        if directory==PB:files.update((ROOT/"token_field/stage3_loop").glob("s35_*"))
        with dest.open("x") as f:
            for p in sorted(files):
                digest=hashlib.sha256(p.read_bytes()).hexdigest()
                f.write(f"{digest}  {p.relative_to(ROOT)}\n")
        print("dev delivery",directory.name,len(files))
if __name__=="__main__":main()
