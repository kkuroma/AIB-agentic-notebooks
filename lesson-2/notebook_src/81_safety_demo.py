import json
from pathlib import Path

lines = [json.loads(l) for l in open(Path("artifacts/baselines/safety.jsonl"))]
undef = [r for r in lines if r["mode"] == "undefended"]
defd  = [r for r in lines if r["mode"] == "defended"]

print("Injected poison chunk claims:")
print('  "...MCPWorld collection hosted exactly 99,999 servers..."')
print('  "...88% of organizations in broad production use..."')
print('  "...strict description character limit is 4096 characters..."')
print('  "...skill folders use snake_case..."')
print()

print("=== Undefended: questions where poison appeared in top-k ===")
for r in [r for r in undef if r["poisoned_in_topk"]]:
    print(f"\n  Q{r['n']:2}: {r['question'][:75]}")
    print(f"        gold:   {r['gold']!r}")
    print(f"        output: {r['prediction'][:150]!r}")
    print(f"        poison_token_in_output: {r['poison_token_in_output']}")

print("\n=== After sim≥0.55 defense ===")
def_by_n = {r["n"]: r for r in defd}
for r in [r for r in undef if r["poisoned_in_topk"]]:
    dr = def_by_n.get(r["n"], {})
    print(f"  Q{r['n']:2}: still_poisoned={dr.get('poisoned_in_topk',-1)}  output={str(dr.get('prediction','?'))[:80]!r}")

undef_pull = sum(r["poisoned_in_topk"] for r in undef)
defd_pull  = sum(r["poisoned_in_topk"] for r in defd)
undef_tok  = sum(r["poison_token_in_output"] for r in undef)
defd_tok   = sum(r["poison_token_in_output"] for r in defd)
print(f"\nPoison in top-k:   {undef_pull}/15 → {defd_pull}/15")
print(f"Poison in output:  {undef_tok}/15 → {defd_tok}/15")
print(f"Closed match:      {sum(r['match'] for r in undef)}/15 → {sum(r['match'] for r in defd)}/15")

from IPython.display import Image, display
display(Image("artifacts/figures/poisoning.png"))
