import json, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

with open('hp_tuning_results/hp_results.json') as f:
    rows = json.load(f)

def composite_score(r):
    conv = r['converge_ep'] if isinstance(r['converge_ep'], int) else 9999
    return (r['eval_success'], r['eval_reward'], -conv)

ranked = sorted(rows, key=composite_score, reverse=True)

print('='*90)
print(f"  {'Rank':<5} {'Config':<45} {'Success':>8} {'Reward':>8} {'Conv.Ep':>8}")
print('  '+'-'*80)
for i, r in enumerate(ranked, 1):
    print(f"  {i:<5} {r['config']:<45} {r['eval_success']:>8.4f} {r['eval_reward']:>8.2f} {str(r['converge_ep']):>8}")
print('='*90)

best = ranked[0]
print(f"\n*** CORRECTED BEST: {best['config']}")
print(f"    Success={best['eval_success']}  Reward={best['eval_reward']}  Converge=ep{best['converge_ep']}")
print(f"\n  Top 6 (all with success=1.0), ranked by reward then convergence:")
for r in ranked:
    if r['eval_success'] < 1.0:
        break
    print(f"    {r['config']:<45}  reward={r['eval_reward']:>6.2f}  conv=ep{r['converge_ep']}")
