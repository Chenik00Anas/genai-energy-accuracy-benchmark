"""
Cross-Modal Comparison: LLM vs Image Generation
================================================

This script compares energy-accuracy/quality correlations between:
- LLM models (accuracy metric)
- Image generation models (CLIP score metric)

Main Research Question:
- Is the energy-quality correlation fundamentally different between modalities?
- Which modality shows stronger energy-quality correlation?
- Are Pareto frontiers similar across modalities?
"""

import sqlite3
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

# Create output directory
Path("results/plots").mkdir(parents=True, exist_ok=True)

print("\n" + "="*70)
print("CROSS-MODAL ANALYSIS: LLM vs IMAGE GENERATION")
print("="*70)

# ============================================================================
# Load LLM data
# ============================================================================

print("\n📂 Loading LLM data...")

conn = sqlite3.connect('data/runs.db')

query_llm = """
SELECT 
    'llm' as modality,
    model,
    task,
    limit_n as samples,
    elapsed_s as time_s,
    total_energy_wh as energy_wh,
    accuracy as score
FROM runs
WHERE 
    mode = 'llm'
    AND limit_n = 500
    AND accuracy IS NOT NULL
    AND total_energy_wh > 0
"""

df_llm = pd.read_sql_query(query_llm, conn)

print(f"✅ Loaded {len(df_llm)} LLM runs")
print(f"   Models: {df_llm['model'].nunique()}")
print(f"   Tasks: {df_llm['task'].nunique()}")

# ============================================================================
# Load Image Generation data
# ============================================================================

print("\n📂 Loading Image Generation data...")

query_img = """
SELECT 
    'imagegen' as modality,
    model,
    task,
    limit_n as samples,
    elapsed_s as time_s,
    total_energy_wh as energy_wh,
    accuracy as score
FROM runs
WHERE 
    mode = 'imagegen'
    AND samples = 100
    AND accuracy IS NOT NULL
    AND total_energy_wh > 0
"""

df_img = pd.read_sql_query(query_img, conn)

print(f"✅ Loaded {len(df_img)} Image Generation runs")
print(f"   Models: {df_img['model'].nunique()}")
print(f"   Tasks: {df_img['task'].nunique()}")

conn.close()

# ============================================================================
# Combine datasets
# ============================================================================

df_all = pd.concat([df_llm, df_img], ignore_index=True)

print(f"\n📊 Combined dataset: {len(df_all)} total runs")

# ============================================================================
# ANALYSIS 1: Compare Overall Correlations
# ============================================================================

print("\n" + "="*70)
print("ANALYSIS 1: CORRELATION COMPARISON BY MODALITY")
print("="*70)

results = []

for modality in ['llm', 'imagegen']:
    data = df_all[df_all['modality'] == modality]
    
    print(f"\n📊 {modality.upper()}")
    print(f"   Samples: {len(data)}")
    print(f"   Energy range: {data['energy_wh'].min():.2f} - {data['energy_wh'].max():.2f} Wh")
    print(f"   Score range: {data['score'].min():.2f} - {data['score'].max():.2f}")
    
    # Correlations
    pearson_r, pearson_p = stats.pearsonr(data['energy_wh'], data['score'])
    spearman_r, spearman_p = stats.spearmanr(data['energy_wh'], data['score'])
    
    print(f"   Pearson r:  {pearson_r:+.4f} (p={pearson_p:.6f})")
    print(f"   Spearman ρ: {spearman_r:+.4f} (p={spearman_p:.6f})")
    
    # Strength
    if abs(pearson_r) > 0.6:
        strength = "STRONG"
    elif abs(pearson_r) > 0.3:
        strength = "MODERATE"
    else:
        strength = "WEAK"
    
    sig = "SIGNIFICANT" if pearson_p < 0.05 else "NOT SIGNIFICANT"
    
    print(f"   → {strength} correlation, {sig}")
    
    results.append({
        'modality': modality,
        'n': len(data),
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_r': spearman_r,
        'spearman_p': spearman_p,
        'energy_mean': data['energy_wh'].mean(),
        'energy_std': data['energy_wh'].std(),
        'score_mean': data['score'].mean(),
        'score_std': data['score'].std()
    })

df_results = pd.DataFrame(results)

print("\n" + "="*70)
print("COMPARISON SUMMARY")
print("="*70)

print("\n📊 Correlation Strengths:")
for _, row in df_results.iterrows():
    print(f"   {row['modality'].upper():10s}: r = {row['pearson_r']:+.3f}, p = {row['pearson_p']:.6f}")

# Statistical test for correlation difference
llm_r = df_results[df_results['modality'] == 'llm']['pearson_r'].values[0]
img_r = df_results[df_results['modality'] == 'imagegen']['pearson_r'].values[0]

print(f"\n📈 Correlation Difference:")
print(f"   LLM r:      {llm_r:+.3f}")
print(f"   ImageGen r: {img_r:+.3f}")
print(f"   Difference: {abs(llm_r - img_r):.3f}")

if llm_r > 0 and img_r < 0:
    print("   → Opposite correlation directions!")
elif abs(llm_r) > abs(img_r):
    print(f"   → LLM shows {abs(llm_r)/abs(img_r):.1f}× stronger correlation")
else:
    print(f"   → ImageGen shows {abs(img_r)/abs(llm_r):.1f}× stronger correlation")

# ============================================================================
# ANALYSIS 2: Energy Efficiency Comparison
# ============================================================================

print("\n" + "="*70)
print("ANALYSIS 2: ENERGY EFFICIENCY COMPARISON")
print("="*70)

# Average metrics by modality
avg_metrics = df_all.groupby('modality').agg({
    'energy_wh': ['mean', 'std', 'min', 'max'],
    'score': ['mean', 'std', 'min', 'max']
}).round(2)

print("\n📊 Average Metrics by Modality:")
print(avg_metrics)

# Efficiency (score per Wh)
for modality in ['llm', 'imagegen']:
    data = df_all[df_all['modality'] == modality]
    efficiency = (data['score'] / data['energy_wh']).mean()
    print(f"\n   {modality.upper()} average efficiency: {efficiency:.2f} score/Wh")

llm_energy = df_llm['energy_wh'].mean()
img_energy = df_img['energy_wh'].mean()

print(f"\n⚡ Energy Consumption Ratio:")
print(f"   LLM avg:      {llm_energy:.2f} Wh")
print(f"   ImageGen avg: {img_energy:.2f} Wh")
print(f"   Ratio: {img_energy/llm_energy:.2f}× (ImageGen / LLM)")

# ============================================================================
# ANALYSIS 3: Scaling Behavior Comparison
# ============================================================================

print("\n" + "="*70)
print("ANALYSIS 3: SCALING BEHAVIOR")
print("="*70)

print("\n📊 Energy-Score Scaling Laws:\n")

for modality in ['llm', 'imagegen']:
    data = df_all[df_all['modality'] == modality]
    
    # Fit log model: score ~ a*log(energy) + b
    log_energy = np.log(data['energy_wh'])
    coeffs = np.polyfit(log_energy, data['score'], 1)
    r_squared = np.corrcoef(log_energy, data['score'])[0, 1]**2
    
    print(f"   {modality.upper()}:")
    print(f"   Score ≈ {coeffs[0]:.2f} × log(Energy) + {coeffs[1]:.2f}")
    print(f"   R² = {r_squared:.3f}")
    print()

# ============================================================================
# VISUALIZATION 1: Side-by-side Energy vs Score
# ============================================================================

print("📊 Creating visualizations...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# LLM plot
llm_data = df_all[df_all['modality'] == 'llm']
ax1.scatter(llm_data['energy_wh'], llm_data['score'],
           alpha=0.5, s=50, color='steelblue', edgecolors='black', linewidth=0.5)

# Trend line
z = np.polyfit(llm_data['energy_wh'], llm_data['score'], 1)
p = np.poly1d(z)
x_trend = np.linspace(llm_data['energy_wh'].min(), llm_data['energy_wh'].max(), 100)
llm_r = df_results[df_results['modality'] == 'llm']['pearson_r'].values[0]
ax1.plot(x_trend, p(x_trend), "--", color='red', alpha=0.8, linewidth=2,
        label=f'Linear trend (r={llm_r:.3f})')

ax1.set_xlabel('Energy Consumption (Wh)', fontsize=12)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('LLM: Energy vs Accuracy', fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# ImageGen plot
img_data = df_all[df_all['modality'] == 'imagegen']
ax2.scatter(img_data['energy_wh'], img_data['score'],
           alpha=0.5, s=50, color='darkorange', edgecolors='black', linewidth=0.5)

# Trend line
z = np.polyfit(img_data['energy_wh'], img_data['score'], 1)
p = np.poly1d(z)
x_trend = np.linspace(img_data['energy_wh'].min(), img_data['energy_wh'].max(), 100)
img_r = df_results[df_results['modality'] == 'imagegen']['pearson_r'].values[0]
ax2.plot(x_trend, p(x_trend), "--", color='red', alpha=0.8, linewidth=2,
        label=f'Linear trend (r={img_r:.3f})')

ax2.set_xlabel('Energy Consumption (Wh)', fontsize=12)
ax2.set_ylabel('CLIP Score', fontsize=12)
ax2.set_title('Image Generation: Energy vs Quality', fontsize=14, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle('Energy-Quality Correlation: LLM vs Image Generation', 
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('results/plots/cross_modal_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/plots/cross_modal_comparison.png")
plt.close()

# ============================================================================
# VISUALIZATION 2: Energy and Score Distributions
# ============================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Energy distributions
ax = axes[0, 0]
llm_energy = df_llm['energy_wh']
img_energy = df_img['energy_wh']

ax.hist(llm_energy, bins=30, alpha=0.6, color='steelblue', label='LLM', edgecolor='black')
ax.hist(img_energy, bins=30, alpha=0.6, color='darkorange', label='ImageGen', edgecolor='black')
ax.set_xlabel('Energy (Wh)', fontsize=11)
ax.set_ylabel('Frequency', fontsize=11)
ax.set_title('Energy Distribution', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Score distributions  
ax = axes[0, 1]
llm_score = df_llm['score']
img_score = df_img['score']

ax.hist(llm_score, bins=30, alpha=0.6, color='steelblue', label='LLM (Accuracy %)', edgecolor='black')
ax.hist(img_score, bins=30, alpha=0.6, color='darkorange', label='ImageGen (CLIP)', edgecolor='black')
ax.set_xlabel('Score', fontsize=11)
ax.set_ylabel('Frequency', fontsize=11)
ax.set_title('Score Distribution', fontsize=12, fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)

# Box plots - Energy
ax = axes[1, 0]
data_to_plot = [llm_energy, img_energy]
bp = ax.boxplot(data_to_plot, labels=['LLM', 'ImageGen'], patch_artist=True)
bp['boxes'][0].set_facecolor('steelblue')
bp['boxes'][1].set_facecolor('darkorange')
ax.set_ylabel('Energy (Wh)', fontsize=11)
ax.set_title('Energy Box Plot', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

# Box plots - Score
ax = axes[1, 1]
data_to_plot = [llm_score, img_score]
bp = ax.boxplot(data_to_plot, labels=['LLM', 'ImageGen'], patch_artist=True)
bp['boxes'][0].set_facecolor('steelblue')
bp['boxes'][1].set_facecolor('darkorange')
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Score Box Plot', fontsize=12, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

plt.suptitle('Distribution Comparison: LLM vs Image Generation', 
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('results/plots/cross_modal_distributions.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/plots/cross_modal_distributions.png")
plt.close()

# ============================================================================
# VISUALIZATION 3: Efficiency Comparison
# ============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

# Calculate efficiency for each run
df_all['efficiency'] = df_all['score'] / df_all['energy_wh']

violin_parts = ax.violinplot([df_llm['efficiency'], df_img['efficiency']],
                             positions=[1, 2],
                             showmeans=True,
                             showmedians=True)

ax.set_xticks([1, 2])
ax.set_xticklabels(['LLM\n(Accuracy % / Wh)', 'ImageGen\n(CLIP / Wh)'])
ax.set_ylabel('Efficiency (Score per Wh)', fontsize=12)
ax.set_title('Energy Efficiency Comparison', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3)

# Add mean values as text
llm_eff_mean = df_llm['efficiency'].mean()
img_eff_mean = df_img['efficiency'].mean()
ax.text(1, llm_eff_mean, f'μ={llm_eff_mean:.2f}', ha='left', va='bottom', fontsize=10)
ax.text(2, img_eff_mean, f'μ={img_eff_mean:.2f}', ha='left', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('results/plots/cross_modal_efficiency.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/plots/cross_modal_efficiency.png")
plt.close()

# ============================================================================
# Save results
# ============================================================================

df_results.to_csv('results/cross_modal_correlation_comparison.csv', index=False)
print("\n✅ Saved results to: results/cross_modal_correlation_comparison.csv")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ CROSS-MODAL ANALYSIS COMPLETE")
print("="*70)

print("\n📊 KEY FINDINGS:")

print(f"\n1. CORRELATION COMPARISON:")
for _, row in df_results.iterrows():
    print(f"   {row['modality'].upper():10s}: r = {row['pearson_r']:+.3f} (p = {row['pearson_p']:.6f})")

print(f"\n2. ENERGY CONSUMPTION:")
print(f"   LLM average:      {llm_energy:.2f} Wh")
print(f"   ImageGen average: {img_energy:.2f} Wh")
print(f"   Ratio: {img_energy/llm_energy:.2f}× (ImageGen uses {abs(1-img_energy/llm_energy)*100:.0f}% {'more' if img_energy > llm_energy else 'less'} energy)")

print(f"\n3. EFFICIENCY:")
print(f"   LLM:      {llm_eff_mean:.2f} accuracy% / Wh")
print(f"   ImageGen: {img_eff_mean:.2f} CLIP / Wh")
print(f"   Note: These are different metrics and not directly comparable")

print(f"\n4. CORRELATION INTERPRETATION:")
if llm_r > 0 and img_r > 0:
    print("   Both modalities show POSITIVE energy-quality correlation")
    print("   (More energy → Better performance)")
elif llm_r < 0 and img_r < 0:
    print("   Both modalities show NEGATIVE energy-quality correlation")
    print("   (More energy → Worse performance)")
else:
    print("   ⚠️  OPPOSITE correlation directions between modalities!")
    print("   This suggests fundamentally different scaling behaviors")

print("\n📁 Output files:")
print("   - results/cross_modal_correlation_comparison.csv")
print("   - results/plots/cross_modal_comparison.png")
print("   - results/plots/cross_modal_distributions.png")
print("   - results/plots/cross_modal_efficiency.png")

print("\n" + "="*70)
