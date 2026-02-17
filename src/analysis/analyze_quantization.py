#!/usr/bin/env python3
"""
Quantization Analysis: FP16 vs INT8 vs INT4
Fixed to work with correct database schemas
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
plt.rcParams['figure.figsize'] = (12, 8)

# Create output directory
Path("results/plots").mkdir(parents=True, exist_ok=True)

print("\n" + "="*70)
print("QUANTIZATION ANALYSIS: FP16 vs INT8 vs INT4")
print("="*70)

# ============================================================================
# Load FP16 data from runs.db (CORRECT COLUMN NAMES!)
# ============================================================================

print("\n📂 Loading FP16 data from runs.db...")

conn_fp16 = sqlite3.connect('data/runs.db')

# FIXED QUERY - use limit_n, total_energy_wh, accuracy, mode
query_fp16 = """
SELECT 
    model,
    task,
    limit_n as samples,
    elapsed_s as time_s,
    total_energy_wh as energy_wh,
    accuracy
FROM runs
WHERE 
    mode = 'llm'
    AND limit_n = 500
    AND accuracy IS NOT NULL
    AND total_energy_wh > 0
ORDER BY model, task
"""

df_fp16 = pd.read_sql_query(query_fp16, conn_fp16)
df_fp16['precision'] = 'FP16'
df_fp16['base_model'] = df_fp16['model']  # No suffix for FP16

print(f"✅ Loaded {len(df_fp16)} FP16 runs")
print(f"   Models: {df_fp16['model'].nunique()}")
print(f"   Tasks: {df_fp16['task'].nunique()}")

conn_fp16.close()

# ============================================================================
# Load INT8/INT4 data from results/benchmark_results.db (CORRECT SCHEMA!)
# ============================================================================

print("\n📂 Loading INT8/INT4 data from results/benchmark_results.db...")

try:
    conn_quant = sqlite3.connect('data/results/benchmark_results.db')
    
    # FIXED QUERY - use correct column names from schema
    query_quant = """
    SELECT 
        model,
        task,
        samples,
        time_s,
        energy_wh,
        accuracy_pct as accuracy
    FROM runs
    WHERE 
        mode = 'llm'
        AND samples = 500
        AND accuracy_pct IS NOT NULL
        AND energy_wh > 0
        AND model LIKE '%@%'
    ORDER BY model, task
    """
    
    df_quant = pd.read_sql_query(query_quant, conn_quant)
    
    # Extract precision and base model from model name
    # e.g., "facebook/opt-350m@int8" -> base="facebook/opt-350m", precision="INT8"
    def extract_precision(model_str):
        if '@int8' in model_str.lower():
            return 'INT8', model_str.split('@')[0]
        elif '@int4' in model_str.lower():
            return 'INT4', model_str.split('@')[0]
        else:
            return 'FP16', model_str
    
    df_quant[['precision', 'base_model']] = df_quant['model'].apply(
        lambda x: pd.Series(extract_precision(x))
    )
    
    print(f"✅ Loaded {len(df_quant)} quantized runs")
    print(f"   INT8 runs: {len(df_quant[df_quant['precision'] == 'INT8'])}")
    print(f"   INT4 runs: {len(df_quant[df_quant['precision'] == 'INT4'])}")
    print(f"   Models: {df_quant['base_model'].nunique()}")
    print(f"   Tasks: {df_quant['task'].nunique()}")
    
    conn_quant.close()
    
except Exception as e:
    print(f"⚠️  Warning: Could not load quantized data: {e}")
    print("   Creating empty dataframe...")
    df_quant = pd.DataFrame(columns=['model', 'task', 'samples', 'precision', 
                                      'time_s', 'energy_wh', 'accuracy', 'base_model'])

# ============================================================================
# Combine all data
# ============================================================================

df_all = pd.concat([df_fp16, df_quant], ignore_index=True)

print(f"\n📊 Combined dataset: {len(df_all)} total runs")
print(f"   FP16:  {len(df_all[df_all['precision'] == 'FP16'])}")
print(f"   INT8:  {len(df_all[df_all['precision'] == 'INT8'])}")
print(f"   INT4:  {len(df_all[df_all['precision'] == 'INT4'])}")

# ============================================================================
# ANALYSIS 1: Overall Statistics by Precision
# ============================================================================

print("\n" + "="*70)
print("ANALYSIS 1: STATISTICS BY PRECISION LEVEL")
print("="*70)

for precision in ['FP16', 'INT8', 'INT4']:
    data = df_all[df_all['precision'] == precision]
    
    if len(data) == 0:
        print(f"\n⚠️  {precision}: No data")
        continue
    
    print(f"\n📊 {precision} (n={len(data)})")
    print(f"   Energy:   {data['energy_wh'].mean():.2f} ± {data['energy_wh'].std():.2f} Wh")
    print(f"             Range: {data['energy_wh'].min():.2f} - {data['energy_wh'].max():.2f} Wh")
    print(f"   Accuracy: {data['accuracy'].mean():.2f} ± {data['accuracy'].std():.2f}%")
    print(f"             Range: {data['accuracy'].min():.2f} - {data['accuracy'].max():.2f}%")
    print(f"   Efficiency: {(data['accuracy'] / data['energy_wh']).mean():.3f} %/Wh")

# ============================================================================
# ANALYSIS 2: Matched Model Comparison (CRITICAL!)
# ============================================================================

print("\n" + "="*70)
print("ANALYSIS 2: QUANTIZATION TRADEOFF (Matched Models)")
print("="*70)

# Find models tested at multiple precisions
model_task_precisions = df_all.groupby(['base_model', 'task'])['precision'].apply(list).reset_index()

comparisons = []

for _, row in model_task_precisions.iterrows():
    base_model = row['base_model']
    task = row['task']
    precisions = row['precision']
    
    # Need FP16 baseline
    if 'FP16' not in precisions:
        continue
    
    # Get FP16 data
    fp16_data = df_all[(df_all['base_model'] == base_model) & 
                       (df_all['task'] == task) & 
                       (df_all['precision'] == 'FP16')]
    
    if len(fp16_data) == 0:
        continue
    
    fp16_energy = fp16_data['energy_wh'].mean()
    fp16_accuracy = fp16_data['accuracy'].mean()
    
    # Compare with INT8
    if 'INT8' in precisions:
        int8_data = df_all[(df_all['base_model'] == base_model) & 
                           (df_all['task'] == task) & 
                           (df_all['precision'] == 'INT8')]
        
        if len(int8_data) > 0:
            int8_energy = int8_data['energy_wh'].mean()
            int8_accuracy = int8_data['accuracy'].mean()
            
            energy_reduction = ((fp16_energy - int8_energy) / fp16_energy) * 100
            accuracy_change = int8_accuracy - fp16_accuracy
            
            comparisons.append({
                'model': base_model,
                'task': task,
                'comparison': 'FP16 vs INT8',
                'fp16_energy': fp16_energy,
                'fp16_accuracy': fp16_accuracy,
                'quant_energy': int8_energy,
                'quant_accuracy': int8_accuracy,
                'energy_reduction_%': energy_reduction,
                'accuracy_change': accuracy_change
            })
    
    # Compare with INT4
    if 'INT4' in precisions:
        int4_data = df_all[(df_all['base_model'] == base_model) & 
                           (df_all['task'] == task) & 
                           (df_all['precision'] == 'INT4')]
        
        if len(int4_data) > 0:
            int4_energy = int4_data['energy_wh'].mean()
            int4_accuracy = int4_data['accuracy'].mean()
            
            energy_reduction = ((fp16_energy - int4_energy) / fp16_energy) * 100
            accuracy_change = int4_accuracy - fp16_accuracy
            
            comparisons.append({
                'model': base_model,
                'task': task,
                'comparison': 'FP16 vs INT4',
                'fp16_energy': fp16_energy,
                'fp16_accuracy': fp16_accuracy,
                'quant_energy': int4_energy,
                'quant_accuracy': int4_accuracy,
                'energy_reduction_%': energy_reduction,
                'accuracy_change': accuracy_change
            })

if len(comparisons) > 0:
    df_comp = pd.DataFrame(comparisons)
    
    print(f"\n✅ Found {len(df_comp)} matched comparisons")
    
    # Summary statistics
    for comp_type in ['FP16 vs INT8', 'FP16 vs INT4']:
        comp_data = df_comp[df_comp['comparison'] == comp_type]
        
        if len(comp_data) == 0:
            continue
        
        print(f"\n📈 {comp_type} (n={len(comp_data)}):")
        print(f"   Average energy reduction: {comp_data['energy_reduction_%'].mean():.1f}%")
        print(f"                             (range: {comp_data['energy_reduction_%'].min():.1f}% to {comp_data['energy_reduction_%'].max():.1f}%)")
        print(f"   Average accuracy change:  {comp_data['accuracy_change'].mean():.2f} percentage points")
        print(f"                             (range: {comp_data['accuracy_change'].min():.2f} to {comp_data['accuracy_change'].max():.2f} pts)")
    
    # Save detailed results
    df_comp.to_csv('results/quantization_comparison.csv', index=False)
    print("\n✅ Saved: results/quantization_comparison.csv")
    
    # Print detailed table
    print("\n📋 DETAILED COMPARISON TABLE:")
    print("="*100)
    for _, row in df_comp.iterrows():
        model_short = row['model'].split('/')[-1]
        print(f"\n{model_short} | {row['task']} | {row['comparison']}")
        print(f"  Energy:   {row['fp16_energy']:.2f} Wh → {row['quant_energy']:.2f} Wh  ({row['energy_reduction_%']:+.1f}%)")
        print(f"  Accuracy: {row['fp16_accuracy']:.1f}% → {row['quant_accuracy']:.1f}%  ({row['accuracy_change']:+.1f} pts)")
    
else:
    print("\n⚠️  No matched model-task pairs found!")
    df_comp = pd.DataFrame()

# ============================================================================
# VISUALIZATION 1: Side-by-side comparison per model
# ============================================================================

if len(df_comp) > 0:
    print("\n📊 Creating visualizations...")
    
    # Get unique models
    unique_models = df_comp['model'].unique()
    
    fig, axes = plt.subplots(len(unique_models), 2, figsize=(14, 4*len(unique_models)))
    
    if len(unique_models) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, model in enumerate(unique_models):
        model_data = df_comp[df_comp['model'] == model]
        model_short = model.split('/')[-1]
        
        # Plot 1: Energy comparison
        ax1 = axes[idx, 0]
        
        tasks = model_data['task'].unique()
        x = np.arange(len(tasks))
        width = 0.25
        
        for i, (task, comp_type) in enumerate([(tasks[0], 'FP16 vs INT8'), (tasks[0], 'FP16 vs INT4')]):
            task_data_int8 = model_data[(model_data['task'] == task) & (model_data['comparison'] == 'FP16 vs INT8')]
            task_data_int4 = model_data[(model_data['task'] == task) & (model_data['comparison'] == 'FP16 vs INT4')]
            
            if len(task_data_int8) > 0:
                fp16_e = task_data_int8.iloc[0]['fp16_energy']
                int8_e = task_data_int8.iloc[0]['quant_energy']
                
                ax1.bar([0 - width, 0, 0 + width], 
                       [fp16_e, int8_e if len(task_data_int8) > 0 else 0, 
                        task_data_int4.iloc[0]['quant_energy'] if len(task_data_int4) > 0 else 0],
                       width, label=['FP16', 'INT8', 'INT4'])
        
        ax1.set_ylabel('Energy (Wh)', fontsize=11)
        ax1.set_title(f'{model_short} - Energy Consumption', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # Plot 2: Accuracy comparison
        ax2 = axes[idx, 1]
        
        if len(task_data_int8) > 0:
            fp16_a = task_data_int8.iloc[0]['fp16_accuracy']
            int8_a = task_data_int8.iloc[0]['quant_accuracy']
            
            ax2.bar([0 - width, 0, 0 + width],
                   [fp16_a, int8_a if len(task_data_int8) > 0 else 0,
                    task_data_int4.iloc[0]['quant_accuracy'] if len(task_data_int4) > 0 else 0],
                   width, label=['FP16', 'INT8', 'INT4'],
                   color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        
        ax2.set_ylabel('Accuracy (%)', fontsize=11)
        ax2.set_title(f'{model_short} - Accuracy', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/plots/quantization_model_comparison.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: results/plots/quantization_model_comparison.png")
    plt.close()

# ============================================================================
# VISUALIZATION 2: Scatter - Energy vs Accuracy by Precision
# ============================================================================

fig, ax = plt.subplots(figsize=(12, 8))

colors = {'FP16': '#1f77b4', 'INT8': '#ff7f0e', 'INT4': '#2ca02c'}
markers = {'FP16': 'o', 'INT8': 's', 'INT4': '^'}

for precision in ['FP16', 'INT8', 'INT4']:
    data = df_all[df_all['precision'] == precision]
    if len(data) > 0:
        ax.scatter(data['energy_wh'], data['accuracy'],
                  label=f'{precision} (n={len(data)})',
                  alpha=0.7, s=100, color=colors[precision],
                  marker=markers[precision],
                  edgecolors='black', linewidth=1)

ax.set_xlabel('Energy Consumption (Wh)', fontsize=13, fontweight='bold')
ax.set_ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
ax.set_title('Energy-Accuracy Tradeoff: FP16 vs INT8 vs INT4',
             fontsize=15, fontweight='bold')
ax.legend(fontsize=12, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/plots/quantization_scatter.png', dpi=300, bbox_inches='tight')
print("✅ Saved: results/plots/quantization_scatter.png")
plt.close()

# ============================================================================
# VISUALIZATION 3: Tradeoff visualization
# ============================================================================

if len(df_comp) > 0:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Energy reduction vs accuracy change
    for comp_type, color, marker in [('FP16 vs INT8', '#ff7f0e', 'o'), 
                                      ('FP16 vs INT4', '#2ca02c', '^')]:
        data = df_comp[df_comp['comparison'] == comp_type]
        if len(data) > 0:
            ax1.scatter(data['energy_reduction_%'], data['accuracy_change'],
                       s=120, alpha=0.7, color=color, marker=marker,
                       edgecolors='black', linewidth=1.5, label=comp_type)
    
    ax1.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=2, label='No accuracy change')
    ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Energy Reduction (%)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Accuracy Change (percentage points)', fontsize=13, fontweight='bold')
    ax1.set_title('Quantization Tradeoff', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Average impact bars
    avg_stats = df_comp.groupby('comparison').agg({
        'energy_reduction_%': ['mean', 'std'],
        'accuracy_change': ['mean', 'std']
    }).reset_index()
    
    x = np.arange(len(avg_stats))
    width = 0.35
    
    ax2.bar(x - width/2, avg_stats[('energy_reduction_%', 'mean')], width,
           yerr=avg_stats[('energy_reduction_%', 'std')],
           label='Energy Reduction (%)', color='#2ca02c', alpha=0.8,
           capsize=5, error_kw={'linewidth': 2})
    
    ax2.bar(x + width/2, avg_stats[('accuracy_change', 'mean')], width,
           yerr=avg_stats[('accuracy_change', 'std')],
           label='Accuracy Change (pts)', color='#d62728', alpha=0.8,
           capsize=5, error_kw={'linewidth': 2})
    
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_ylabel('Value', fontsize=13, fontweight='bold')
    ax2.set_title('Average Quantization Impact', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(avg_stats['comparison'])
    ax2.legend(fontsize=11)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/plots/quantization_tradeoff.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: results/plots/quantization_tradeoff.png")
    plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("✅ QUANTIZATION ANALYSIS COMPLETE")
print("="*70)

print("\n📊 SUMMARY FOR REPORT:")

if len(df_comp) > 0:
    print("\nQUANTIZATION RESULTS:")
    
    for comp_type in ['FP16 vs INT8', 'FP16 vs INT4']:
        data = df_comp[df_comp['comparison'] == comp_type]
        if len(data) > 0:
            print(f"\n{comp_type}:")
            print(f"  Sample size: {len(data)} model-task pairs")
            print(f"  Energy reduction: {data['energy_reduction_%'].mean():.1f}% ± {data['energy_reduction_%'].std():.1f}%")
            print(f"                    (range: {data['energy_reduction_%'].min():.1f}% to {data['energy_reduction_%'].max():.1f}%)")
            print(f"  Accuracy change:  {data['accuracy_change'].mean():.2f} ± {data['accuracy_change'].std():.2f} pts")
            print(f"                    (range: {data['accuracy_change'].min():.2f} to {data['accuracy_change'].max():.2f} pts)")

print("\n📁 Output files:")
print("   - results/quantization_comparison.csv")
print("   - results/plots/quantization_model_comparison.png")
print("   - results/plots/quantization_scatter.png")
print("   - results/plots/quantization_tradeoff.png")

print("\n" + "="*70)
