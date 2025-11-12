#!/usr/bin/env python3
"""
Defenders Chart Script
Generates a visualization showing the best defenders based on:
- Interceptions
- Pass Deflections
- Defensive TDs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 10)

# Sample defenders data
defenders_data = {
    'Defender Name': [
        'Stephon Gilmore',
        'Marlon Humphrey',
        'Jalen Ramsey',
        'Taron Johnson',
        'L\'Jarius Sneed',
        'Chris Jones',
        'Aaron Donald',
        'T.J. Watt',
        'Micah Parsons',
        'Nick Bosa',
        'Danielle Hunter',
        'George Karlaftis',
        'Amon-Ra St. Brown (Coverage)',
        'Kyle Fuller',
        'Xavien Howard'
    ],
    'Interceptions': [8, 7, 6, 6, 5, 2, 1, 2, 3, 4, 2, 3, 1, 4, 5],
    'Pass Deflections': [22, 18, 16, 20, 15, 8, 12, 6, 14, 11, 9, 10, 7, 13, 17],
    'Defensive TDs': [2, 1, 1, 2, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 2]
}

# Create DataFrame
df_defenders = pd.DataFrame(defenders_data)

# Calculate total defensive score (weighted combination of metrics)
df_defenders['Total Defensive Score'] = (
    df_defenders['Interceptions'] * 3 +  # Weight interceptions more heavily
    df_defenders['Pass Deflections'] * 1.5 +
    df_defenders['Defensive TDs'] * 6  # Weight TDs most heavily
)

# Sort by total defensive score
df_defenders = df_defenders.sort_values('Total Defensive Score', ascending=True)

# Create a comprehensive visualization
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('Top Defenders Performance Analysis', fontsize=18, fontweight='bold', y=0.995)

# 1. Horizontal Bar Chart - Total Defensive Score
ax1 = axes[0, 0]
colors_score = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df_defenders)))
bars1 = ax1.barh(df_defenders['Defender Name'], df_defenders['Total Defensive Score'], color=colors_score)
ax1.set_xlabel('Total Defensive Score', fontweight='bold', fontsize=11)
ax1.set_title('Overall Defensive Performance Score', fontweight='bold', fontsize=12)
ax1.grid(axis='x', alpha=0.3)
# Add value labels on bars
for i, bar in enumerate(bars1):
    width = bar.get_width()
    ax1.text(width, bar.get_y() + bar.get_height()/2, f'{width:.1f}', 
             ha='left', va='center', fontweight='bold', fontsize=9)

# 2. Horizontal Bar Chart - Interceptions
ax2 = axes[0, 1]
df_sorted_int = df_defenders.sort_values('Interceptions', ascending=True)
colors_int = plt.cm.Blues(np.linspace(0.4, 0.9, len(df_sorted_int)))
bars2 = ax2.barh(df_sorted_int['Defender Name'], df_sorted_int['Interceptions'], color=colors_int)
ax2.set_xlabel('Interceptions', fontweight='bold', fontsize=11)
ax2.set_title('Interceptions Count', fontweight='bold', fontsize=12)
ax2.grid(axis='x', alpha=0.3)
# Add value labels on bars
for i, bar in enumerate(bars2):
    width = bar.get_width()
    ax2.text(width, bar.get_y() + bar.get_height()/2, f'{int(width)}', 
             ha='left', va='center', fontweight='bold', fontsize=9)

# 3. Horizontal Bar Chart - Pass Deflections
ax3 = axes[1, 0]
df_sorted_def = df_defenders.sort_values('Pass Deflections', ascending=True)
colors_def = plt.cm.Oranges(np.linspace(0.4, 0.9, len(df_sorted_def)))
bars3 = ax3.barh(df_sorted_def['Defender Name'], df_sorted_def['Pass Deflections'], color=colors_def)
ax3.set_xlabel('Pass Deflections', fontweight='bold', fontsize=11)
ax3.set_title('Pass Deflections Count', fontweight='bold', fontsize=12)
ax3.grid(axis='x', alpha=0.3)
# Add value labels on bars
for i, bar in enumerate(bars3):
    width = bar.get_width()
    ax3.text(width, bar.get_y() + bar.get_height()/2, f'{int(width)}', 
             ha='left', va='center', fontweight='bold', fontsize=9)

# 4. Horizontal Bar Chart - Defensive TDs
ax4 = axes[1, 1]
df_sorted_td = df_defenders.sort_values('Defensive TDs', ascending=True)
colors_td = plt.cm.Reds(np.linspace(0.4, 0.9, len(df_sorted_td)))
bars4 = ax4.barh(df_sorted_td['Defender Name'], df_sorted_td['Defensive TDs'], color=colors_td)
ax4.set_xlabel('Defensive Touchdowns', fontweight='bold', fontsize=11)
ax4.set_title('Defensive Touchdowns', fontweight='bold', fontsize=12)
ax4.grid(axis='x', alpha=0.3)
# Add value labels on bars
for i, bar in enumerate(bars4):
    width = bar.get_width()
    if width > 0:
        ax4.text(width, bar.get_y() + bar.get_height()/2, f'{int(width)}', 
                 ha='left', va='center', fontweight='bold', fontsize=9)

plt.tight_layout()

# Display the chart
print("\n" + "="*70)
print("FANTASY FOOTBALL DEFENDERS PERFORMANCE CHART")
print("="*70)
print("\nGenerating comprehensive defenders visualization...\n")
plt.show()

# Print top 10 defenders table
print("\n" + "="*70)
print("TOP 10 DEFENDERS BY OVERALL DEFENSIVE SCORE")
print("="*70)
df_display = df_defenders.sort_values('Total Defensive Score', ascending=False).head(10)
df_display_formatted = df_display[['Defender Name', 'Interceptions', 'Pass Deflections', 'Defensive TDs', 'Total Defensive Score']].copy()
df_display_formatted['Interceptions'] = df_display_formatted['Interceptions'].astype(int)
df_display_formatted['Pass Deflections'] = df_display_formatted['Pass Deflections'].astype(int)
df_display_formatted['Defensive TDs'] = df_display_formatted['Defensive TDs'].astype(int)
df_display_formatted['Total Defensive Score'] = df_display_formatted['Total Defensive Score'].astype(int)

print("\n" + df_display_formatted.to_string(index=False))
print("\n" + "="*70)
print("Metric Weighting:")
print("  - Interceptions: 3x weight")
print("  - Pass Deflections: 1.5x weight")
print("  - Defensive TDs: 6x weight")
print("="*70 + "\n")

# Create an additional detailed comparison chart for top 5 defenders
fig2, ax = plt.subplots(figsize=(14, 8))

top_5 = df_defenders.sort_values('Total Defensive Score', ascending=False).head(5)
x = np.arange(len(top_5))
width = 0.25

bars_int = ax.bar(x - width, top_5['Interceptions'], width, label='Interceptions', color='#2E86AB', alpha=0.8)
bars_def = ax.bar(x, top_5['Pass Deflections'], width, label='Pass Deflections', color='#A23B72', alpha=0.8)
bars_td = ax.bar(x + width, top_5['Defensive TDs'], width, label='Defensive TDs', color='#F18F01', alpha=0.8)

ax.set_xlabel('Defenders', fontweight='bold', fontsize=12)
ax.set_ylabel('Count', fontweight='bold', fontsize=12)
ax.set_title('Top 5 Defenders - Detailed Metric Comparison', fontweight='bold', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels(top_5['Defender Name'], rotation=15, ha='right')
ax.legend(fontsize=11, loc='upper right')
ax.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bars in [bars_int, bars_def, bars_td]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.show()

print("\nChart generation complete!")
