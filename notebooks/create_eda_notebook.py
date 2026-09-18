"""
Script to construct notebooks/01_eda_ordinal_distribution.ipynb cleanly.
"""

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell(
        "# 01: Exploratory Data Analysis & Ordinal Severity Structure\n\n"
        "This notebook explores the **UK Department for Transport (DfT) Road Accident Dataset**, demonstrating:\n"
        "1. **Severe Class Imbalance**: The majority class (Slight) comprises 85.11% of the records, rendering standard classification accuracy deeply misleading.\n"
        "2. **Ordinal Structure**: Accident severity is strictly ordered (Fatal > Serious > Slight: 1 > 2 > 3). Misclassifying Fatal as Slight incurs catastrophic real-world cost.\n"
        "3. **Asymmetric Ordinal Cost Matrix**: Formalizing distance-weighted penalties for safety-critical decision making.\n"
        "4. **Environmental & Infrastructural Hazard Analysis**: Speed limits, road classifications, darkness, and weather."
    ),
    nbf.v4.new_code_cell(
        "import sys\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n\n"
        "sys.path.append('..')\n"
        "sns.set_theme(style='whitegrid')\n"
        "plt.rcParams['figure.dpi'] = 150"
    ),
    nbf.v4.new_code_cell(
        "# Load sample of processed dataset\n"
        "data_path = Path('../outputs/cleaned_dataset.csv')\n"
        "df = pd.read_csv(data_path, nrows=100000)\n"
        "print(f'Loaded {len(df):,} records with {len(df.columns)} features.')\n"
        "df[['Police_Force', 'Speed_limit', 'Number_of_Vehicles', 'Accident_Severity']].head()"
    ),
    nbf.v4.new_markdown_cell(
        "## 1. Class Distribution & The Majority-Class Collapse Hypothesis\n"
        "Notice the extreme rarity of Fatal accidents (1.29%) compared to Slight accidents (85.11%).\n"
        "A naive model that simply predicts Slight for all inputs achieves **85.11% accuracy**, but **0% recall on Fatal accidents**!"
    ),
    nbf.v4.new_code_cell(
        "counts = df['Accident_Severity'].value_counts().sort_index()\n"
        "props = df['Accident_Severity'].value_counts(normalize=True).sort_index()\n\n"
        "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))\n"
        "labels = ['1: Fatal', '2: Serious', '3: Slight']\n"
        "palette = ['#e74c3c', '#f39c12', '#2ecc71']\n\n"
        "ax1.bar(labels, counts, color=palette, edgecolor='black', alpha=0.85)\n"
        "ax1.set_title('Absolute Incident Counts', fontweight='bold')\n"
        "ax1.set_ylabel('Number of Collisions')\n"
        "for i, v in enumerate(counts):\n"
        "    ax1.text(i, v + 1000, f'{v:,}', ha='center', fontweight='bold', fontsize=9)\n\n"
        "ax2.pie(props, labels=labels, autopct='%1.2f%%', colors=palette, startangle=140, explode=[0.12, 0.05, 0])\n"
        "ax2.set_title('Class Proportion (%) — Severe Imbalance', fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell(
        "## 2. Ordinal Severity Misclassification Cost Matrix\n"
        "Unlike standard multiclass cross-entropy which treats all mistakes equally, our ordinal framework penalizes errors quadratically with distance and applies extra weight to fatal misclassifications."
    ),
    nbf.v4.new_code_cell(
        "from src.preprocessing.imbalance import get_ordinal_cost_matrix\n"
        "cost_mat = get_ordinal_cost_matrix(power=2.0, fatal_penalty_multiplier=5.0)\n\n"
        "fig, ax = plt.subplots(figsize=(6, 5))\n"
        "sns.heatmap(cost_mat, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,\n"
        "            xticklabels=labels, yticklabels=labels)\n"
        "ax.set_title('Asymmetric Ordinal Cost Matrix C(True, Predicted)', fontweight='bold')\n"
        "ax.set_xlabel('Predicted Class')\n"
        "ax.set_ylabel('Actual True Class')\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell(
        "## 3. Physical Causal Factors: Speed Limit vs Severity"
    ),
    nbf.v4.new_code_cell(
        "fig, ax = plt.subplots(figsize=(10, 5))\n"
        "sns.countplot(data=df, x='Speed_limit', hue='Accident_Severity', palette=palette, ax=ax)\n"
        "ax.set_title('Severity Distribution Across Statutory Speed Limits (mph)', fontweight='bold')\n"
        "ax.set_xlabel('Speed Limit (mph)')\n"
        "ax.set_ylabel('Collision Count')\n"
        "ax.legend(title='Severity', labels=labels)\n"
        "plt.tight_layout()\n"
        "plt.show()"
    )
]

nb.cells = cells
out_path = Path("notebooks/01_eda_ordinal_distribution.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Jupyter Notebook generated -> {out_path}")
