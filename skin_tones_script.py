import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
import matplotlib as mpl 
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from scipy.stats import chisquare



out_dir = "/Users/rohanrattan/Desktop/Derm_Audit/"

# Say, "the default sans-serif font is COMIC SANS"
mpl.rcParams['font.sans-serif'] = "Arial"
# Then, "ALWAYS use sans-serif fonts"
mpl.rcParams['font.family'] = "sans-serif"
mpl.rcParams['font.size']= 9

df = pd.read_excel("/Users/rohanrattan/Documents/Derm_audit_template_LC.xls", engine="xlrd")
df.columns = [c.strip() for c in df.columns]

# ---------------------------
# Global exclusion: remove images with notes (unclear images)
# ---------------------------

# Try to find the notes column robustly
notes_candidates = [c for c in df.columns if c.lower().strip() in ["notes", "note", "comments", "comment"]]

if len(notes_candidates) == 0:
    print("WARNING: No Notes/Comments column found — no exclusion applied.")
else:
    notes_col = notes_candidates[0]  # pick the first match
    n_before = len(df)

    # Keep rows where notes are truly empty / missing
    # - isna() catches real NaNs
    # - strip() handles "   "
    # - != "" ensures not text
    mask_keep = df[notes_col].isna() | (df[notes_col].astype(str).str.strip() == "")

    df = df[mask_keep].copy()
    future_df = df[mask_keep].copy()
    n_after = len(df)

    print(f"Using '{notes_col}' as notes column.")
    print(f"Excluded {n_before - n_after} images with notes; {n_after} images retained for ALL figures.")

# Keep only rows with what we need
df = df.dropna(subset=["Week", "Skin Tone Category", "Category"])

# For later use in cohens analysis
id_col = "Image_ID"   # must match your sheet column name
clean_ids = set(df[id_col].dropna().unique())
print(f"Cleaned image set for main figures: n = {len(clean_ids)}")

# Standardize types
df["Week"] = df["Week"].astype(int)
df["Week_Label"] = df["Week"].apply(lambda x: f"Week{x}")

# Disease category mapping (1–10)
disease_map = {
    1: "Autoimmune & CTD",
    2: "Inflammatory Arthritis & SpA",
    3: "Vasculitic & Vascular",
    4: "Papulosquamous & Chr. Infl.",
    5: "Eczematous & Barrier",
    6: "Infectious Dermatoses",
    7: "Metabolic & Crystal Deposition",
    8: "Drug-Induced & Immune-Mediated",
    9: "Neoplastic & Pre-Neoplastic",
    10: "Hair, Nail, & Appendage",
}
df["Disease_Category"] = df["Category"].astype(int).map(disease_map)

# Order for skin tone categories
tone_order = [ "Dark/Black", "Medium/Brown", "Light/White"]
df["Skin Tone Category"] = pd.Categorical(df["Skin Tone Category"], categories=tone_order, ordered=True)

# Skin-tone-inspired palette (light -> dark)
tone_palette = {
    "Light/White":  "#F3E5D8",
    "Medium/Brown": "#C68642",
    "Dark/Black":   "#4B2E2B",
}

sns.set_theme(style="darkgrid", context="paper")

# ---------------------------
# Plot 1: Week x Skin Tone (stacked %)
# ---------------------------
week_counts = (
    df.groupby(["Week_Label", "Skin Tone Category"])
      .size()
      .reset_index(name="Count")
)
week_counts["Percent"] = week_counts.groupby("Week_Label")["Count"].transform(lambda x: x / x.sum() * 100)

week_order = sorted(week_counts["Week_Label"].unique(), key=lambda x: int(x.replace("Week", "")))

fig, ax = plt.subplots(figsize=(3.5, 2.0))
bottom = np.zeros(len(week_order))

for tone in tone_order:
    vals = (
        week_counts[week_counts["Skin Tone Category"] == tone]
        .set_index("Week_Label")
        .reindex(week_order)["Percent"]
        .fillna(0)
        .values
    )
    ax.bar(
        week_order, vals, bottom=bottom,
        label=tone, color=tone_palette[tone],
        edgecolor="white", linewidth=0.6
    )
    bottom += vals

ax.set_ylim(0, 100)
ax.set_ylabel("Proportion of Images (%)", fontsize = 9)
ax.set_xlabel("", fontsize = 9)
#ax.set_title("Percentage Distribution of Skin Tones by Week", fontsize = 9)
ax.legend(title="Skin Tone", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize = 9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)

plt.tight_layout()
fig.savefig(out_dir + 'Week_Skintone.png', dpi=400)
plt.show()

# ---------------------------
# Figure: % Dark/Black Images per Week
# ---------------------------

# Ensure week order exists
week_order = sorted(df["Week_Label"].unique(), key=lambda x: int(x.replace("Week", "")))

dark_by_week = (
    df.groupby(["Week_Label", "Skin Tone Category"])
      .size()
      .reset_index(name="Count")
)

dark_by_week["Percent"] = dark_by_week.groupby("Week_Label")["Count"].transform(
    lambda x: x / x.sum() * 100
)

dark_only = (
    dark_by_week[dark_by_week["Skin Tone Category"] == "Dark/Black"]
    .set_index("Week_Label")
    .reindex(week_order)
)

# Only fill numeric NaNs
dark_only["Percent"] = dark_only["Percent"].fillna(0)

fig, ax = plt.subplots(figsize=(2.5, 2.0))

bars = ax.bar(
    dark_only.index,
    dark_only["Percent"].values,
    color=tone_palette["Dark/Black"],
    edgecolor="white",
    linewidth=0.7
)

ax.set_ylim(0, 100)
ax.set_ylabel("Proportion of Images (%)", fontsize=9)
#ax.set_xlabel("Week", fontsize=9)
#ax.set_title("Dark/Black Skin Tone Representation by Week", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)

for bar in bars:
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width()/2,
        h + 1.5,
        f"{h:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()
fig.savefig(out_dir + "Figure_darkblack_by_week.png", dpi=400, bbox_inches="tight")
plt.show()

# ---------------------------
# Figure: % Medium/Brown Images per Week
# ---------------------------

# Ensure week order exists
week_order = sorted(df["Week_Label"].unique(), key=lambda x: int(x.replace("Week", "")))

dark_by_week = (
    df.groupby(["Week_Label", "Skin Tone Category"])
      .size()
      .reset_index(name="Count")
)

dark_by_week["Percent"] = dark_by_week.groupby("Week_Label")["Count"].transform(
    lambda x: x / x.sum() * 100
)

dark_only = (
    dark_by_week[dark_by_week["Skin Tone Category"] == "Medium/Brown"]
    .set_index("Week_Label")
    .reindex(week_order)
)

# Only fill numeric NaNs
dark_only["Percent"] = dark_only["Percent"].fillna(0)

fig, ax = plt.subplots(figsize=(2.5, 2.0))

bars = ax.bar(
    dark_only.index,
    dark_only["Percent"].values,
    color=tone_palette["Medium/Brown"],
    edgecolor="white",
    linewidth=0.7
)

ax.set_ylim(0, 100)
ax.set_ylabel("Proportion of Images (%)", fontsize=9)
#ax.set_xlabel("Week", fontsize=9)
#ax.set_title("Medium/Brown Skin Tone Representation by Week", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)

for bar in bars:
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width()/2,
        h + 1.5,
        f"{h:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()
fig.savefig(out_dir + "Figure_MediumBrown_by_week.png", dpi=400, bbox_inches="tight")
plt.show()

# ---------------------------
# Figure: % Light/White Images per Week
# ---------------------------

# Ensure week order exists
week_order = sorted(df["Week_Label"].unique(), key=lambda x: int(x.replace("Week", "")))

dark_by_week = (
    df.groupby(["Week_Label", "Skin Tone Category"])
      .size()
      .reset_index(name="Count")
)

dark_by_week["Percent"] = dark_by_week.groupby("Week_Label")["Count"].transform(
    lambda x: x / x.sum() * 100
)

dark_only = (
    dark_by_week[dark_by_week["Skin Tone Category"] == "Light/White"]
    .set_index("Week_Label")
    .reindex(week_order)
)

# Only fill numeric NaNs
dark_only["Percent"] = dark_only["Percent"].fillna(0)

fig, ax = plt.subplots(figsize=(2.5, 2.0))

bars = ax.bar(
    dark_only.index,
    dark_only["Percent"].values,
    color=tone_palette["Light/White"],
    edgecolor="white",
    linewidth=0.7
)

ax.set_ylim(0, 100)
ax.set_ylabel("Proportion of Images (%)", fontsize=9)
#ax.set_xlabel("Week", fontsize=9)
#ax.set_title("Light/White Skin Tone Representation by Week", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)

for bar in bars:
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width()/2,
        h + 1.5,
        f"{h:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()
fig.savefig(out_dir + "Figure_LightWhite_by_week.png", dpi=400, bbox_inches="tight")
plt.show()
# ---------------------------
# Plot 2: Skin Tone (stacked %) x GroupedWeeks 
# ---------------------------

# Compute overall percentages
tone_counts = (
    df.groupby("Skin Tone Category")
      .size()
      .reindex(tone_order)
      .fillna(0)
      .astype(int)
)

tone_percent = tone_counts / tone_counts.sum() * 100

# ---------------------------
# Chi-Square Goodness-of-Fit Test
# (Tests whether skin tones are equally distributed)
# ---------------------------
chi2_stat, p_value = chisquare(tone_counts.values)
n_total = tone_counts.sum()
n_categories = len(tone_order)
dof = n_categories - 1

print("\n=== Chi-Square Goodness-of-Fit Test (Equal Distribution) ===")
print(f"  χ²({dof}) = {chi2_stat:.3f},  p = {p_value:.2e},  N = {n_total}")
if p_value < 0.05:
    print("  → Skin tone distribution differs significantly from uniform (p < .05)")
else:
    print("  → No significant deviation from uniform distribution (p ≥ .05)")

# Plot
fig, ax = plt.subplots(figsize=(4.0, 2.0))

bars = ax.bar(
    tone_order,
    tone_percent.values,
    color=[tone_palette[t] for t in tone_order],
    edgecolor="white",
    linewidth=0.7, 
)

# Formatting
ax.set_ylabel("Proportion of Images (%)", fontsize = 9)
ax.set_xlabel("Skin Tone Category", fontsize = 9)
#ax.set_title("Overall Skin Tone Representation", fontsize = 9)

ax.set_ylim(0, 100)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)

# ---------------------------
# Annotations (percent + n)
# ---------------------------
for bar, tone in zip(bars, tone_order):
    height = bar.get_height()
    n = tone_counts.loc[tone]

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1.5,
        f"{height:.1f}%\n(n={n})",
        ha="center",
        va="bottom",
        fontsize=9
    )

    
plt.tight_layout()
fig.savefig(out_dir + 'Skintone_groupedweek.png', dpi=400)
plt.show()

# ---------------------------
# Plot 3: Disease Category (1–10) x Skin Tone (stacked %)
# ---------------------------
cat_df = df.dropna(subset=["Disease_Category"]).copy()

cat_counts = (
    cat_df.groupby(["Disease_Category", "Skin Tone Category"])
          .size()
          .reset_index(name="Count")
)
cat_counts["Percent"] = cat_counts.groupby("Disease_Category")["Count"].transform(lambda x: x / x.sum() * 100)

# Keep disease categories in numeric order 1–10
disease_order = [disease_map[i] for i in range(1, 11) if disease_map.get(i) in cat_counts["Disease_Category"].unique()]

# Reverse so category 1 appears at the top
disease_order_reversed = disease_order[::-1]

fig, ax = plt.subplots(figsize=(6, 4))
left = np.zeros(len(disease_order_reversed))

for tone in tone_order:
    vals = (
        cat_counts[cat_counts["Skin Tone Category"] == tone]
        .set_index("Disease_Category")
        .reindex(disease_order_reversed)["Percent"]
        .fillna(0)
        .values
    )
    ax.barh(
        disease_order_reversed, vals, left=left,
        label=tone, color=tone_palette[tone],
        edgecolor="white", linewidth=0.6,
    )
    left += vals

ax.set_xlim(0, 100)
ax.set_xlabel("Proportion of Images (%)", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.25)

ax.tick_params(axis="y", labelsize=8)
ax.tick_params(axis="x", labelsize=8)

ax.legend(
    title="Skin Tone",
    loc="upper center",
    bbox_to_anchor=(0.5, 1.5),
    ncol=3,
    frameon=False,
    fontsize=9,
    title_fontsize=9
)
plt.tight_layout()
fig.savefig(out_dir + 'disease_skintone.png', dpi=400)
plt.show()

# ---------------------------
# Figure 6a: % Dark/Black by Disease Category (bar plot)
# ---------------------------

# Compute % Dark/Black within each disease category
dark_pct = (
    cat_df.groupby(["Disease_Category", "Skin Tone Category"])
          .size()
          .reset_index(name="Count")
)

dark_pct["Percent"] = dark_pct.groupby("Disease_Category")["Count"].transform(
    lambda x: x / x.sum() * 100
)

# Filter to Dark/Black only, reverse order so category 1 appears at top
dark_only = (
    dark_pct[dark_pct["Skin Tone Category"] == "Dark/Black"]
    .set_index("Disease_Category")
    .reindex(disease_order[::-1])
)

fig, ax = plt.subplots(figsize=(3.5, 4))

bars = ax.barh(
    dark_only.index,
    dark_only["Percent"].fillna(0).values,
    color=tone_palette["Dark/Black"],
    edgecolor="white",
    linewidth=0.7
)

ax.set_xlim(0, 100)
ax.set_xlabel("Proportion of Images (%)", fontsize=9)
#ax.set_title("Dark/Black Skin Tone Representation by Disease Category", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.25)

ax.tick_params(axis="y", labelsize=8)
ax.tick_params(axis="x", labelsize=8)

# Annotate % at end of each bar
for bar in bars:
    w = bar.get_width()
    ax.text(w + 1.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%",
            ha="left", va="center", fontsize=8)

plt.tight_layout()
fig.savefig(out_dir + "Figure6_darkblack_by_disease_category.png", dpi=400, bbox_inches="tight")
plt.show()

# ---------------------------
# Figure 6b: % Medium/Brown by Disease Category (horizontal bar plot)
# ---------------------------

dark_pct = (
    cat_df.groupby(["Disease_Category", "Skin Tone Category"])
          .size()
          .reset_index(name="Count")
)

dark_pct["Percent"] = dark_pct.groupby("Disease_Category")["Count"].transform(
    lambda x: x / x.sum() * 100
)

# Filter to Medium/Brown only, reverse order so category 1 appears at top
dark_only = (
    dark_pct[dark_pct["Skin Tone Category"] == "Medium/Brown"]
    .set_index("Disease_Category")
    .reindex(disease_order[::-1])
)

fig, ax = plt.subplots(figsize=(3.5, 4))

bars = ax.barh(
    dark_only.index,
    dark_only["Percent"].fillna(0).values,
    color=tone_palette["Medium/Brown"],
    edgecolor="white",
    linewidth=0.7
)

ax.set_xlim(0, 100)
ax.set_xlabel("Proportion of Images (%)", fontsize=9)
#ax.set_title("Medium/Brown Skin Tone Representation by Disease Category", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.25)

ax.tick_params(axis="y", labelsize=8)
ax.tick_params(axis="x", labelsize=8)

# Annotate % at end of each bar
for bar in bars:
    w = bar.get_width()
    ax.text(w + 1.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%",
            ha="left", va="center", fontsize=8)

plt.tight_layout()
fig.savefig(out_dir + "Figure6_mediumbrown_by_disease_category.png", dpi=400, bbox_inches="tight")
plt.show()

# ---------------------------
# Figure 6c: %  Light/White by Disease Category (bar plot)
# ---------------------------

dark_pct = (
    cat_df.groupby(["Disease_Category", "Skin Tone Category"])
          .size()
          .reset_index(name="Count")
)

dark_pct["Percent"] = dark_pct.groupby("Disease_Category")["Count"].transform(
    lambda x: x / x.sum() * 100
)

# Filter to Light/White only, reverse order so category 1 appears at top
dark_only = (
    dark_pct[dark_pct["Skin Tone Category"] == "Light/White"]
    .set_index("Disease_Category")
    .reindex(disease_order[::-1])
)

fig, ax = plt.subplots(figsize=(3.5, 4))

bars = ax.barh(
    dark_only.index,
    dark_only["Percent"].fillna(0).values,
    color=tone_palette["Light/White"],
    edgecolor="grey",
    linewidth=0.7
)

ax.set_xlim(0, 100)
ax.set_xlabel("Proportion of Images (%)", fontsize=9)
#ax.set_title("Light/White Skin Tone Representation by Disease Category", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", linestyle="--", alpha=0.25)

ax.tick_params(axis="y", labelsize=8)
ax.tick_params(axis="x", labelsize=8)

# Annotate % at end of each bar
for bar in bars:
    w = bar.get_width()
    ax.text(w + 1.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%",
            ha="left", va="center", fontsize=8)

plt.tight_layout()
fig.savefig(out_dir + "Figure6_lightwhite_by_disease_category.png", dpi=400, bbox_inches="tight")
plt.show()


###################### Cohen Analysis for difference in rating between residents 

r1_path = "/Users/rohanrattan/Documents/Derm_audit_template_LC.xls"  # Resident 1
r2_path = "/Users/rohanrattan/Documents/Derm_Audit_RXW.xls"  # <-- change to Resident 2 file
r1 = pd.read_excel(r1_path, engine="xlrd")
r2 = pd.read_excel(r2_path, engine="xlrd")

# Clean column names (keep this; it's not "data cleaning" in the analytic sense,
# it just prevents column name mismatch errors)
r1.columns = [c.strip() for c in r1.columns]
r2.columns = [c.strip() for c in r2.columns]

# Column names
id_col = "Image_ID"
label_col = "Skin Tone Category"
notes_col = "Notes"

# Keep only needed columns
r1 = r1[[id_col, label_col, notes_col]].copy()
r2 = r2[[id_col, label_col, notes_col]].copy()

# Merge raters (assumes you've already handled exclusions/normalization upstream)
merged = r1.merge(
    r2,
    on=id_col,
    how="inner",
    suffixes=("_r1", "_r2")
)

# ----------------------------------------------------
# Restrict rater agreement analysis to the SAME cleaned image set as earlier plots
# ----------------------------------------------------
filtered = merged[merged[id_col].isin(clean_ids)].copy()

# Minimal safety so the plot/statistics run
filtered = filtered.dropna(subset=[label_col + "_r1", label_col + "_r2"])

y1 = filtered[label_col + "_r1"].values
y2 = filtered[label_col + "_r2"].values

print(f"Kappa/Figure7 using main cleaned set: n = {len(filtered)}")

# ---------------------------
# Figure 7: Disagreement direction analysis (Blues-matched palette)
# ---------------------------

tone_to_ord = {"Light/White": 0, "Medium/Brown": 1, "Dark/Black": 2}
y1_ord = np.array([tone_to_ord[v] for v in y1])
y2_ord = np.array([tone_to_ord[v] for v in y2])

diff = np.abs(y1_ord - y2_ord)

agree = np.sum(diff == 0)
adjacent = np.sum(diff == 1)
extreme = np.sum(diff == 2)

total = len(diff)
if total == 0:
    raise ValueError("No paired ratings available for Figure 7 / kappa analysis.")

labels = ["Agreement", "Adjacent\n(1-step)", "Extreme\n(2-step)"]
values = [agree / total * 100, adjacent / total * 100, extreme / total * 100]
counts = [agree, adjacent, extreme]

blues_palette = ["#DEEBF7", "#9ECAE1", "#3182BD"]

fig, ax = plt.subplots(figsize=(3, 3.5))
bars = ax.bar(labels, values, color=blues_palette, edgecolor="white", linewidth=0.7)

ax.set_ylim(0, 100)
ax.set_ylabel("Proportion of Ratings (%)", fontsize=9)
ax.set_xlabel("")
ax.set_title("Rater Agreement and Direction of Disagreement", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)

for bar, pct, n in zip(bars, values, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        pct + 1.5,
        f"{pct:.1f}%\n(n={n})",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()
fig.savefig(out_dir + "Figure7_disagreement_direction_blues.png", dpi=400, bbox_inches="tight")
plt.show()

# ---------------------------
# Cohen's kappa
# ---------------------------
kappa = cohen_kappa_score(y1, y2)

# Weighted kappa (ordinal)
map_ord = {k: i for i, k in enumerate(tone_order)}
y1_ord = np.array([map_ord[v] for v in y1])
y2_ord = np.array([map_ord[v] for v in y2])

kappa_linear = cohen_kappa_score(y1_ord, y2_ord, weights="linear")
kappa_quad = cohen_kappa_score(y1_ord, y2_ord, weights="quadratic")

# ---------------------------
# Diagnostics
# ---------------------------
disagreement_rate = (y1 != y2).mean() * 100
cm = confusion_matrix(y1, y2, labels=tone_order)

# ---------------------------
# Figure 4: Confusion matrix heatmap (rater agreement)
# ---------------------------
cm_df = pd.DataFrame(cm, index=tone_order, columns=tone_order)

fig, ax = plt.subplots(figsize=(5, 3.5))
sns.heatmap(
    cm_df,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=True,
    linewidths=0.6,
    linecolor="white",
    square=True,
    ax=ax
)

ax.set_xlabel("Resident 2 rating", fontsize=9)
ax.set_ylabel("Resident 1 rating", fontsize=9)
ax.set_title(
    f"Skin Tone Rating Agreement (n={len(filtered)})\n"
    f"κ={kappa:.2f}, weighted κ (linear)={kappa_linear:.2f}",
    fontsize=9
)

plt.tight_layout()
fig.savefig(out_dir + "figure4_confusion_matrix_heatmap.png", dpi=400)
plt.show()

print(f"Images included in κ analysis: n = {len(filtered)}")
print(f"Disagreement rate: {disagreement_rate:.1f}%")
print(f"Cohen's κ (unweighted): {kappa:.3f}")
print(f"Weighted κ (linear): {kappa_linear:.3f}")
print(f"Weighted κ (quadratic): {kappa_quad:.3f}")
print("\nConfusion matrix (rows=rater1, cols=rater2):")
print(cm_df)


# ---------------------------
# Figure 5: Combined Skin Tone Distribution (All Weeks)
# ---------------------------

# Aggregate counts across all data
combined_counts = (
    df.groupby("Skin Tone Category")
      .size()
      .reindex(tone_order)
      .fillna(0)
)

combined_percent = combined_counts / combined_counts.sum() * 100

fig, ax = plt.subplots(figsize=(3, 2))

bottom = 0
for tone in tone_order:
    value = combined_percent.loc[tone]
    ax.bar(
        ["All Images"],
        [value],
        bottom=bottom,
        color=tone_palette[tone],
        edgecolor="white",
        linewidth=0.6,
        label=tone
    )
    bottom += value

# Formatting
ax.set_ylim(0, 100)
ax.set_ylabel("Proportion of Images (%)", fontsize=9)
ax.set_xlabel("")
ax.set_title("Overall Skin Tone Distribution", fontsize=9)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", linestyle="--", alpha=0.25)

ax.legend(
    title="Skin Tone",
    frameon=False,
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=9
)

plt.tight_layout()
fig.savefig(out_dir + "figure_combined_skintone.png", dpi=400, bbox_inches="tight")
plt.show()

