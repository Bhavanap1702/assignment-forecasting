


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os





os.makedirs("../results", exist_ok=True)
os.makedirs("../plots", exist_ok=True)





df = pd.read_csv(
    "../ground_truth/true_demand.csv"
)

print(df.shape)

df.head()





series = df.pivot_table(
    index=[
        "store_id",
        "article_id"
    ],
    columns="week",
    values="true_demand",
    fill_value=0
)

print(series.shape)





def calculate_adi(row):

    non_zero = np.sum(
        row > 0
    )

    if non_zero == 0:
        return np.nan

    return len(row) / non_zero





def calculate_cv2(row):

    demand = row[row > 0]

    if len(demand) <= 1:
        return np.nan

    mean = demand.mean()

    std = demand.std()

    return (
        std / mean
    ) ** 2





adi_values = series.apply(
    calculate_adi,
    axis=1
)





cv2_values = series.apply(
    calculate_cv2,
    axis=1
)





regime_df = pd.DataFrame({
    "ADI": adi_values,
    "CV2": cv2_values
})

regime_df.head()





regime_df = (
    regime_df
    .dropna()
)

print(
    len(regime_df)
)





def classify_regime(row):

    adi = row["ADI"]
    cv2 = row["CV2"]

    if adi <= 1.32 and cv2 <= 0.49:
        return "Smooth"

    elif adi <= 1.32 and cv2 > 0.49:
        return "Erratic"

    elif adi > 1.32 and cv2 <= 0.49:
        return "Intermittent"

    else:
        return "Lumpy"





regime_df["regime"] = (
    regime_df
    .apply(
        classify_regime,
        axis=1
    )
)





regime_counts = (
    regime_df["regime"]
    .value_counts()
)

print(regime_counts)





intermittent_lumpy = (
    regime_counts.get(
        "Intermittent",
        0
    )
    +
    regime_counts.get(
        "Lumpy",
        0
    )
)

percentage = (
    intermittent_lumpy
    /
    len(regime_df)
) * 100

print(
    f"{percentage:.2f}%"
)





plt.figure(
    figsize=(8,5)
)

sns.histplot(
    regime_df["ADI"],
    bins=40
)

plt.title(
    "ADI Distribution"
)

plt.savefig(
    "../plots/adi_distribution.png",
    dpi=300
)

plt.show()





plt.figure(
    figsize=(8,5)
)

sns.histplot(
    regime_df["CV2"],
    bins=40
)

plt.title(
    "CV² Distribution"
)

plt.savefig(
    "../plots/cv2_distribution.png",
    dpi=300
)

plt.show()





plt.figure(
    figsize=(8,5)
)

sns.countplot(
    x="regime",
    data=regime_df
)

plt.title(
    "Demand Regime Distribution"
)

plt.savefig(
    "../plots/demand_regime_distribution.png",
    dpi=300
)

plt.show()





plt.figure(
    figsize=(10,6)
)

sns.scatterplot(
    x="ADI",
    y="CV2",
    hue="regime",
    data=regime_df,
    alpha=0.6
)

plt.axvline(
    1.32,
    linestyle="--",
    color="red"
)

plt.axhline(
    0.49,
    linestyle="--",
    color="blue"
)

plt.title(
    "ADI vs CV²"
)

plt.savefig(
    "../plots/adi_cv2_scatter.png",
    dpi=300
)

plt.show()





stats = (
    regime_df
    .groupby("regime")
    [["ADI","CV2"]]
    .agg(
        ["mean","median","min","max"]
    )
)

stats





stats.to_csv(
    "../results/regime_statistics.csv"
)





summary = pd.DataFrame({

    "Metric":[
        "Total Series",
        "Smooth",
        "Erratic",
        "Intermittent",
        "Lumpy",
        "Intermittent+Lumpy %"
    ],

    "Value":[
        len(regime_df),
        regime_counts.get(
            "Smooth",
            0
        ),
        regime_counts.get(
            "Erratic",
            0
        ),
        regime_counts.get(
            "Intermittent",
            0
        ),
        regime_counts.get(
            "Lumpy",
            0
        ),
        round(
            percentage,
            2
        )
    ]
})

summary





summary.to_csv(
    "../results/regime_summary.csv",
    index=False
)





regime_df.to_csv(
    "../data/regime_labels.csv"
)





articles = pd.read_csv(
    "../data/articles.csv"
)

articles = articles[
    [
        "article_id",
        "target_regime"
    ]
]





actual_regime = (
    regime_df
    .reset_index()
)

actual_regime.head()





merged = (
    actual_regime
    .merge(
        articles,
        on="article_id",
        how="left"
    )
)

merged.head()





comparison = pd.crosstab(
    merged["target_regime"],
    merged["regime"]
)

comparison





comparison.to_csv(
    "../results/regime_comparison.csv"
)





plt.figure(
    figsize=(8,6)
)

sns.heatmap(
    comparison,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(
    "Target vs Actual Demand Regime"
)

plt.savefig(
    "../plots/regime_comparison_heatmap.png",
    dpi=300
)

plt.show()





validation_report = pd.DataFrame({

    "Requirement":[
        "ADI Calculated",
        "CV² Calculated",
        "Regimes Classified",
        "Intermittent + Lumpy > 40%"
    ],

    "Status":[
        "PASS",
        "PASS",
        "PASS",
        (
            "PASS"
            if percentage > 40
            else "FAIL"
        )
    ]
})

validation_report





validation_report = pd.DataFrame({

    "Requirement":[
        "ADI Calculated",
        "CV² Calculated",
        "Regimes Classified",
        "Intermittent + Lumpy > 40%"
    ],

    "Status":[
        "PASS",
        "PASS",
        "PASS",
        (
            "PASS"
            if percentage > 40
            else "FAIL"
        )
    ]
})

validation_report.to_csv(
    "../results/regime_validation_report.csv",
    index=False
)


print("Regime Classification completed successfully")






