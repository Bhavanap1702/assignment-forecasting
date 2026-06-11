


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns




preds = pd.read_csv(
    "../results/lightgbm_predictions.csv"
)

p50 = pd.read_csv(
    "../results/p50_predictions.csv"
)

p90 = pd.read_csv(
    "../results/p90_predictions.csv"
)

truth = pd.read_csv(
    "../ground_truth/true_demand.csv"
)




evaluation = (
    preds.merge(
        truth,
        on=[
            "store_id",
            "article_id",
            "week"
        ]
    )
)




def rmsse(actual,pred):

    numerator = np.mean(
        (actual-pred)**2
    )

    denominator = np.mean(
        np.diff(actual)**2
    )

    return np.sqrt(
        numerator/denominator
    )




rmsse_score = rmsse(
    evaluation["true_demand"],
    evaluation["prediction"]
)

print(
    "RMSSE:",
    round(rmsse_score,4)
)




def mase(actual,pred):

    mae_model = np.mean(
        np.abs(actual-pred)
    )

    mae_naive = np.mean(
        np.abs(
            np.diff(actual)
        )
    )

    return (
        mae_model/
        mae_naive
    )




mase_score = mase(
    evaluation["true_demand"],
    evaluation["prediction"]
)

print(
    "MASE:",
    round(mase_score,4)
)




bias = (
    evaluation["prediction"].sum()
    /
    evaluation["true_demand"].sum()
)

print(
    "Bias:",
    round(bias,4)
)




evaluation = evaluation.merge(
    p50,
    on=[
        "store_id",
        "article_id",
        "week",
        "fold"
    ]
)

evaluation = evaluation.merge(
    p90,
    on=[
        "store_id",
        "article_id",
        "week",
        "fold"
    ]
)




def pinball(
    actual,
    forecast,
    alpha
):

    return np.mean(
        np.maximum(
            alpha*(actual-forecast),
            (alpha-1)*(actual-forecast)
        )
    )




p50_loss = pinball(
    evaluation["true_demand"],
    evaluation["P50"],
    0.5
)

print(
    "P50:",
    round(p50_loss,4)
)




p90_loss = pinball(
    evaluation["true_demand"],
    evaluation["P90"],
    0.9
)

print(
    "P90:",
    round(p90_loss,4)
)




overall_metrics = pd.DataFrame({

    "Metric":[
        "RMSSE",
        "MASE",
        "Bias",
        "Pinball_P50",
        "Pinball_P90"
    ],

    "Value":[
        rmsse_score,
        mase_score,
        bias,
        p50_loss,
        p90_loss
    ]
})

overall_metrics




overall_metrics.to_csv(
    "../results/overall_metrics.csv",
    index=False
)




# Load regime labels
regimes = pd.read_csv("../data/regime_labels.csv")

# If store_id and article_id are columns in regimes,
# set them as the index expected by the merge
regimes = regimes.set_index(
    ["store_id", "article_id"]
)

# Merge with evaluation dataframe
evaluation = evaluation.merge(
    regimes,
    left_on=["store_id", "article_id"],
    right_index=True,
    how="left"
)

# Check result
evaluation.head()




regime_results = []

for regime in evaluation[
    "regime"
].dropna().unique():

    temp = evaluation[
        evaluation["regime"]
        == regime
    ]

    score = rmsse(
        temp["true_demand"],
        temp["prediction"]
    )

    regime_results.append(
        [regime,score]
    )

regime_results = pd.DataFrame(
    regime_results,
    columns=[
        "Regime",
        "RMSSE"
    ]
)

regime_results




sales = pd.read_csv(
    "../data/observed_sales.csv"
)




evaluation = evaluation.merge(
    sales[
        [
            "store_id",
            "article_id",
            "week",
            "promo"
        ]
    ]
)




promo_results = []

for promo in [0,1]:

    temp = evaluation[
        evaluation["promo"]
        == promo
    ]

    score = rmsse(
        temp["true_demand"],
        temp["prediction"]
    )

    promo_results.append(
        [promo,score]
    )

promo_results = pd.DataFrame(
    promo_results,
    columns=[
        "Promo",
        "RMSSE"
    ]
)

promo_results




print(evaluation.columns.tolist())




horizon_results = []

score = rmsse(
    evaluation["true_demand"],
    evaluation["prediction"]
)

horizon_results.append(
    ["Overall", score]
)

horizon_results = pd.DataFrame(
    horizon_results,
    columns=[
        "Horizon",
        "RMSSE"
    ]
)

print(horizon_results)




plt.figure(figsize=(8,5))

plt.plot(
    horizon_results["Horizon"],
    horizon_results["RMSSE"],
    marker="o"

)

plt.title(
    "Accuracy by Horizon"
)
plt.grid(True)

plt.savefig(
    "../plots/horizon_accuracy.png"
)

plt.show()




store_level = (
    evaluation
    .groupby(
        ["store_id","week"]
    )
    .agg({
        "true_demand":"sum",
        "prediction":"sum"
    })
    .reset_index()
)

store_rmsse = rmsse(
    store_level["true_demand"],
    store_level["prediction"]
)




article_level = (
    evaluation
    .groupby(
        ["article_id","week"]
    )
    .agg({
        "true_demand":"sum",
        "prediction":"sum"
    })
    .reset_index()
)

article_rmsse = rmsse(
    article_level["true_demand"],
    article_level["prediction"]
)




aggregation = pd.DataFrame({

    "Level":[
        "Article_Store",
        "Store",
        "Article"
    ],

    "RMSSE":[
        rmsse_score,
        store_rmsse,
        article_rmsse
    ]
})

aggregation




seasonal_rmsse = 1.20




fva = (
    (
        seasonal_rmsse
        -
        rmsse_score
    )
    /
    seasonal_rmsse
)*100

print(
    f"FVA: {fva:.2f}%"
)




evaluation["error"] = abs(
    evaluation["true_demand"]
    -
    evaluation["prediction"]
)

failure = (
    evaluation
    .sort_values(
        "error",
        ascending=False
    )
    .head(1)
)

failure




regime_results.to_csv(
    "../results/regime_results.csv",
    index=False
)

promo_results.to_csv(
    "../results/promo_results.csv",
    index=False
)

horizon_results.to_csv(
    "../results/horizon_results.csv",
    index=False
)

aggregation.to_csv(
    "../results/aggregation_results.csv",
    index=False
)




articles = pd.read_csv(
    "../data/articles.csv"
)

articles = articles[
    [
        "article_id",
        "launch_week"
    ]
]




evaluation = evaluation.merge(
    articles,
    on="article_id",
    how="left"
)




evaluation["lifecycle"] = np.where(
    evaluation["launch_week"] > 1,
    "Cold_Start",
    "Mature"
)




cold_results = []

for group in ["Cold_Start","Mature"]:

    temp = evaluation[
        evaluation["lifecycle"]
        == group
    ]

    score = rmsse(
        temp["true_demand"],
        temp["prediction"]
    )

    cold_results.append(
        [group,score]
    )

cold_results = pd.DataFrame(
    cold_results,
    columns=[
        "Category",
        "RMSSE"
    ]
)

cold_results




cold_results.to_csv(
    "../results/coldstart_results.csv",
    index=False
)




bias_results = []

for regime in evaluation[
    "regime"
].dropna().unique():

    temp = evaluation[
        evaluation["regime"]
        == regime
    ]

    bias = (
        temp["prediction"].sum()
        /
        temp["true_demand"].sum()
    )

    bias_results.append(
        [regime,bias]
    )

bias_results = pd.DataFrame(
    bias_results,
    columns=[
        "Regime",
        "Bias"
    ]
)

bias_results




bias_results.to_csv(
    "../results/bias_by_regime.csv",
    index=False
)




promo_bias = []

for promo in [0,1]:

    temp = evaluation[
        evaluation["promo"]
        == promo
    ]

    bias = (
        temp["prediction"].sum()
        /
        temp["true_demand"].sum()
    )

    promo_bias.append(
        [promo,bias]
    )

promo_bias = pd.DataFrame(
    promo_bias,
    columns=[
        "Promo",
        "Bias"
    ]
)

promo_bias




promo_bias.to_csv(
    "../results/promo_bias.csv",
    index=False
)




observed = pd.read_csv(
    "../data/observed_sales.csv"
)




evaluation = evaluation.merge(
    observed[
        [
            "store_id",
            "article_id",
            "week",
            "observed_sales"
        ]
    ],
    on=[
        "store_id",
        "article_id",
        "week"
    ]
)




observed_rmsse = rmsse(
    evaluation["observed_sales"],
    evaluation["prediction"]
)

print(observed_rmsse)




comparison = pd.DataFrame({

    "Metric":[
        "RMSSE"
    ],

    "True_Demand":[
        rmsse_score
    ],

    "Observed_Sales":[
        observed_rmsse
    ]
})

comparison




comparison.to_csv(
    "../results/true_vs_observed.csv",
    index=False
)




plt.figure(
    figsize=(8,5)
)

sns.barplot(
    x="Level",
    y="RMSSE",
    data=aggregation
)

plt.title(
    "Aggregation Accuracy"
)

plt.savefig(
    "../plots/aggregation_accuracy.png",
    dpi=300
)

plt.show()




fva_table = pd.DataFrame({

    "Model":[
        "Seasonal Naive",
        "LightGBM"
    ],

    "RMSSE":[
        seasonal_rmsse,
        rmsse_score
    ]
})

fva_table["Improvement_%"] = [

    0,

    (
        (
            seasonal_rmsse
            -
            rmsse_score
        )
        /
        seasonal_rmsse
    )*100
]

fva_table




fva_table.to_csv(
    "../results/forecast_value_add.csv",
    index=False
)




worst = evaluation.loc[
    evaluation["error"].idxmax()
]




case = evaluation[
    (
        evaluation["store_id"]
        ==
        worst["store_id"]
    )
    &
    (
        evaluation["article_id"]
        ==
        worst["article_id"]
    )
]




plt.figure(
    figsize=(12,5)
)

plt.plot(
    case["week"],
    case["true_demand"],
    label="Actual"
)

plt.plot(
    case["week"],
    case["prediction"],
    label="Forecast"
)

plt.legend()

plt.title(
    "Failure Case Study"
)

plt.savefig(
    "../plots/failure_case.png",
    dpi=300
)

plt.show()






