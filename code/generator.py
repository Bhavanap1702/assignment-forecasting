
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import os

from tqdm import tqdm





SEED = 42

np.random.seed(SEED)





folders = [
    "../data",
    "../ground_truth",
    "../plots",
    "../results"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print("Folders Created Successfully")





config = {
    "seed":42,
    "stores":40,
    "articles":150,
    "weeks":130,
    "promo_rate":0.08,
    "stockout_rate":0.07
}

with open("../config.yaml","w") as f:
    yaml.dump(config,f)

print("Config Saved")





stores = pd.DataFrame({
    "store_id":range(1,41),
    "store_size":np.random.uniform(
        0.5,
        2.0,
        40
    )
})

stores.head()





stores.to_csv(
    "../data/stores.csv",
    index=False
)





articles = pd.DataFrame({
    "article_id":range(1,151)
})

articles["base_rate"] = np.random.uniform(
    1,
    15,
    len(articles)
)

articles["elasticity"] = np.random.uniform(
    -2.5,
    -0.5,
    len(articles)
)

articles.head()





regimes = (
    ["smooth"]*25 +
    ["erratic"]*25 +
    ["intermittent"]*50 +
    ["lumpy"]*50
)

np.random.shuffle(regimes)

articles["target_regime"] = regimes





articles["launch_week"] = 1
articles["end_week"] = 130





launch_articles = np.random.choice(
    articles.index,
    int(0.15*150),
    replace=False
)

articles.loc[
    launch_articles,
    "launch_week"
] = np.random.randint(
    20,
    80,
    len(launch_articles)
)





end_articles = np.random.choice(
    articles.index,
    int(0.10*150),
    replace=False
)

articles.loc[
    end_articles,
    "end_week"
] = np.random.randint(
    80,
    120,
    len(end_articles)
)





articles.to_csv(
    "../data/articles.csv",
    index=False
)





records = []

for store in stores["store_id"]:

    for article in articles["article_id"]:

        for week in range(1,131):

            records.append([
                store,
                article,
                week
            ])

df = pd.DataFrame(
    records,
    columns=[
        "store_id",
        "article_id",
        "week"
    ]
)

print(df.shape)





df = df.merge(
    stores,
    on="store_id"
)

df = df.merge(
    articles,
    on="article_id"
)





df["seasonality"] = (
    1 +
    0.30 *
    np.sin(
        2*np.pi*
        df["week"]/52
    )
)





trend_map = {}

for article in articles["article_id"]:

    trend_map[article] = np.random.uniform(
        -0.005,
        0.005
    )

df["trend_rate"] = (
    df["article_id"]
    .map(trend_map)
)

df["trend"] = (
    1 +
    df["trend_rate"]*
    df["week"]
)





base_prices = {
    article:
    np.random.uniform(
        500,
        3000
    )
    for article in articles["article_id"]
}

df["base_price"] = (
    df["article_id"]
    .map(base_prices)
)





df["promo"] = (
    np.random.rand(
        len(df)
    ) < 0.08
).astype(int)





df["discount"] = np.where(
    df["promo"]==1,
    np.random.uniform(
        0.10,
        0.40,
        len(df)
    ),
    0
)





df["price"] = (
    df["base_price"]*
    (1-df["discount"])
)





df["price_effect"] = (
    df["price"]/
    df["base_price"]
)**df["elasticity"]





mean_demand = (
    df["base_rate"] *
    df["store_size"] *
    df["seasonality"] *
    df["trend"] *
    df["price_effect"]
)

# Create stronger regime behaviour

regime_factor = np.ones(len(df))

# Smooth
regime_factor[df["target_regime"] == "smooth"] = np.random.uniform(
    0.8,
    1.2,
    (df["target_regime"] == "smooth").sum()
)

# Erratic
regime_factor[df["target_regime"] == "erratic"] = np.random.uniform(
    0.2,
    3.0,
    (df["target_regime"] == "erratic").sum()
)

# Intermittent
inter_mask = (
    (df["target_regime"] == "intermittent")
)

regime_factor[inter_mask] = np.where(
    np.random.rand(inter_mask.sum()) < 0.85,
    0,
    np.random.uniform(
        0.5,
        2.0,
        inter_mask.sum()
    )
)

# Lumpy
lumpy_mask = (
    (df["target_regime"] == "lumpy")
)

regime_factor[lumpy_mask] = np.where(
    np.random.rand(lumpy_mask.sum()) < 0.92,
    0,
    np.random.uniform(
        2.0,
        8.0,
        lumpy_mask.sum()
    )
)

mean_demand = (
    mean_demand *
    regime_factor
)

mean_demand = np.maximum(
    mean_demand,
    0.01
)





df["true_demand"] = np.random.poisson(
    mean_demand
)





mask = (
    (df["week"] < df["launch_week"])
    |
    (df["week"] > df["end_week"])
)

df.loc[
    mask,
    "true_demand"
] = 0





buffer_stock = np.random.uniform(
    1.2,
    2.0,
    len(df)
)

df["inventory"] = (
    np.maximum(
        df["true_demand"] * buffer_stock,
        1
    )
).astype(int)





stockout_mask = (
    np.random.rand(
        len(df)
    ) < 0.05
)

df.loc[
    stockout_mask,
    "inventory"
] = 0





df["observed_sales"] = np.minimum(
    df["true_demand"],
    df["inventory"]
)

df["in_stock"] = (
    df["inventory"] > 0
).astype(int)





visible_cols = [
    "store_id",
    "article_id",
    "week",
    "price",
    "promo",
    "discount",
    "observed_sales",
    "in_stock"
]

df[
    visible_cols
].to_csv(
    "../data/observed_sales.csv",
    index=False
)





df[
    [
        "store_id",
        "article_id",
        "week",
        "true_demand"
    ]
].to_csv(
    "../ground_truth/true_demand.csv",
    index=False
)





promo_rate = (
    df["promo"]
    .mean()*100
)

print(
    f"Promotion Rate: {promo_rate:.2f}%"
)





stockout_rate = (
    (df["in_stock"]==0)
    .mean()*100
)

print(
    f"Stockout Rate: {stockout_rate:.2f}%"
)





validation = pd.DataFrame({
    "Requirement":[
        "Stores",
        "Articles",
        "Weeks",
        "Rows",
        "Promotion %",
        "Stockout %"
    ],
    "Actual":[
        stores.shape[0],
        articles.shape[0],
        130,
        len(df),
        round(promo_rate,2),
        round(stockout_rate,2)
    ]
})

validation





validation.to_csv(
    "../results/generator_validation.csv",
    index=False
)





sns.countplot(
    x="promo",
    data=df
)

plt.title(
    "Promotion Distribution"
)

plt.savefig(
    "../plots/promo_distribution.png"
)

plt.show()





sns.countplot(
    x="in_stock",
    data=df
)

plt.title(
    "Stock Availability"
)

plt.savefig(
    "../plots/stockout_distribution.png"
)

plt.show()



print("Generator completed successfully")



