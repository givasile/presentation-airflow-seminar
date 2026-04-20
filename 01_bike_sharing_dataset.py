import effector
import numpy as np
import tensorflow as tf
from tensorflow import keras
import random
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo

np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# fetch dataset
bike_sharing_dataset = fetch_ucirepo(id=275)

# data (as pandas dataframes)
X = bike_sharing_dataset.data.features
y = bike_sharing_dataset.data.targets

# preprocess
X = X.drop(["dteday", "atemp"], axis=1)

def preprocess(X, y):
    # Standarize X
    X_df = X
    x_mean = X_df.mean()
    x_std = X_df.std()
    X_df = (X_df - X_df.mean()) / X_df.std()

    # Standarize Y
    Y_df = y
    y_mean = Y_df.mean()
    y_std = Y_df.std()
    Y_df = (Y_df - Y_df.mean()) / Y_df.std()
    return X_df, Y_df, x_mean, x_std, y_mean, y_std

# shuffle and standarize all features
X_df, Y_df, x_mean, x_std, y_mean, y_std = preprocess(X, y)

def split(X_df, Y_df):
    # shuffle indices
    indices = X_df.index.tolist()
    np.random.shuffle(indices)

    # data split
    train_size = int(0.8 * len(X_df))

    X_train = X_df.iloc[indices[:train_size]]
    Y_train = Y_df.iloc[indices[:train_size]]
    X_test = X_df.iloc[indices[train_size:]]
    Y_test = Y_df.iloc[indices[train_size:]]

    return X_train, Y_train, X_test, Y_test

# train/test split
X_train, Y_train, X_test, Y_test = split(X_df, Y_df)

# Train - Evaluate - Explain a neural network
model = keras.Sequential([
    keras.layers.Dense(1024, activation="relu"),
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dense(1)
])

optimizer = keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss="mse", metrics=["mae", keras.metrics.RootMeanSquaredError()])
model.fit(X_train, Y_train, batch_size=512, epochs=20, verbose=1)
model.evaluate(X_train, Y_train, verbose=1)
model.evaluate(X_test, Y_test, verbose=1)

def model_jac(x):
    x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)
    with tf.GradientTape() as t:
        t.watch(x_tensor)
        pred = model(x_tensor)
        grads = t.gradient(pred, x_tensor)
    return grads.numpy()

def model_forward(x):
    return model(x).numpy().squeeze()

scale_x = {"mean": x_mean.iloc[3], "std": x_std.iloc[3]}
scale_y = {"mean": y_mean.iloc[0], "std": y_std.iloc[0]}
scale_x_list =[{"mean": x_mean.iloc[i], "std": x_std.iloc[i]} for i in range(len(x_mean))]
feature_names = X_df.columns.to_list()
target_name = "bike-rentals"


# Global Effect - SHAPDP
shapdp = effector.ShapDP(
    data=X_train.to_numpy(),
    model=model_forward,
    feature_names=feature_names,
    target_name=target_name,
    nof_instances=400
)

shapdp.fit(
    features=3,
    centering=True
)

xx = shapdp.feature_effect["feature_3"]["xx"] * scale_x["std"] + scale_x["mean"]
yy = shapdp.feature_effect["feature_3"]["yy"] * scale_y["std"] + scale_y["mean"]

y_mean = []
for i in range(24):
    ind = np.logical_and(xx >= i-0.1, xx < i + .1)
    y_mean.append(yy[ind].mean())

plt.figure()
plt.title("SHAP-DP")
plt.hlines(yy.mean(), 0, 23, color="black", linestyle="--", label="avg output")
plt.plot(np.linspace(0, 23, 24), y_mean, "b-", label="SHAP-DP")
plt.legend()
plt.xlabel("hr")
plt.ylabel("bike-rentals")
plt.savefig("figures/bike_sharing_global_shapdp.png", bbox_inches="tight")
plt.show(block=False)

plt.figure()
plt.title("SHAP-DP")
plt.plot(xx, yy, "rx", label="shap values")
plt.hlines(yy.mean(), 0, 23, color="black", linestyle="--", label="avg output")
plt.plot(np.linspace(0, 23, 24), y_mean, "b-", label="SHAP-DP")
plt.legend()
plt.xlabel("hr")
plt.ylabel("bike-rentals")
plt.savefig("figures/bike_sharing_global_shapdp_heterogeneity.png", bbox_inches="tight")
plt.show(block=False)


# pairwise plot
xx = X_train.to_numpy()[:, 3] * scale_x["std"] + scale_x["mean"]
yy = Y_train.to_numpy().squeeze() * scale_y["std"] + scale_y["mean"]

y_mean = []
for i in range(24):
    ind = np.logical_and(xx >= i-0.1, xx < i + .1)
    y_mean.append(yy[ind].mean())

plt.figure()
plt.title("Pairwise plot")
plt.plot(xx, yy, "rx", label="data points")
plt.hlines(yy.mean(), 0, 23, color="black", linestyle="--", label="avg output")
plt.plot(np.linspace(0, 23, 24), y_mean, "b-", label="average")
plt.legend()
plt.xlabel("hr")
plt.ylabel("bike-rentals")
plt.savefig("figures/bike_sharing_global_pairwise_heterogeneity.png", bbox_inches="tight")
plt.show(block=False)



# regional SHAP DP
ind_1 = X_train.iloc[:, 6] < 0
ind_2 = X_train.iloc[:, 6] >= 0

shapdp_1 = effector.ShapDP(
    data=X_train.to_numpy()[ind_1],
    model=model_forward,
    feature_names=feature_names,
    target_name=target_name,
    nof_instances=400
)

shapdp_1.fit(
    features=3,
    centering=True
)

xx = shapdp_1.feature_effect["feature_3"]["xx"] * scale_x["std"] + scale_x["mean"]
yy = shapdp_1.feature_effect["feature_3"]["yy"] * scale_y["std"] + scale_y["mean"]

y_mean = []
for i in range(24):
    ind = np.logical_and(xx >= i-0.1, xx < i + .1)
    y_mean.append(yy[ind].mean())

plt.figure()
plt.title("SHAP-DP")
plt.plot(xx, yy, "rx", label="shap values")
plt.hlines(yy.mean(), 0, 23, color="black", linestyle="--", label="avg output")
plt.plot(np.linspace(0, 23, 24), y_mean, "b-", label="SHAP-DP")
plt.legend()
plt.xlabel("hr | workingday != 1.0")
plt.ylabel("bike-rentals")
plt.savefig("figures/bike_sharing_regional_shapdp_weekends.png", bbox_inches="tight")
plt.show(block=False)


shapdp_2 = effector.ShapDP(
    data=X_train.to_numpy()[ind_2],
    model=model_forward,
    feature_names=feature_names,
    target_name=target_name,
    nof_instances=400
)

shapdp_2.fit(
    features=3,
    centering=True
)

xx = shapdp_2.feature_effect["feature_3"]["xx"] * scale_x["std"] + scale_x["mean"]
yy = shapdp_2.feature_effect["feature_3"]["yy"] * scale_y["std"] + scale_y["mean"]

y_mean = []
for i in range(24):
    ind = np.logical_and(xx >= i-0.1, xx < i + .1)
    y_mean.append(yy[ind].mean())

plt.figure()
plt.title("SHAP-DP")
plt.plot(xx, yy, "rx", label="shap values")
plt.hlines(yy.mean(), 0, 23, color="black", linestyle="--", label="avg output")
plt.plot(np.linspace(0, 23, 24), y_mean, "b-", label="SHAP-DP")
plt.legend()
plt.xlabel("hr | workingday == 1.0")
plt.ylabel("bike-rentals")
plt.savefig("figures/bike_sharing_regional_shapdp_workingdays.png", bbox_inches="tight")
plt.show(block=False)
