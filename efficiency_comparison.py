import effector
import numpy as np
import tensorflow as tf
from tensorflow import keras
import random
import matplotlib.pyplot as plt
import timeit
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



times = []
# comparte
import effector.binning_methods as bm
fixed = bm.Fixed(10, min_points_per_bin=0)

rhale = effector.RHALE(
    data=X_train.to_numpy(),
    model=model_forward,
    model_jac=model_jac,
    feature_names=feature_names,
    target_name=target_name,
    nof_instances="all"
)
tic = timeit.default_timer()
rhale.fit(features="all", binning_method=fixed, centering=False)
# rhale.eval(feature=3, xs=xx, centering=False)
toc = timeit.default_timer() - tic
times.append(toc)
print(f"Time for RHALE: {toc:.2f} seconds")



ale = effector.ALE(
    data=X_train.to_numpy(),
    model=model_forward,
    feature_names=feature_names,
    target_name=target_name,
    nof_instances="all"
)
tic = timeit.default_timer()
ale.fit(features="all", binning_method=fixed, centering=False)
# ale.eval(feature=3, xs=xx, centering=False)
toc = timeit.default_timer() - tic
times.append(toc)
print(f"Time for ALE: {toc:.2f} seconds")


from alibi.explainers import ALE
tic = timeit.default_timer()
ale = ALE(predictor=model_forward)
ale.explain(X=X_train.to_numpy(), features=[i for i in range(X_train.shape[1])])
toc = timeit.default_timer() - tic
times.append(toc)
print(f"Time for ALE: {toc:.2f} seconds")

# Pyale
class PyALEModel:
    def __init__(self, model):
        self.model = model

    def predict(self, X):
        return self.model(X)


from PyALE import ale
pyale_model = PyALEModel(model_forward)
tic = timeit.default_timer()
for col in X_train.columns.to_list():
    ale_eff = ale(
        X=X_train, model=pyale_model, feature=[col], grid_size=100, include_CI=True
    )
toc = timeit.default_timer() - tic
times.append(toc)
print(f"Time for ALE: {toc:.2f} seconds")


import matplotlib.pyplot as plt
plt.figure()
plt.title("Efficiency comparison")
plt.bar(range(4), times)
plt.plot(times, 'rx')
plt.xticks(range(4), ["RHALE", "ALE (effector)", "ALE (alibi)", "ALE (PyALE)"])
plt.ylabel("Time (s)")
plt.savefig("figures/efficiency_comparison.png", bbox_inches="tight")
plt.show(block=False)
