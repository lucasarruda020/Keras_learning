from tensorflow import keras # type: ignore
from tensorflow.keras import layers # type: ignore

# Exemplo 1: RandomNormal
modelo_random_normal = keras.Sequential([
    layers.Dense(64, activation='relu', 
                 kernel_initializer=keras.initializers.RandomNormal(mean=0.0, stddev=1.0),
                 input_shape=(10,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Exemplo 2: RandomUniform
modelo_random_uniform = keras.Sequential([
    layers.Dense(64, activation='relu', 
                 kernel_initializer=keras.initializers.RandomUniform(minval=-0.05, maxval=0.05),
                 input_shape=(10,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Exemplo 3: GlorotNormal (Xavier Normal)
modelo_glorot_normal = keras.Sequential([
    layers.Dense(64, activation='relu', 
                 kernel_initializer=keras.initializers.GlorotNormal(),
                 input_shape=(10,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Exemplo 4: GlorotUniform (Xavier Uniform)
modelo_glorot_uniform = keras.Sequential([
    layers.Dense(64, activation='relu', 
                 kernel_initializer=keras.initializers.GlorotUniform(),
                 input_shape=(10,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Exemplo 5: HeNormal
modelo_he_normal = keras.Sequential([
    layers.Dense(64, activation='relu', 
                 kernel_initializer=keras.initializers.HeNormal(),
                 input_shape=(10,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Exemplo 6: HeUniform
modelo_he_uniform = keras.Sequential([
    layers.Dense(64, activation='relu', 
                 kernel_initializer=keras.initializers.HeUniform(),
                 input_shape=(10,)),
    layers.Dense(32, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])