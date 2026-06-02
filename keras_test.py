from tensorflow import keras # type: ignore

# perceptron eh base de ML arquitetura computacional inspirada no funcionamento do cerebro humano.

modelo = keras.Sequential([keras.layers.Dense(1, input_shape=[2], name='neuronio')]) ## um modelo sequencial de 1 neuronio com duas entradas

modelo.summary() ## fazer sumario do modelo

keras.utils.plot_model(modelo, show_shapes=True) ## so para mostrar entras e saidas do modelo (show_shapes=True)

modelo.layers ## uma lista contendo as camadas do modelo.


modelo.layers[0].get_weights() # primeiro elemento que e a camada densa


pesos,bias = modelo.layers[0].get_weights()
print(pesos.shape)
pesos

print(bias.shape)
bias


## parametro de pesos kernel_initializer
## matriz de bias bias_initializer. 

modelo = keras.Sequential([keras.layers.Dense(1, input_shape=[2], name='neuronio', kernel_initializer = keras.initializers.RandomNormal(),
                                              bias_initializer = keras.initializers.Ones())]) ## um modelo sequencial de 1 neuronio com duas entradas


modelo.layers[0].get_weights()

modelo.summary()