from tensorflow import keras # type: ignore

# Perceptron toma invertida por conta de portas xor, ou seja, o modelo nao consegue aprender a classificar os dados.

## multilayer perceptron (MLP) tem mais de uma camada para solucionar problemas nao lineares, adicionando uma nova reta e camada

## MLP multiplas camadas de perceptron, com camadas de entradas / camadas ocultas / camadas de saida. 

##cada camada contera seu bias e seus pesos, cada parametro sendo unico para cada camada.

## x1 -> [camada oculta|camada oculta] -> y1
## x2 -> [camada oculta|camada oculta] -> y2
## x3 -> [camada oculta|camada oculta] -> y3

##informacoes extremamente distribuida, ou seja nao seguem nada linearmente com um fluxo reto.


# TIPOS DE APRENDIZADOS!! 

## aprendizado MLP feedfoward 
### fluxo de informacao em uma direcao, ou seja, da camada de entrada para a camada de saida, sem ciclos ou loops. ------>
### informacoes enviada camada por camada por funcoes de ativacao e soma.
### ao chegar na camada de saida, a saida vai ser comparada com a saida real, e tendo Yreal Ypred, as duas infos serao comparadas...-
###-e vai ser gerado um valor de erro/perda chamado "loss"

### Objetivo de aprendizado neural e minimizar a perda.


## BackPropagation
### calculo comparativo de Perda / Erro.
### Coleta a perda e devolve para outra camada
### comeca fazer otimizacao dos pesos e bias, ou seja o modelo vai tentar ajustar os pesos e bias para minimizar a perda, ou seja, o modelo vai tentar aprender a classificar melhor os dados.


# Learning rate
## metrica que controla os pesos e as bias, muito pequena o aprendizado sera lento, muito grande o aprendizado sera instavel


## Leitura e treino, conjunto de entradas, aprendizado e depois pesos bias e predicao, sempre atualizando os parametros para minimizar a perda.

# Reexecucao de epoca.

## epoca = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
## quantas vezes vai ter que reler e rever os ensinamentos de treinamentos.

# funcao de otimizacao e funcao de perda, ou seja, a funcao de otimizacao vai ser responsavel por atualizar os pesos e bias, e a funcao de perda vai ser responsavel por calcular a perda, ou seja, o quao ruim o modelo esta se saindo.