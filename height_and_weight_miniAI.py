"""
Данная мини машина может определять пол по росту и весу
Полноценного датасета тут нет, есть только готовые мини данные (массивы), по которым определяется пол
В параметрах роста и веса берутся средние значения
В качестве мужского пола исползуются значения, которые близки к 1, а в качестве женского 0
"""
import numpy as np

def sigmoid(x):
    # Сигмоидная функция активации f(x) = 1 / (1 + e^(-x))
    return 1 / (1 + np.exp(-x))

def deriv_sigmoid(x):
    fx = sigmoid(x)
    return fx * (1 - fx)

def mse_loss(y_true, y_pred):
    return ((y_true - y_pred) ** 2).mean()

class OurNeuralNetwork:
    def __init__(self):
        self.W1 = np.random.normal()
        self.W2 = np.random.normal()
        self.W3 = np.random.normal()
        self.W4 = np.random.normal()
        self.W5 = np.random.normal()
        self.W6 = np.random.normal()

        self.b1 = np.random.normal()
        self.b2 = np.random.normal()
        self.b3 = np.random.normal()

    def feedForward(self, x):
        h1 = sigmoid(self.W1 * x[0] + self.W2 * x[1] + self.b1)
        h2 = sigmoid(self.W3 * x[0] + self.W4 * x[1] + self.b2)
        o1 = sigmoid(self.W5 * h1 + self.W6 * h2 + self.b3)
        return o1

    def train(self, data, all_y_trues):
        learning_rate = 0.1
        epochs = 1000

        for epoch in range(epochs):
            for x, y_true in zip(data, all_y_trues):
                sum_h1 = self.W1 * x[0] + self.W2 * x[1] + self.b1
                h1 = sigmoid(sum_h1)

                sum_h2 = self.W3 * x[0] + self.W4 * x[1] + self.b2
                h2 = sigmoid(sum_h2)

                sum_o1 = self.W5 * h1 + self.W6 * h2 + self.b3
                o1 = sigmoid(sum_o1)
                y_pred = o1

                d_L_d_ypred = -2 * (y_true - y_pred)

                d_ypred_d_w5 = h1 * deriv_sigmoid(sum_o1)
                d_ypred_d_w6 = h2 * deriv_sigmoid(sum_o1)
                d_ypred_d_b3 = deriv_sigmoid(sum_o1)

                d_ypred_d_h1 = self.W5 * deriv_sigmoid(sum_o1)
                d_ypred_d_h2 = self.W6 * deriv_sigmoid(sum_o1)

                # Нейрон h1
                d_h1_d_w1 = x[0] * deriv_sigmoid(sum_h1)
                d_h1_d_w2 = x[1] * deriv_sigmoid(sum_h1)
                d_h1_d_b1 = deriv_sigmoid(sum_h1)

                # Нейрон h2
                d_h2_d_w3 = x[0] * deriv_sigmoid(sum_h2)
                d_h2_d_w4 = x[1] * deriv_sigmoid(sum_h2)
                d_h2_d_b2 = deriv_sigmoid(sum_h2)

                # Обновляем веса и сдвиги
                # Нейрон h1
                self.W1 -= learning_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w1
                self.W2 -= learning_rate * d_L_d_ypred * d_ypred_d_h2 * d_h1_d_w2
                self.b1 -= learning_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                # Нейрон h2
                self.W3 -= learning_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w3
                self.W4 -= learning_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w4
                self.b2 -= learning_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                # Нейрон о1
                self.W5 -= learning_rate * d_L_d_ypred * d_ypred_d_w5
                self.W6 -= learning_rate * d_L_d_ypred * d_ypred_d_w6
                self.b3 -= learning_rate * d_L_d_ypred * d_ypred_d_b3

                # Считаем потери в конце каждой эпохи
                if epoch % 10 == 0:
                    y_preds = np.apply_along_axis(self.feedForward, 1, data)
                    loss = mse_loss(all_y_trues, y_preds)
                    print("Epoch %d loss: %.3f" % (epoch, loss))

data = np.array(
    [
        [-2, -1], # Алиса
        [25, 6], # Боб
        [17, 4], # Чарли
        [-14, -6], # Диана
    ]
)
all_y_trues = np.array(
    [
        1, # Алиса
        0, # Боб
        0, # Чарли
        1, # Диана
    ]
)

net = OurNeuralNetwork()
net.train(data, all_y_trues)


# Предсказания
# alice = np.array([-2, -1]) # Алиса
# print("Алиса: %.3f" % net.feedForward(alice))
emily = np.array([-7, -3])
frank = np.array([20, 2])
crocodile = np.array([65, 134])
print("Эмили: %.3f" % net.feedForward(emily))
print("Франк: %.3f" % net.feedForward(frank))
print("Крокодил: %.3f" % net.feedForward(crocodile))


# средние параметры высчитываются следующим образом:
# для веса вычитаем 135, для роста вычитаем 66 (это в фунтах и дюймах)

while True:
    weight = float(input("Введите вес: ")) * 2.205
    height = float(input("Введите рост: ")) * 0.394
    name = input("Введите имя: ")
    pounds = int(weight) - 135
    inches = int(height) - 66
    parametres = np.array([pounds, inches])
    print(f"{name}: {net.feedForward(parametres)}")
